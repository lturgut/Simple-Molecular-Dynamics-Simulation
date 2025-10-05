# -*- coding: utf-8 -*-
"""
Created on Thu Apr 10 16:31:55 2025

@author: larat
"""

import os
import vtktools
import numpy as np
import matplotlib.pyplot as plt
from copy import deepcopy
from tqdm import tqdm

data_dir = "simu"
if not os.path.exists(data_dir):
    os.makedirs(data_dir)
    
def r_rel_pbc(ri, rj):
    """
    Compute the relative position of particles i and j in a box
    with periodic boundary conditions.
    
    Args:
        ri: Position vector of particle i
        rj: Position vector of particle j (i must not be equal to j)
    
    Returns: 
        the shortest relative distance with correct orientation
        between particles i and j in periodic boundary conditions (PBC)
    """
    r_vec = ri - rj # relative distance without PBC
    return r_vec - L * np.round(r_vec / L)


def potential(ri, rj):
    """
    Compute the Lennard-Jones potential energy between particles i and j,
    taking periodic boundary conditions and cutoff into account.

    Args:
        ri: np.array, position of particle i
        rj: np.array, position of particle j
        box_length: float or array-like, length of the simulation box
        rc: float, cutoff distance

    Returns:
        float, Lennard-Jones potential energy
    """
    r_vec = r_rel_pbc(ri, rj)
    r = np.linalg.norm(r_vec)
    
    if r < 1e-6 or r >= rc:
        return 0.0

    inv_r6 = (1 / r)**6
    inv_r12 = inv_r6**2
    
    return 4 * (inv_r12 - inv_r6)



def force(ri, rj):
    """
    Args:
        ri: Position vector of particle i
        rj: Position vector of particle j (i must not be equal to j)

    Returns:
        (Lennard-Jones) force vector
    """
    # TODO: Compute the force vector due to the Lennard-Jones potential energy.
    # Hint: Take PBC and the distance cut-off into account.
    r_vec = r_rel_pbc(ri, rj)
    r = np.linalg.norm(r_vec)
    
    if r < 1e-6 or r >= rc:
        return np.zeros(3)
    
    inv_r8 = (1 / r)**8
    inv_r14 = (1 / r)**14
    
    return 24 * (2 * inv_r14 - inv_r8) * r_vec


def energy(r_current, v_current):
    """
    Args:
        r_current: Current particle positions
        v_current: Current particle velocities

    Returns:
        Total energy of the system
    """
    # TODO: Compute the total kinetic energy (`E_kin`) of the system of particles.
    
    E_kin = 0.5 * np.sum(np.linalg.norm(v_current, axis=1)**2)
    
    # TODO: Compute the total potential energy (`E_pot`) of the system.
    # Hint: Don't forget to take the distance cut-off `rc` into account.
    # Hint: Avoid double counting.
    
    E_pot = 0
    for i in range(N):
        for j in range(i + 1, N):  # avoid double counting
            E_pot += potential(r_current[i], r_current[j])

    return E_kin + E_pot, E_kin, E_pot

def calculate_per_particle_potential(positions, rc, L):
    """
    Calculate the potential energy for each particle.
    
    Args:
        positions: Array of shape (N, 3) containing particle positions
        rc: Cutoff radius for interactions
        L: Box length for periodic boundary conditions
        
    Returns:
        Array of shape (N,) containing per-particle potential energies
    """
    N = positions.shape[0]
    potential_energies = np.zeros(N)
    
    for i in range(N):
        for j in range(i + 1, N):
            # Calculate the minimum image vector between particles i and j
            r_ij = positions[i] - positions[j]
            # Apply periodic boundary conditions
            r_ij = r_ij - L * np.round(r_ij / L)
            # Calculate the distance
            r = np.sqrt(np.sum(r_ij**2))
            
            if r < rc:
                # Calculate the Lennard-Jones potential
                sr6 = (1.0/r)**6
                pot_ij = 4.0 * (sr6**2 - sr6)
                
                # Add to both particles (each gets half the total potential)
                potential_energies[i] += 0.5 * pot_ij
                potential_energies[j] += 0.5 * pot_ij
    
    return potential_energies

def stepVerlet(r_previous, r_current, dt):
    """
    Args:
        r_previous: Particle positions at time t-dt
        r_current: Particle positions at time t

    Returns:
        Updated positions as well as velocities and forces according to the
        Verlet scheme
    """

    # Apply PBC 
    r_current_pbc = r_current % L

    # Compute forces
    F = np.zeros((N, 3))
    for i in range(N):
        for j in range(N):
            if i != j:
                F[i] += force(r_current_pbc[i], r_current_pbc[j]) 

    # Verlet method
    r_next = np.zeros_like(r_current)
    del_r = np.zeros_like(r_current)

    for i in range(N):
        r_next[i] = 2 * r_current[i] - r_previous[i] + dt**2 * F[i]

        # Compute del_r by correcting for PBC 
        del_r[i] = r_next[i] - r_previous[i]
        del_r[i] -= L * np.round(del_r[i] / L)  # This corrects for PBC

    # Velocity estimate
    v_current = del_r / (2 * dt)

    # Apply PBC to new positions
    r_next = r_next % L

    return r_current, v_current, r_next, F

# TODO: generate a random initial condition for positions stored in the array `r_current`
# by sampling `N` particles inside the cubic box of volume L**3, centred at (L,L,L)/2.
def initialize_cubic_lattice(N, L):
    r_current = np.zeros((N, 3))
    grid_size = int(np.ceil(N ** (1/3)))  # Smallest grid that fits N particles
    spacing = L / grid_size

    count = 0
    for x in range(grid_size):
        for y in range(grid_size):
            for z in range(grid_size):
                if count < N:
                    r_current[count] = np.array([x, y, z]) * spacing + spacing / 2
                    count += 1

    # Center around (L/2, L/2, L/2)
    r_current += (L / 2 - np.mean(r_current, axis=0))
    return r_current % L 


"""
Parameters
"""
N = 30  # particle number
L = 10  # box length
rc = 2.5  # cutoff-length
T = 10000  # simulation steps
dt_values = [1e-3]

"""
Initialization
"""
energy_fluctuations_by_dt = {}
kinetic_fluctuations_by_dt = {}
potential_fluctuations_by_dt = {}
single_particle_fluctuations_by_dt = {}
energy_std_by_dt = {}  # Dictionary to store standard deviations


for dt in dt_values:
    energy_arr = np.zeros(T)
    kinetic_energy_arr = np.zeros(T)
    potential_energy_arr = np.zeros(T)
    
    # Arrays to store particle-wise energies
    particle_kinetic_energy = np.zeros((T, N))
    particle_potential_energy = np.zeros((T, N))
    single_particle_energy_fluctuation = np.zeros(T)
    
    # Initialize positions
    r_current = initialize_cubic_lattice(N, L)
    v_current = np.random.normal(loc=0.0, scale=np.sqrt(20), size=(N, 3))
    v_current -= np.mean(v_current, axis=0)
    r_next = r_current + v_current*dt
    
    # Save initial energy
    energy_arr[0], kinetic_energy_arr[0], potential_energy_arr[0] = energy(r_current, v_current)
    
    # Calculate initial per-particle energies
    for i in range(N):
        particle_kinetic_energy[0, i] = 0.5 * np.sum(v_current[i]**2)
    particle_potential_energy[0] = calculate_per_particle_potential(r_current, rc, L)
    
    # Run the time evolution
    vtk_writer = vtktools.VTK_XML_Serial_Unstructured()
    for t in tqdm(range(T)):
        r_current, v_current, r_next, F_ij = stepVerlet(r_current, r_next, dt)
        
        # Calculate total energies
        energy_arr[t], kinetic_energy_arr[t], potential_energy_arr[t] = energy(r_next%L, v_current)
        
        # Calculate per-particle kinetic energies
        for i in range(N):
            particle_kinetic_energy[t, i] = 0.5 * np.sum(v_current[i]**2)
        
        # Calculate per-particle potential energies
        particle_potential_energy[t] = calculate_per_particle_potential(r_next%L, rc, L)
        
        # Calculate single particle energy fluctuation using the formula
        particle_total_energy = particle_kinetic_energy[t] + particle_potential_energy[t]
        avg_energy = np.mean(particle_total_energy)
        single_particle_energy_fluctuation[t] = np.sqrt(np.mean((particle_total_energy - avg_energy)**2))
        
        # Update positions and save simulation data
        r_current = r_current%L
        r_x = r_current[:, 0]
        r_y = r_current[:, 1]
        r_z = r_current[:, 2]
        F_x = F_ij[:, 0]
        F_y = F_ij[:, 1]
        F_z = F_ij[:, 2]
        vtk_writer.snapshot(os.path.join(data_dir, "MD"+str(t)+".vtu"), r_x, r_y, r_z, 
                           x_force=F_x, y_force=F_y, z_force=F_z)
    
    vtk_writer.writePVD(os.path.join(data_dir, "MD.pvd"))
    
    # Calculate standard deviation of the total energy
    energy_std = np.std(energy_arr)
    energy_std_by_dt[dt] = energy_std
    
    # Calculate fluctuations around the mean for total, kinetic, and potential energies
    energy_mean = np.mean(energy_arr)
    energy_fluctuations = energy_arr - energy_mean
    energy_fluctuations_by_dt[dt] = energy_fluctuations.copy()
    
    kinetic_mean = np.mean(kinetic_energy_arr)
    kinetic_fluctuations = kinetic_energy_arr - kinetic_mean
    kinetic_fluctuations_by_dt[dt] = kinetic_fluctuations.copy()
    
    potential_mean = np.mean(potential_energy_arr)
    potential_fluctuations = potential_energy_arr - potential_mean
    potential_fluctuations_by_dt[dt] = potential_fluctuations.copy()
    
    # Store single particle energy fluctuations
    single_particle_fluctuations_by_dt[dt] = single_particle_energy_fluctuation.copy()
    
    """
    Plotting the system energy for each dt
    """
    timesteps = np.arange(T)
    
    # Plot total energy with mean and std
    plt.figure()
    plt.plot(timesteps, energy_arr, label='Total Energy', color='blue')
    plt.axhline(energy_mean, color='red', linestyle='--', 
                label=f'Mean: {energy_mean:.2f}, Std: {energy_std:.4f}')
    plt.ylim(0, 1.1*np.max(energy_arr))
    plt.xlabel('Timesteps')
    plt.ylabel('Energy')
    plt.title(f'Total Energy Over Time (dt = {dt})')
    plt.legend()
    plt.grid(True)
    plt.show()
    
    # Plot all energies together
    plt.figure()
    plt.plot(timesteps, energy_arr, label='Total Energy', color='blue')
    plt.plot(timesteps, kinetic_energy_arr, label='Kinetic Energy', color='orange')
    plt.plot(timesteps, potential_energy_arr, label='Potential Energy', color='green')
    plt.ylim(0, 1.1*np.max(energy_arr))
    plt.xlabel('Timesteps')
    plt.ylabel('Energy')
    plt.title(f'Total, Kinetic and Potential Energy Over Time (dt = {dt})')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
    # Plot energy fluctuations
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 2, 1)
    plt.plot(energy_fluctuations, label='Total Energy', color='blue')
    plt.axhline(0, color='black', linestyle='--', linewidth=0.8)
    plt.xlabel('Timestep')
    plt.ylabel('E - ⟨E⟩')
    plt.title(f'Total Energy Fluctuations (dt = {dt})')
    plt.grid(True)
    
    plt.subplot(2, 2, 2)
    plt.plot(kinetic_fluctuations, label='Kinetic Energy', color='orange')
    plt.axhline(0, color='black', linestyle='--', linewidth=0.8)
    plt.xlabel('Timestep')
    plt.ylabel('K - ⟨K⟩')
    plt.title(f'Kinetic Energy Fluctuations (dt = {dt})')
    plt.grid(True)
    
    plt.subplot(2, 2, 3)
    plt.plot(potential_fluctuations, label='Potential Energy', color='green')
    plt.axhline(0, color='black', linestyle='--', linewidth=0.8)
    plt.xlabel('Timestep')
    plt.ylabel('U - ⟨U⟩')
    plt.title(f'Potential Energy Fluctuations (dt = {dt})')
    plt.grid(True)
    
    plt.subplot(2, 2, 4)
    plt.plot(single_particle_energy_fluctuation, label='Single Particle', color='red')
    plt.xlabel('Timestep')
    plt.ylabel('Δε(t)')
    plt.title(f'Single Particle Energy Fluctuations (dt = {dt})')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    # Histograms of fluctuations
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 2, 1)
    plt.hist(energy_fluctuations, bins=50, color='blue', alpha=0.7, edgecolor='black')
    plt.axvline(0, color='black', linestyle='--', linewidth=0.8)
    plt.xlabel('Total Energy Fluctuation')
    plt.ylabel('Frequency')
    plt.title(f'Histogram of Total Energy Fluctuations (dt = {dt})')
    
    plt.subplot(2, 2, 2)
    plt.hist(kinetic_fluctuations, bins=50, color='orange', alpha=0.7, edgecolor='black')
    plt.axvline(0, color='black', linestyle='--', linewidth=0.8)
    plt.xlabel('Kinetic Energy Fluctuation')
    plt.ylabel('Frequency')
    plt.title(f'Histogram of Kinetic Energy Fluctuations (dt = {dt})')
    
    plt.subplot(2, 2, 3)
    plt.hist(potential_fluctuations, bins=50, color='green', alpha=0.7, edgecolor='black')
    plt.axvline(0, color='black', linestyle='--', linewidth=0.8)
    plt.xlabel('Potential Energy Fluctuation')
    plt.ylabel('Frequency')
    plt.title(f'Histogram of Potential Energy Fluctuations (dt = {dt})')
    
    plt.subplot(2, 2, 4)
    plt.hist(single_particle_energy_fluctuation, bins=50, color='red', alpha=0.7, edgecolor='black')
    plt.xlabel('Δε(t)')
    plt.ylabel('Frequency')
    plt.title(f'Histogram of Single Particle Energy Fluctuations (dt = {dt})')
    
    plt.tight_layout()
    plt.show()

# Plot comparing all time steps for energy fluctuations
plt.figure(figsize=(12, 10))
plt.subplot(2, 2, 1)
for dt, fluctuations in energy_fluctuations_by_dt.items():
    plt.plot(fluctuations, label=f'dt = {dt}')
plt.axhline(0, color='black', linestyle='--', linewidth=0.8)
plt.xlabel('Timestep')
plt.ylabel('E - ⟨E⟩')
plt.title('Total Energy Fluctuations')
plt.legend()
plt.grid(True)

plt.subplot(2, 2, 2)
for dt, fluctuations in kinetic_fluctuations_by_dt.items():
    plt.plot(fluctuations, label=f'dt = {dt}')
plt.axhline(0, color='black', linestyle='--', linewidth=0.8)
plt.xlabel('Timestep')
plt.ylabel('K - ⟨K⟩')
plt.title('Kinetic Energy Fluctuations')
plt.legend()
plt.grid(True)

plt.subplot(2, 2, 3)
for dt, fluctuations in potential_fluctuations_by_dt.items():
    plt.plot(fluctuations, label=f'dt = {dt}')
plt.axhline(0, color='black', linestyle='--', linewidth=0.8)
plt.xlabel('Timestep')
plt.ylabel('U - ⟨U⟩')
plt.title('Potential Energy Fluctuations')
plt.legend()
plt.grid(True)

plt.subplot(2, 2, 4)
for dt, fluctuations in single_particle_fluctuations_by_dt.items():
    plt.plot(fluctuations, label=f'dt = {dt}')
plt.xlabel('Timestep')
plt.ylabel('Δε(t)')
plt.title('Single Particle Energy Fluctuations')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# Now plot σ vs Δt
dt_list = sorted(energy_std_by_dt.keys())  # Sort dt values
std_list = [energy_std_by_dt[dt] for dt in dt_list]  # Get corresponding std values

plt.figure(figsize=(10, 6))
plt.plot(dt_list, std_list, 'o-', linewidth=2, markersize=8)
plt.xscale('log')  # Use log scale for dt axis
plt.yscale('log')  # Use log scale for std axis
plt.xlabel('Time Step (Δt)')
plt.ylabel('Standard Deviation of Total Energy (σ)')
plt.title('Energy Conservation Error vs Time Step Size')
plt.grid(True, which="both", ls="--")

# Add a fitted line to check if σ ∝ Δt^p
if len(dt_list) > 2:  # Only fit if we have more than 2 data points
    log_dt = np.log(dt_list)
    log_std = np.log(std_list)
    coeffs = np.polyfit(log_dt, log_std, 1)
    p = coeffs[0]  # Power in the relationship σ ∝ Δt^p
    
    # Plot the fitted line
    fit_dt = np.logspace(np.log10(min(dt_list)), np.log10(max(dt_list)), 100)
    fit_std = np.exp(coeffs[1]) * fit_dt**p
    plt.plot(fit_dt, fit_std, 'r--', label=f'Fit: σ ∝ Δt^{p:.2f}')
    plt.legend()

plt.tight_layout()
plt.show()
