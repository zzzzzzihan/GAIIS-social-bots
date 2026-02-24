#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Social Bot Detection: Stochastic Differential Equation (SDE) Model
Three-population dynamics: Humans (H), Bots (R), Detector (D)
with Ito stochastic differential equations and Monte Carlo simulations

Author: Generated for research purposes
Date: 2026-02-20
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import os
from pathlib import Path
import seaborn as sns
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# Set up plotting style for publication-quality figures
# =============================================================================
plt.style.use('default')
sns.set_style("whitegrid")
sns.set_palette("husl")

# Professional plotting parameters for IEEE/Nature-style figures
plt.rcParams.update({
    'font.size': 12,
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'figure.titlesize': 18,
    'figure.dpi': 300,
    'savefig.dpi': 600,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'lines.linewidth': 2,
    'lines.markersize': 6,
    'axes.linewidth': 1.5,
    'grid.alpha': 0.3
})

# =============================================================================
# Desktop path configuration
# =============================================================================
DESKTOP_PATH = Path.home() / 'Desktop'
RESULTS_DIR = DESKTOP_PATH / 'SDE_Model_Results'
RESULTS_DIR.mkdir(exist_ok=True)

print(f"Results will be saved to: {RESULTS_DIR}")

# =============================================================================
# SDE Model Class
# =============================================================================
class SocialBotSDE:
    """
    Stochastic Differential Equation Model for Human-Bot-Detector Dynamics
    
    The system of SDEs (Ito form):
    dH = [r_H * H * (1 - (H + alpha*R)/K_H) - beta*H*R - gamma*H*D] dt + sigma_H * H * dW_H
    dR = [r_R * R * (1 - (R + delta*H)/K_R) + mu*R - eta*R*D] dt + sigma_R * R * dW_R
    dD = [epsilon*H*R - zeta*D + theta*D*(1-D)] dt + sigma_D * D*(1-D) * dW_D
    
    where dW_i are correlated Wiener processes with correlation matrix rho.
    """
    
    def __init__(self, params=None):
        """
        Initialize model with default or custom parameters.
        
        Parameters are based on literature and realistic assumptions:
        - Human growth rate r_H ~ 0.1-0.5 (daily active users)
        - Bot growth rate r_R ~ 0.2-0.8 (faster reproduction)
        - Carrying capacities normalized to 1.0 (fraction of max users)
        """
        if params is None:
            self.params = {
                # Human parameters
                'r_H': 0.3,      # Human intrinsic growth rate
                'K_H': 1.0,      # Human carrying capacity (normalized)
                'alpha': 0.5,    # Bot interference on human growth
                'beta': 0.4,     # Bot-induced human departure rate
                'gamma': 0.2,    # Detector false-positive induced departure
                
                # Bot parameters
                'r_R': 0.5,      # Bot intrinsic growth rate
                'K_R': 0.8,      # Bot carrying capacity
                'delta': 0.3,    # Human interference on bot growth
                'mu': 0.1,       # External bot injection rate (attacker effort)
                'eta': 0.8,       # Detector efficiency (bot removal rate)
                
                # Detector parameters
                'epsilon': 0.6,   # Learning rate from human-bot interactions
                'zeta': 0.2,      # Detector decay rate (forgetting)
                'theta': 0.3,     # Self-learning capability
                
                # Noise intensities (sigma)
                'sigma_H': 0.1,   # Human behavioral noise
                'sigma_R': 0.15,  # Bot injection noise
                'sigma_D': 0.05,   # Detector learning noise
                
                # Correlation between Wiener processes (optional)
                'rho_HR': 0.0,    # Correlation H-R noises
                'rho_HD': 0.0,    # Correlation H-D noises
                'rho_RD': 0.0     # Correlation R-D noises
            }
        else:
            self.params = params
        
        # Validate parameters
        self._validate_params()
    
    def _validate_params(self):
        """Ensure parameters are within reasonable bounds."""
        for key, value in self.params.items():
            if key.startswith('rho_'):
                assert -1 <= value <= 1, f"Correlation {key} must be in [-1,1]"
            elif key.startswith('sigma_'):
                assert value >= 0, f"Noise intensity {key} must be non-negative"
            elif key in ['K_H', 'K_R']:
                assert 0 < value <= 2, f"Carrying capacity {key} should be around 1.0"
    
    def drift(self, H, R, D):
        """
        Compute drift coefficients (deterministic part).
        
        Args:
            H, R, D: Current state values
            
        Returns:
            tuple: (drift_H, drift_R, drift_D)
        """
        p = self.params
        
        # Ensure non-negative values for logistic terms
        H = max(H, 0)
        R = max(R, 0)
        D = np.clip(D, 0, 1)
        
        drift_H = p['r_H'] * H * (1 - (H + p['alpha'] * R) / p['K_H']) \
                  - p['beta'] * H * R - p['gamma'] * H * D
        
        drift_R = p['r_R'] * R * (1 - (R + p['delta'] * H) / p['K_R']) \
                  + p['mu'] * R - p['eta'] * R * D
        
        drift_D = p['epsilon'] * H * R - p['zeta'] * D \
                  + p['theta'] * D * (1 - D)
        
        return drift_H, drift_R, drift_D
    
    def diffusion(self, H, R, D):
        """
        Compute diffusion coefficients (stochastic part).
        
        Args:
            H, R, D: Current state values
            
        Returns:
            tuple: (diff_H, diff_R, diff_D)
        """
        p = self.params
        
        # State-dependent noise (multiplicative)
        diff_H = p['sigma_H'] * max(H, 0)
        diff_R = p['sigma_R'] * max(R, 0)
        diff_D = p['sigma_D'] * max(D, 0) * max(1 - D, 0)
        
        return diff_H, diff_R, diff_D
    
    def simulate(self, H0, R0, D0, T, N, n_paths=100, seed=42):
        """
        Simulate multiple paths using Euler-Maruyama method.
        
        Args:
            H0, R0, D0: Initial conditions
            T: Total simulation time
            N: Number of time steps
            n_paths: Number of Monte Carlo paths
            seed: Random seed for reproducibility
            
        Returns:
            dict: Time array and simulated paths
        """
        np.random.seed(seed)
        dt = T / N
        time = np.linspace(0, T, N+1)
        
        # Preallocate arrays for all paths
        H_paths = np.zeros((n_paths, N+1))
        R_paths = np.zeros((n_paths, N+1))
        D_paths = np.zeros((n_paths, N+1))
        
        H_paths[:, 0] = H0
        R_paths[:, 0] = R0
        D_paths[:, 0] = D0
        
        # Correlation matrix for Wiener processes
        corr_matrix = np.array([
            [1.0, self.params['rho_HR'], self.params['rho_HD']],
            [self.params['rho_HR'], 1.0, self.params['rho_RD']],
            [self.params['rho_RD'], self.params['rho_RD'], 1.0]
        ])
        
        # Cholesky decomposition for correlated noise
        L = np.linalg.cholesky(corr_matrix)
        
        for i in range(N):
            # Generate correlated Wiener increments
            dW_corr = np.random.normal(0, np.sqrt(dt), (n_paths, 3)) @ L.T
            
            for j in range(n_paths):
                H, R, D = H_paths[j, i], R_paths[j, i], D_paths[j, i]
                
                drift_H, drift_R, drift_D = self.drift(H, R, D)
                diff_H, diff_R, diff_D = self.diffusion(H, R, D)
                
                # Euler-Maruyama update with correlated noise
                H_paths[j, i+1] = H + drift_H * dt + diff_H * dW_corr[j, 0]
                R_paths[j, i+1] = R + drift_R * dt + diff_R * dW_corr[j, 1]
                D_paths[j, i+1] = D + drift_D * dt + diff_D * dW_corr[j, 2]
                
                # Ensure non-negativity and bounds
                H_paths[j, i+1] = max(H_paths[j, i+1], 0)
                R_paths[j, i+1] = max(R_paths[j, i+1], 0)
                D_paths[j, i+1] = np.clip(D_paths[j, i+1], 0, 1)
        
        return {
            'time': time,
            'H': H_paths,
            'R': R_paths,
            'D': D_paths
        }
    
    def compute_statistics(self, sim_data):
        """
        Compute ensemble statistics from Monte Carlo simulations.
        
        Args:
            sim_data: Output from simulate() method
            
        Returns:
            dict: Mean, median, quantiles, etc.
        """
        H_paths = sim_data['H']
        R_paths = sim_data['R']
        D_paths = sim_data['D']
        time = sim_data['time']
        
        stats_dict = {
            'time': time,
            'H_mean': np.mean(H_paths, axis=0),
            'H_median': np.median(H_paths, axis=0),
            'H_q5': np.percentile(H_paths, 5, axis=0),
            'H_q95': np.percentile(H_paths, 95, axis=0),
            'H_std': np.std(H_paths, axis=0),
            
            'R_mean': np.mean(R_paths, axis=0),
            'R_median': np.median(R_paths, axis=0),
            'R_q5': np.percentile(R_paths, 5, axis=0),
            'R_q95': np.percentile(R_paths, 95, axis=0),
            'R_std': np.std(R_paths, axis=0),
            
            'D_mean': np.mean(D_paths, axis=0),
            'D_median': np.median(D_paths, axis=0),
            'D_q5': np.percentile(D_paths, 5, axis=0),
            'D_q95': np.percentile(D_paths, 95, axis=0),
            'D_std': np.std(D_paths, axis=0)
        }
        
        return stats_dict


# =============================================================================
# First Passage Time Analysis
# =============================================================================
def first_passage_time_analysis(sim_data, threshold_H=0.3, threshold_R=0.7):
    """
    Compute first passage time distributions.
    
    First passage time is when H drops below threshold_H or R exceeds threshold_R.
    
    Args:
        sim_data: Output from simulate() method
        threshold_H: Human population collapse threshold
        threshold_R: Bot population dangerous threshold
        
    Returns:
        dict: First passage times statistics
    """
    H_paths = sim_data['H']
    R_paths = sim_data['R']
    time = sim_data['time']
    dt = time[1] - time[0]
    n_paths = H_paths.shape[0]
    
    fpt_H = []  # First passage times for human collapse
    fpt_R = []  # First passage times for bot explosion
    
    for j in range(n_paths):
        # Human collapse
        idx_H = np.where(H_paths[j, :] < threshold_H)[0]
        if len(idx_H) > 0:
            fpt_H.append(time[idx_H[0]])
        else:
            fpt_H.append(np.inf)
        
        # Bot explosion
        idx_R = np.where(R_paths[j, :] > threshold_R)[0]
        if len(idx_R) > 0:
            fpt_R.append(time[idx_R[0]])
        else:
            fpt_R.append(np.inf)
    
    fpt_H = np.array(fpt_H)
    fpt_R = np.array(fpt_R)
    
    # Remove infinite values for statistics
    finite_H = fpt_H[np.isfinite(fpt_H)]
    finite_R = fpt_R[np.isfinite(fpt_R)]
    
    stats = {
        'fpt_H': fpt_H,
        'fpt_R': fpt_R,
        'fpt_H_mean': np.mean(finite_H) if len(finite_H) > 0 else np.inf,
        'fpt_H_median': np.median(finite_H) if len(finite_H) > 0 else np.inf,
        'fpt_H_std': np.std(finite_H) if len(finite_H) > 0 else np.inf,
        'fpt_H_survival_prob': np.sum(np.isfinite(fpt_H)) / n_paths,
        
        'fpt_R_mean': np.mean(finite_R) if len(finite_R) > 0 else np.inf,
        'fpt_R_median': np.median(finite_R) if len(finite_R) > 0 else np.inf,
        'fpt_R_std': np.std(finite_R) if len(finite_R) > 0 else np.inf,
        'fpt_R_survival_prob': np.sum(np.isfinite(fpt_R)) / n_paths,
    }
    
    return stats


# =============================================================================
# Visualization Functions (Publication Quality)
# =============================================================================
def plot_trajectories(stats_dict, save=True):
    """
    Plot mean trajectories with confidence bands.
    
    Creates Figure 1: Time evolution of H, R, D with uncertainty.
    """
    time = stats_dict['time']
    
    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    
    # Color palette
    colors = sns.color_palette("husl", 3)
    
    # Human population (H)
    ax = axes[0]
    ax.plot(time, stats_dict['H_mean'], color=colors[0], linewidth=2.5, label='Mean')
    ax.fill_between(time, stats_dict['H_q5'], stats_dict['H_q95'], 
                    color=colors[0], alpha=0.2, label='90% CI')
    ax.axhline(y=0.3, color='gray', linestyle='--', alpha=0.7, label='Collapse threshold')
    ax.set_ylabel('Human Population H(t)', fontweight='bold')
    ax.set_ylim(0, 1.2)
    ax.legend(loc='upper right', framealpha=0.95)
    ax.set_title('(a) Human Users Dynamics', loc='left', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Bot population (R)
    ax = axes[1]
    ax.plot(time, stats_dict['R_mean'], color=colors[1], linewidth=2.5, label='Mean')
    ax.fill_between(time, stats_dict['R_q5'], stats_dict['R_q95'], 
                    color=colors[1], alpha=0.2, label='90% CI')
    ax.axhline(y=0.7, color='gray', linestyle='--', alpha=0.7, label='Danger threshold')
    ax.set_ylabel('Bot Population R(t)', fontweight='bold')
    ax.set_ylim(0, 1.2)
    ax.legend(loc='upper right', framealpha=0.95)
    ax.set_title('(b) Bot Accounts Dynamics', loc='left', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Detector strength (D)
    ax = axes[2]
    ax.plot(time, stats_dict['D_mean'], color=colors[2], linewidth=2.5, label='Mean')
    ax.fill_between(time, stats_dict['D_q5'], stats_dict['D_q95'], 
                    color=colors[2], alpha=0.2, label='90% CI')
    ax.set_xlabel('Time (days)', fontweight='bold')
    ax.set_ylabel('Detector Strength D(t)', fontweight='bold')
    ax.set_ylim(0, 1.1)
    ax.legend(loc='upper right', framealpha=0.95)
    ax.set_title('(c) Detector System Dynamics', loc='left', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('Stochastic Dynamics of Social Bot Ecosystem\n(Monte Carlo Simulation with 90% Confidence Intervals)', 
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    if save:
        # Save in multiple formats for publication
        fig.savefig(RESULTS_DIR / 'Figure1_Trajectories.pdf', format='pdf', dpi=600)
        fig.savefig(RESULTS_DIR / 'Figure1_Trajectories.png', format='png', dpi=600)
        fig.savefig(RESULTS_DIR / 'Figure1_Trajectories.svg', format='svg', dpi=600)
        print(f"✓ Figure 1 saved to {RESULTS_DIR}")
    
    return fig


def plot_phase_portrait(stats_dict, fpt_stats, save=True):
    """
    Plot phase portrait and first passage time histogram.
    
    Creates Figure 2: (H,R) phase space and FPT distribution.
    """
    fig = plt.figure(figsize=(14, 6))
    gs = GridSpec(1, 2, width_ratios=[1.2, 1])
    
    # Left panel: Phase portrait (H vs R)
    ax1 = fig.add_subplot(gs[0])
    
    # Plot mean trajectory in phase space
    ax1.plot(stats_dict['H_mean'], stats_dict['R_mean'], 
             color='navy', linewidth=2.5, alpha=0.8, label='Mean trajectory')
    
    # Add some sample paths
    n_sample = min(20, stats_dict.get('n_paths', 100))
    if 'H_raw' in stats_dict and 'R_raw' in stats_dict:
        for i in range(n_sample):
            ax1.plot(stats_dict['H_raw'][i, ::10], stats_dict['R_raw'][i, ::10], 
                     color='lightblue', linewidth=0.5, alpha=0.3)
    
    # Add quiver plot for vector field
    H_grid = np.linspace(0, 1, 20)
    R_grid = np.linspace(0, 1, 20)
    HH, RR = np.meshgrid(H_grid, R_grid)
    
    # Compute approximate drift at each grid point (assuming D at equilibrium)
    D_eq = 0.5  # Approximate
    U = np.zeros_like(HH)
    V = np.zeros_like(RR)
    
    model = SocialBotSDE()
    for i in range(len(H_grid)):
        for j in range(len(R_grid)):
            drift_H, drift_R, _ = model.drift(HH[i,j], RR[i,j], D_eq)
            U[i,j] = drift_H
            V[i,j] = drift_R
    
    # Normalize arrows for visualization
    magnitude = np.sqrt(U**2 + V**2)
    U = U / (magnitude + 1e-10)
    V = V / (magnitude + 1e-10)
    
    ax1.quiver(HH, RR, U, V, alpha=0.4, scale=30, width=0.002, color='gray')
    
    # Mark start and end points
    ax1.scatter(stats_dict['H_mean'][0], stats_dict['R_mean'][0], 
                color='red', s=150, marker='o', zorder=5, label='Start (t=0)')
    ax1.scatter(stats_dict['H_mean'][-1], stats_dict['R_mean'][-1], 
                color='green', s=150, marker='s', zorder=5, label='End (t=T)')
    
    ax1.set_xlabel('Human Population H', fontweight='bold')
    ax1.set_ylabel('Bot Population R', fontweight='bold')
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_title('(a) Phase Portrait: Human-Bot Dynamics\nwith Vector Field', 
                  fontweight='bold', loc='left')
    ax1.legend(loc='upper right', framealpha=0.95)
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal')
    
    # Right panel: First passage time histogram
    ax2 = fig.add_subplot(gs[1])
    
    # Prepare data for histogram
    fpt_H = fpt_stats['fpt_H']
    fpt_R = fpt_stats['fpt_R']
    
    finite_H = fpt_H[np.isfinite(fpt_H)]
    finite_R = fpt_R[np.isfinite(fpt_R)]
    
    # Plot histograms with KDE
    if len(finite_H) > 0:
        ax2.hist(finite_H, bins=20, alpha=0.6, color='blue', 
                 edgecolor='black', linewidth=1.0,
                 label=f'Human collapse (mean={fpt_stats["fpt_H_mean"]:.2f})')
    
    if len(finite_R) > 0:
        ax2.hist(finite_R, bins=20, alpha=0.6, color='red', 
                 edgecolor='black', linewidth=1.0,
                 label=f'Bot explosion (mean={fpt_stats["fpt_R_mean"]:.2f})')
    
    # Add survival probability text
    survival_text = (f"Survival probability:\n"
                     f"Human: {fpt_stats['fpt_H_survival_prob']:.1%}\n"
                     f"System: {fpt_stats['fpt_R_survival_prob']:.1%}")
    ax2.text(0.95, 0.95, survival_text, transform=ax2.transAxes,
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax2.set_xlabel('First Passage Time (days)', fontweight='bold')
    ax2.set_ylabel('Frequency', fontweight='bold')
    ax2.set_title('(b) First Passage Time Distributions\n(Threshold: H<0.3 or R>0.7)', 
                  fontweight='bold', loc='left')
    ax2.legend(loc='upper left', framealpha=0.95)
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle('Phase Space Analysis and Risk Assessment\nof Social Bot Ecosystem', 
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save:
        fig.savefig(RESULTS_DIR / 'Figure2_PhasePortrait_FPT.pdf', format='pdf', dpi=600)
        fig.savefig(RESULTS_DIR / 'Figure2_PhasePortrait_FPT.png', format='png', dpi=600)
        fig.savefig(RESULTS_DIR / 'Figure2_PhasePortrait_FPT.svg', format='svg', dpi=600)
        print(f"✓ Figure 2 saved to {RESULTS_DIR}")
    
    return fig


def plot_parameter_sensitivity(save=True):
    """
    Perform parameter sensitivity analysis and plot heatmaps.
    
    Creates Figure 3: Sensitivity of system to key parameters (eta, mu, gamma).
    """
    # Parameter ranges for sensitivity analysis
    eta_range = np.linspace(0.2, 1.2, 15)  # Detector efficiency
    mu_range = np.linspace(0, 0.3, 15)     # Bot injection rate
    gamma_range = np.linspace(0, 0.5, 15)  # False positive rate
    
    # Create meshgrid for 2D slices
    ETA, MU = np.meshgrid(eta_range, mu_range)
    ETA, GAMMA = np.meshgrid(eta_range, gamma_range)
    
    # Initialize result matrices
    final_H_mu = np.zeros_like(ETA)
    final_R_mu = np.zeros_like(ETA)
    final_H_gamma = np.zeros_like(ETA)
    final_R_gamma = np.zeros_like(ETA)
    
    # Run sensitivity analysis
    base_params = SocialBotSDE().params
    T_short = 50  # Shorter simulation for sensitivity
    N_short = 500
    
    # Sensitivity to eta and mu
    for i, eta in enumerate(eta_range):
        for j, mu in enumerate(mu_range):
            params = base_params.copy()
            params['eta'] = eta
            params['mu'] = mu
            
            model = SocialBotSDE(params)
            sim = model.simulate(H0=0.8, R0=0.2, D0=0.3, T=T_short, N=N_short, n_paths=10)
            final_H_mu[j, i] = np.mean(sim['H'][:, -1])
            final_R_mu[j, i] = np.mean(sim['R'][:, -1])
    
    # Sensitivity to eta and gamma
    for i, eta in enumerate(eta_range):
        for j, gamma in enumerate(gamma_range):
            params = base_params.copy()
            params['eta'] = eta
            params['gamma'] = gamma
            
            model = SocialBotSDE(params)
            sim = model.simulate(H0=0.8, R0=0.2, D0=0.3, T=T_short, N=N_short, n_paths=10)
            final_H_gamma[j, i] = np.mean(sim['H'][:, -1])
            final_R_gamma[j, i] = np.mean(sim['R'][:, -1])
    
    # Create figure with 2x2 subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Plot 1: Final H vs (eta, mu)
    im1 = axes[0,0].contourf(ETA, MU, final_H_mu, levels=20, cmap='viridis')
    axes[0,0].set_xlabel('Detector Efficiency η', fontweight='bold')
    axes[0,0].set_ylabel('Bot Injection Rate μ', fontweight='bold')
    axes[0,0].set_title('(a) Final Human Population H(T)\n(η vs μ)', fontweight='bold')
    plt.colorbar(im1, ax=axes[0,0])
    
    # Plot 2: Final R vs (eta, mu)
    im2 = axes[0,1].contourf(ETA, MU, final_R_mu, levels=20, cmap='plasma')
    axes[0,1].set_xlabel('Detector Efficiency η', fontweight='bold')
    axes[0,1].set_ylabel('Bot Injection Rate μ', fontweight='bold')
    axes[0,1].set_title('(b) Final Bot Population R(T)\n(η vs μ)', fontweight='bold')
    plt.colorbar(im2, ax=axes[0,1])
    
    # Plot 3: Final H vs (eta, gamma)
    im3 = axes[1,0].contourf(ETA, GAMMA, final_H_gamma, levels=20, cmap='viridis')
    axes[1,0].set_xlabel('Detector Efficiency η', fontweight='bold')
    axes[1,0].set_ylabel('False Positive Rate γ', fontweight='bold')
    axes[1,0].set_title('(c) Final Human Population H(T)\n(η vs γ)', fontweight='bold')
    plt.colorbar(im3, ax=axes[1,0])
    
    # Plot 4: Final R vs (eta, gamma)
    im4 = axes[1,1].contourf(ETA, GAMMA, final_R_gamma, levels=20, cmap='plasma')
    axes[1,1].set_xlabel('Detector Efficiency η', fontweight='bold')
    axes[1,1].set_ylabel('False Positive Rate γ', fontweight='bold')
    axes[1,1].set_title('(d) Final Bot Population R(T)\n(η vs γ)', fontweight='bold')
    plt.colorbar(im4, ax=axes[1,1])
    
    plt.suptitle('Parameter Sensitivity Analysis: Optimal Detector Design Space\n'
                'Lighter colors indicate better outcomes (high H, low R)', 
                fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save:
        fig.savefig(RESULTS_DIR / 'Figure3_Sensitivity_Analysis.pdf', format='pdf', dpi=600)
        fig.savefig(RESULTS_DIR / 'Figure3_Sensitivity_Analysis.png', format='png', dpi=600)
        fig.savefig(RESULTS_DIR / 'Figure3_Sensitivity_Analysis.svg', format='svg', dpi=600)
        print(f"✓ Figure 3 saved to {RESULTS_DIR}")
    
    return fig


def generate_report(stats_dict, fpt_stats):
    """
    Generate a text report with key statistics.
    """
    report = []
    report.append("="*60)
    report.append("SOCIAL BOT SDE MODEL - SIMULATION REPORT")
    report.append("="*60)
    report.append(f"Generated on: {np.datetime64('now')}")
    report.append("")
    
    report.append("FINAL STATE STATISTICS (at t=T):")
    report.append(f"  Human population H(T): mean={stats_dict['H_mean'][-1]:.3f}, "
                  f"std={stats_dict['H_std'][-1]:.3f}, "
                  f"95% CI=[{stats_dict['H_q5'][-1]:.3f}, {stats_dict['H_q95'][-1]:.3f}]")
    report.append(f"  Bot population R(T): mean={stats_dict['R_mean'][-1]:.3f}, "
                  f"std={stats_dict['R_std'][-1]:.3f}, "
                  f"95% CI=[{stats_dict['R_q5'][-1]:.3f}, {stats_dict['R_q95'][-1]:.3f}]")
    report.append(f"  Detector strength D(T): mean={stats_dict['D_mean'][-1]:.3f}, "
                  f"std={stats_dict['D_std'][-1]:.3f}, "
                  f"95% CI=[{stats_dict['D_q5'][-1]:.3f}, {stats_dict['D_q95'][-1]:.3f}]")
    report.append("")
    
    report.append("FIRST PASSAGE TIME ANALYSIS:")
    report.append(f"  Human collapse (H<0.3):")
    report.append(f"    Mean FPT: {fpt_stats['fpt_H_mean']:.2f} days")
    report.append(f"    Median FPT: {fpt_stats['fpt_H_median']:.2f} days")
    report.append(f"    Survival probability: {fpt_stats['fpt_H_survival_prob']:.1%}")
    report.append(f"  Bot explosion (R>0.7):")
    report.append(f"    Mean FPT: {fpt_stats['fpt_R_mean']:.2f} days")
    report.append(f"    Median FPT: {fpt_stats['fpt_R_median']:.2f} days")
    report.append(f"    Survival probability: {fpt_stats['fpt_R_survival_prob']:.1%}")
    report.append("")
    
    report.append("MODEL PARAMETERS:")
    model = SocialBotSDE()
    for key, value in model.params.items():
        report.append(f"  {key}: {value}")
    
    report.append("="*60)
    
    # Save report
    report_path = RESULTS_DIR / 'simulation_report.txt'
    with open(report_path, 'w') as f:
        f.write('\n'.join(report))
    
    # Also print to console
    print('\n'.join(report))
    
    return report


# =============================================================================
# Main execution
# =============================================================================
def main():
    """
    Main function to run all simulations and generate figures.
    """
    print("\n" + "="*60)
    print("SOCIAL BOT SDE MODEL - MAIN SIMULATION")
    print("="*60 + "\n")
    
    # Step 1: Initialize model
    print("1. Initializing SDE model with default parameters...")
    model = SocialBotSDE()
    
    # Step 2: Run Monte Carlo simulation
    print("2. Running Monte Carlo simulation (100 paths, T=100 days)...")
    H0, R0, D0 = 0.8, 0.2, 0.3  # Initial conditions
    T, N = 100, 1000  # 100 days, 1000 time steps
    n_paths = 100
    
    sim_data = model.simulate(H0, R0, D0, T, N, n_paths=n_paths, seed=42)
    
    # Step 3: Compute statistics
    print("3. Computing ensemble statistics...")
    stats_dict = model.compute_statistics(sim_data)
    
    # Add raw data for phase portrait
    stats_dict['H_raw'] = sim_data['H']
    stats_dict['R_raw'] = sim_data['R']
    stats_dict['n_paths'] = n_paths
    
    # Step 4: First passage time analysis
    print("4. Performing first passage time analysis...")
    fpt_stats = first_passage_time_analysis(sim_data, threshold_H=0.3, threshold_R=0.7)
    
    # Step 5: Generate all figures
    print("5. Generating publication-quality figures...")
    
    fig1 = plot_trajectories(stats_dict, save=True)
    plt.close(fig1)
    
    fig2 = plot_phase_portrait(stats_dict, fpt_stats, save=True)
    plt.close(fig2)
    
    fig3 = plot_parameter_sensitivity(save=True)
    plt.close(fig3)
    
    # Step 6: Generate report
    print("6. Generating simulation report...")
    report = generate_report(stats_dict, fpt_stats)
    
    print("\n" + "="*60)
    print(f"SIMULATION COMPLETE! All results saved to:")
    print(f"  {RESULTS_DIR}")
    print("="*60 + "\n")
    
    return model, sim_data, stats_dict, fpt_stats


# =============================================================================
# Run if executed as script
# =============================================================================
if __name__ == "__main__":
    model, sim_data, stats_dict, fpt_stats = main()