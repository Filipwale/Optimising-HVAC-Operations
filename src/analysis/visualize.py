"""
Visualization Utilities for HVAC Optimization.

Provides plotting functions for:
- Learning curves
- Episode trajectories (temperature, PMV, energy)
- Pareto frontiers (energy vs. comfort trade-off)
- Comfort distribution analysis
"""

import os
from typing import List, Dict, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.figure import Figure


# Style configuration
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = {
    "primary": "#2E86AB",
    "secondary": "#A23B72",
    "accent": "#F18F01",
    "success": "#C73E1D",
    "neutral": "#666666",
}


def plot_learning_curve(
    rewards: List[float],
    window_size: int = 100,
    title: str = "Training Progress",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 5),
) -> Figure:
    """
    Plot learning curve with smoothed rewards.
    
    Args:
        rewards: List of episode rewards
        window_size: Window size for moving average
        title: Plot title
        save_path: Path to save figure (optional)
        figsize: Figure size
    
    Returns:
        Matplotlib Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Raw rewards
    ax1 = axes[0]
    episodes = np.arange(len(rewards))
    ax1.scatter(episodes, rewards, alpha=0.3, s=10, c=COLORS["neutral"])
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Episode Reward")
    ax1.set_title("Raw Episode Rewards")
    
    # Smoothed rewards
    ax2 = axes[1]
    if len(rewards) >= window_size:
        smoothed = np.convolve(
            rewards, 
            np.ones(window_size) / window_size, 
            mode='valid'
        )
        ax2.plot(
            np.arange(window_size - 1, len(rewards)),
            smoothed,
            color=COLORS["primary"],
            linewidth=2,
            label=f"Moving Average (window={window_size})",
        )
    ax2.fill_between(
        np.arange(len(rewards)),
        np.minimum.accumulate(rewards),
        np.maximum.accumulate(rewards),
        alpha=0.2,
        color=COLORS["primary"],
    )
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Reward")
    ax2.set_title("Smoothed Learning Curve")
    ax2.legend()
    
    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    
    return fig


def plot_episode_trajectory(
    episode_data: List[Dict],
    title: str = "Episode Trajectory",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 10),
) -> Figure:
    """
    Plot detailed trajectory for a single episode.
    
    Shows temperature, setpoint, PMV, energy, and reward over time.
    
    Args:
        episode_data: List of step dictionaries from environment
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    
    Returns:
        Matplotlib Figure
    """
    import pandas as pd
    df = pd.DataFrame(episode_data)
    
    fig, axes = plt.subplots(4, 1, figsize=figsize, sharex=True)
    
    # Temperature plot
    ax1 = axes[0]
    ax1.plot(df["hour"], df["indoor_temp"], color=COLORS["primary"], 
             linewidth=2, label="Indoor Temp")
    ax1.plot(df["hour"], df["outdoor_temp"], color=COLORS["secondary"], 
             linewidth=2, linestyle="--", label="Outdoor Temp")
    ax1.plot(df["hour"], df["setpoint"], color=COLORS["accent"], 
             linewidth=2, linestyle=":", label="Setpoint")
    ax1.axhline(y=22, color=COLORS["neutral"], linestyle="--", alpha=0.5)
    ax1.set_ylabel("Temperature (°C)")
    ax1.legend(loc="upper right")
    ax1.set_title("Temperature Dynamics")
    
    # Add comfort zone shading
    ax1.axhspan(20, 24, alpha=0.1, color="green", label="Comfort Zone")
    
    # PMV plot
    ax2 = axes[1]
    pmv_colors = np.where(np.abs(df["pmv"]) <= 0.5, COLORS["primary"], COLORS["success"])
    ax2.bar(df["hour"], df["pmv"], color=pmv_colors, alpha=0.7, width=0.2)
    ax2.axhline(y=0, color="black", linewidth=1)
    ax2.axhspan(-0.5, 0.5, alpha=0.2, color="green", label="Category B")
    ax2.set_ylabel("PMV")
    ax2.set_ylim(-2, 2)
    ax2.set_title("Thermal Comfort (PMV)")
    
    # Energy plot
    ax3 = axes[2]
    ax3.fill_between(df["hour"], 0, df["energy"], color=COLORS["accent"], alpha=0.5)
    ax3.plot(df["hour"], df["energy"], color=COLORS["accent"], linewidth=2)
    ax3.set_ylabel("Energy (W)")
    ax3.set_title("HVAC Energy Consumption")
    
    # Reward plot
    ax4 = axes[3]
    ax4.plot(df["hour"], df["reward"], color=COLORS["primary"], linewidth=2)
    ax4.fill_between(df["hour"], df["reward"], 0, 
                     where=(df["reward"] >= 0), alpha=0.3, color="green")
    ax4.fill_between(df["hour"], df["reward"], 0, 
                     where=(df["reward"] < 0), alpha=0.3, color="red")
    ax4.axhline(y=0, color="black", linewidth=1)
    ax4.set_ylabel("Reward")
    ax4.set_xlabel("Hour of Day")
    ax4.set_title("Step Reward")
    
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    
    return fig


def plot_pareto_frontier(
    results: List[Dict],
    title: str = "Energy vs. Comfort Trade-off",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8),
) -> Figure:
    """
    Plot Pareto frontier showing energy vs. comfort trade-off.
    
    Args:
        results: List of dicts with 'mean_energy', 'mean_pmv', 'omega_energy'
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    
    Returns:
        Matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    energies = [r["mean_energy"] for r in results]
    pmvs = [abs(r.get("mean_pmv", r.get("mean_abs_pmv", 0))) for r in results]
    omegas = [r.get("omega_energy", 0.5) for r in results]
    
    # Color by omega_energy
    scatter = ax.scatter(
        energies, pmvs,
        c=omegas,
        cmap="RdYlBu_r",
        s=100,
        edgecolors="black",
        linewidth=1,
        alpha=0.8,
    )
    
    # Add ideal point
    ax.scatter([min(energies)], [min(pmvs)], marker="*", s=300, 
               c=COLORS["accent"], edgecolors="black", linewidth=2,
               label="Ideal Point", zorder=5)
    
    # Identify and highlight Pareto frontier
    pareto_points = _find_pareto_frontier(list(zip(energies, pmvs)))
    if pareto_points:
        pareto_e, pareto_p = zip(*sorted(pareto_points))
        ax.plot(pareto_e, pareto_p, 'k--', linewidth=2, alpha=0.5, 
                label="Pareto Frontier")
    
    cbar = plt.colorbar(scatter)
    cbar.set_label("ω₁ (Energy Weight)", fontsize=12)
    
    ax.set_xlabel("Mean Energy Consumption (W)", fontsize=12)
    ax.set_ylabel("Mean |PMV| (Discomfort)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="upper right")
    
    # Add annotation
    ax.annotate(
        "Lower is better\nfor both axes",
        xy=(0.02, 0.98),
        xycoords="axes fraction",
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    
    return fig


def _find_pareto_frontier(points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Find Pareto-optimal points (minimizing both dimensions)."""
    pareto = []
    for p in points:
        dominated = False
        for q in points:
            if q[0] <= p[0] and q[1] <= p[1] and (q[0] < p[0] or q[1] < p[1]):
                dominated = True
                break
        if not dominated:
            pareto.append(p)
    return pareto


def plot_comfort_distribution(
    pmv_values: List[float],
    title: str = "PMV Distribution Analysis",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 5),
) -> Figure:
    """
    Plot PMV distribution with comfort category bands.
    
    Args:
        pmv_values: List of PMV values
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    
    Returns:
        Matplotlib Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Histogram
    ax1 = axes[0]
    n, bins, patches = ax1.hist(
        pmv_values, bins=30, density=True,
        color=COLORS["primary"], alpha=0.7, edgecolor="black"
    )
    
    # Color bars by comfort category
    for i, (left, right) in enumerate(zip(bins[:-1], bins[1:])):
        center = (left + right) / 2
        if abs(center) <= 0.2:
            patches[i].set_facecolor("green")
        elif abs(center) <= 0.5:
            patches[i].set_facecolor("lightgreen")
        elif abs(center) <= 0.7:
            patches[i].set_facecolor("yellow")
        else:
            patches[i].set_facecolor("red")
    
    # Add comfort zone lines
    for threshold, label, color in [
        (0.2, "Cat. A", "green"),
        (0.5, "Cat. B", "lightgreen"),
        (0.7, "Cat. C", "yellow"),
    ]:
        ax1.axvline(x=threshold, color=color, linestyle="--", linewidth=2)
        ax1.axvline(x=-threshold, color=color, linestyle="--", linewidth=2)
    
    ax1.set_xlabel("PMV Value")
    ax1.set_ylabel("Density")
    ax1.set_title("PMV Distribution")
    ax1.set_xlim(-3, 3)
    
    # Category breakdown pie chart
    ax2 = axes[1]
    pmv_arr = np.array(pmv_values)
    categories = {
        "Category A (±0.2)": np.sum(np.abs(pmv_arr) <= 0.2),
        "Category B (±0.5)": np.sum((np.abs(pmv_arr) > 0.2) & (np.abs(pmv_arr) <= 0.5)),
        "Category C (±0.7)": np.sum((np.abs(pmv_arr) > 0.5) & (np.abs(pmv_arr) <= 0.7)),
        "Outside Comfort": np.sum(np.abs(pmv_arr) > 0.7),
    }
    
    colors = ["green", "lightgreen", "yellow", "red"]
    wedges, texts, autotexts = ax2.pie(
        list(categories.values()),
        labels=list(categories.keys()),
        colors=colors,
        autopct=lambda pct: f'{pct:.1f}%' if pct > 0 else '',
        startangle=90,
        explode=(0.05, 0, 0, 0.1),
    )
    ax2.set_title("Comfort Category Breakdown")
    
    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    
    return fig


def plot_comparison(
    baseline_results: Dict,
    trained_results: Dict,
    title: str = "Baseline vs. Trained Agent",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6),
) -> Figure:
    """
    Plot comparison between baseline and trained agent.
    
    Args:
        baseline_results: Dict with baseline metrics
        trained_results: Dict with trained agent metrics
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    
    Returns:
        Matplotlib Figure
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    metrics = ["mean_reward", "mean_energy", "mean_abs_pmv"]
    labels = ["Mean Reward", "Mean Energy (W)", "Mean |PMV|"]
    
    for ax, metric, label in zip(axes, metrics, labels):
        baseline_val = baseline_results.get(metric, 0)
        trained_val = trained_results.get(metric, 0)
        
        bars = ax.bar(
            ["Baseline", "Trained"],
            [baseline_val, trained_val],
            color=[COLORS["neutral"], COLORS["primary"]],
            edgecolor="black",
        )
        
        ax.set_ylabel(label)
        ax.set_title(label)
        
        # Add value labels
        for bar, val in zip(bars, [baseline_val, trained_val]):
            ax.annotate(
                f'{val:.2f}',
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=10,
                fontweight="bold",
            )
    
    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    
    return fig
