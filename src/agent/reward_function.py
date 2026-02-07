"""
Multi-Objective Reward Function for HVAC Optimization.

Implements the objective function:
J = min Σ(ω₁ · Energy_t + ω₂ · |Comfort_Deviation_t|)
"""

import numpy as np
from typing import Optional, Dict, Any
from dataclasses import dataclass


@dataclass
class RewardComponents:
    """Container for reward calculation components."""
    
    energy_penalty: float
    comfort_penalty: float
    constraint_penalty: float
    total_reward: float
    
    def to_dict(self) -> Dict[str, float]:
        return {
            "energy_penalty": self.energy_penalty,
            "comfort_penalty": self.comfort_penalty,
            "constraint_penalty": self.constraint_penalty,
            "total_reward": self.total_reward,
        }


class MultiObjectiveReward:
    """
    Multi-objective reward function balancing energy and comfort.
    
    The reward is computed as:
        r = -(ω₁ × normalized_energy + ω₂ × |PMV - target|) - penalties
    
    Supports:
        - Configurable weights for energy vs. comfort trade-off
        - Weight scheduling for curriculum learning
        - Constraint penalties for temperature violations
    """
    
    def __init__(
        self,
        omega_energy: float = 0.5,
        omega_comfort: float = 0.5,
        energy_normalizer: float = 5000.0,
        pmv_target: float = 0.0,
        comfort_scale: float = 1.0,
        temp_violation_penalty: float = 10.0,
        temp_bounds: tuple = (18.0, 26.0),
    ):
        """
        Initialize the reward function.
        
        Args:
            omega_energy: Weight for energy penalty (ω₁)
            omega_comfort: Weight for comfort penalty (ω₂)
            energy_normalizer: Value to normalize energy to [0, 1]
            pmv_target: Target PMV value (0 = neutral)
            comfort_scale: Additional scaling for comfort term
            temp_violation_penalty: Penalty for temperature constraint violations
            temp_bounds: (min, max) acceptable temperature range
        """
        self.omega_energy = omega_energy
        self.omega_comfort = omega_comfort
        self.energy_normalizer = energy_normalizer
        self.pmv_target = pmv_target
        self.comfort_scale = comfort_scale
        self.temp_violation_penalty = temp_violation_penalty
        self.temp_bounds = temp_bounds
        
        # Track for logging
        self.episode_components = []
    
    def calculate(
        self,
        energy: float,
        pmv: float,
        indoor_temp: float,
        occupancy: float = 1.0,
    ) -> RewardComponents:
        """
        Calculate the reward for a single step.
        
        Args:
            energy: HVAC energy consumption (W)
            pmv: Predicted Mean Vote value
            indoor_temp: Current indoor temperature (°C)
            occupancy: Occupancy level (0-1), used for weighted comfort
        
        Returns:
            RewardComponents with breakdown of penalties
        """
        # Energy penalty (normalized)
        normalized_energy = energy / self.energy_normalizer
        energy_penalty = self.omega_energy * normalized_energy
        
        # Comfort penalty (weighted by occupancy)
        comfort_deviation = abs(pmv - self.pmv_target)
        comfort_penalty = (
            self.omega_comfort 
            * comfort_deviation 
            * self.comfort_scale 
            * occupancy  # No comfort penalty when unoccupied
        )
        
        # Constraint penalty for temperature violations
        constraint_penalty = 0.0
        if indoor_temp < self.temp_bounds[0] - 2:
            constraint_penalty += self.temp_violation_penalty
        if indoor_temp > self.temp_bounds[1] + 2:
            constraint_penalty += self.temp_violation_penalty
        
        # Total reward (negative because we minimize cost)
        total_reward = -(energy_penalty + comfort_penalty + constraint_penalty)
        
        components = RewardComponents(
            energy_penalty=energy_penalty,
            comfort_penalty=comfort_penalty,
            constraint_penalty=constraint_penalty,
            total_reward=total_reward,
        )
        
        self.episode_components.append(components)
        
        return components
    
    def get_reward(
        self,
        energy: float,
        pmv: float,
        indoor_temp: float,
        occupancy: float = 1.0,
    ) -> float:
        """
        Convenience method to get just the reward value.
        """
        return self.calculate(energy, pmv, indoor_temp, occupancy).total_reward
    
    def reset(self) -> None:
        """Reset episode tracking."""
        self.episode_components = []
    
    def get_episode_summary(self) -> Dict[str, float]:
        """
        Get summary of reward components for the episode.
        """
        if not self.episode_components:
            return {}
        
        energy_penalties = [c.energy_penalty for c in self.episode_components]
        comfort_penalties = [c.comfort_penalty for c in self.episode_components]
        constraint_penalties = [c.constraint_penalty for c in self.episode_components]
        rewards = [c.total_reward for c in self.episode_components]
        
        return {
            "mean_energy_penalty": np.mean(energy_penalties),
            "mean_comfort_penalty": np.mean(comfort_penalties),
            "total_constraint_violations": sum(1 for p in constraint_penalties if p > 0),
            "mean_reward": np.mean(rewards),
            "total_reward": np.sum(rewards),
        }
    
    def set_weights(self, omega_energy: float, omega_comfort: float) -> None:
        """
        Update reward weights (for curriculum learning).
        
        Args:
            omega_energy: New energy weight (ω₁)
            omega_comfort: New comfort weight (ω₂)
        """
        self.omega_energy = omega_energy
        self.omega_comfort = omega_comfort
    
    def schedule_weights(
        self,
        progress: float,
        initial_energy: float = 0.3,
        final_energy: float = 0.5,
        initial_comfort: float = 0.7,
        final_comfort: float = 0.5,
    ) -> None:
        """
        Schedule weights based on training progress.
        
        Useful for curriculum learning where you might start with
        more emphasis on comfort, then balance towards energy.
        
        Args:
            progress: Training progress (0 to 1)
            initial_energy: Starting energy weight
            final_energy: Ending energy weight
            initial_comfort: Starting comfort weight
            final_comfort: Ending comfort weight
        """
        progress = np.clip(progress, 0.0, 1.0)
        
        self.omega_energy = initial_energy + progress * (final_energy - initial_energy)
        self.omega_comfort = initial_comfort + progress * (final_comfort - initial_comfort)


class ParetoRewardAnalyzer:
    """
    Analyze Pareto trade-offs between energy and comfort objectives.
    
    Useful for understanding the feasibility frontier and
    comparing different weight configurations.
    """
    
    def __init__(self):
        self.results = []
    
    def add_result(
        self,
        omega_energy: float,
        omega_comfort: float,
        mean_energy: float,
        mean_pmv: float,
        total_reward: float,
    ) -> None:
        """Add a training result for Pareto analysis."""
        self.results.append({
            "omega_energy": omega_energy,
            "omega_comfort": omega_comfort,
            "mean_energy": mean_energy,
            "mean_pmv": mean_pmv,
            "total_reward": total_reward,
        })
    
    def get_pareto_frontier(self) -> list:
        """
        Identify Pareto-optimal solutions.
        
        A solution is Pareto-optimal if no other solution is better
        in both objectives (lower energy AND lower |PMV|).
        """
        if not self.results:
            return []
        
        pareto = []
        for result in self.results:
            dominated = False
            for other in self.results:
                if (
                    other["mean_energy"] <= result["mean_energy"]
                    and abs(other["mean_pmv"]) <= abs(result["mean_pmv"])
                    and (
                        other["mean_energy"] < result["mean_energy"]
                        or abs(other["mean_pmv"]) < abs(result["mean_pmv"])
                    )
                ):
                    dominated = True
                    break
            if not dominated:
                pareto.append(result)
        
        return pareto
