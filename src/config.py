"""
Configuration for HVAC Optimization Simulation.

Contains all hyperparameters for the environment, agent, and training.
"""

from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass
class BuildingConfig:
    """Physical parameters for the building thermal model."""
    
    # Thermal properties
    thermal_capacitance: float = 2e6  # J/K - thermal mass of the zone
    thermal_resistance: float = 0.01  # K/W - envelope resistance
    
    # HVAC system
    hvac_power_max: float = 5000.0  # W - maximum heating/cooling power
    hvac_cop_heating: float = 3.0   # Coefficient of Performance for heating
    hvac_cop_cooling: float = 2.5   # Coefficient of Performance for cooling
    
    # Comfort parameters
    metabolic_rate: float = 1.2     # met - typical office work
    clothing_insulation: float = 0.7  # clo - typical indoor clothing
    air_velocity: float = 0.1       # m/s - typical indoor air velocity
    
    # Internal gains
    occupant_heat_gain: float = 100.0  # W per occupant
    equipment_heat_gain: float = 200.0  # W base equipment load
    
    # Setpoint bounds
    temp_setpoint_min: float = 18.0  # °C
    temp_setpoint_max: float = 26.0  # °C


@dataclass
class EnvironmentConfig:
    """Environment simulation parameters."""
    
    # Time parameters
    timestep_minutes: float = 15.0   # Minutes per simulation step
    episode_length: int = 96         # Steps per episode (24 hours at 15 min)
    
    # Weather simulation (simple sinusoidal model)
    outdoor_temp_mean: float = 15.0  # °C - daily mean outdoor temperature
    outdoor_temp_amplitude: float = 8.0  # °C - daily temperature swing
    
    # Occupancy schedule (0-1 scale)
    occupancy_schedule: Dict[int, float] = field(default_factory=lambda: {
        # Hour: occupancy fraction
        0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0,
        6: 0.1, 7: 0.3, 8: 0.8, 9: 1.0, 10: 1.0, 11: 1.0,
        12: 0.7, 13: 0.8, 14: 1.0, 15: 1.0, 16: 1.0, 17: 0.8,
        18: 0.3, 19: 0.1, 20: 0.0, 21: 0.0, 22: 0.0, 23: 0.0,
    })
    
    # State space bounds for normalization
    temp_indoor_min: float = 10.0
    temp_indoor_max: float = 35.0
    humidity_min: float = 20.0
    humidity_max: float = 80.0


@dataclass
class RewardConfig:
    """Multi-objective reward function configuration."""
    
    # Reward weights (the ω values in the objective function)
    omega_energy: float = 0.5       # ω₁ - energy consumption weight
    omega_comfort: float = 0.5      # ω₂ - comfort deviation weight
    
    # Normalization factors
    energy_normalizer: float = 5000.0  # W - for normalizing energy to [0,1]
    pmv_target: float = 0.0            # Target PMV (neutral comfort)
    
    # Penalty scaling
    comfort_penalty_scale: float = 1.0  # Additional scaling for comfort term
    
    # Constraint penalties
    temperature_violation_penalty: float = 10.0  # Penalty for temp out of bounds


@dataclass
class AgentConfig:
    """Reinforcement learning agent hyperparameters."""
    
    # PPO hyperparameters
    learning_rate: float = 3e-4
    n_steps: int = 2048          # Steps per update
    batch_size: int = 64
    n_epochs: int = 10           # Epochs per update
    gamma: float = 0.99          # Discount factor
    gae_lambda: float = 0.95     # GAE parameter
    clip_range: float = 0.2      # PPO clip range
    ent_coef: float = 0.01       # Entropy coefficient
    vf_coef: float = 0.5         # Value function coefficient
    max_grad_norm: float = 0.5   # Gradient clipping
    
    # Training parameters
    total_timesteps: int = 100000
    eval_freq: int = 5000        # Evaluation frequency
    n_eval_episodes: int = 5     # Episodes per evaluation
    
    # Model architecture
    policy_type: str = "MlpPolicy"
    net_arch: Dict[str, Any] = field(default_factory=lambda: {
        "pi": [64, 64],  # Policy network
        "vf": [64, 64],  # Value network
    })


@dataclass
class Config:
    """Master configuration combining all components."""
    
    building: BuildingConfig = field(default_factory=BuildingConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    
    # Paths
    results_dir: str = "results"
    models_dir: str = "results/models"
    logs_dir: str = "results/logs"
    figures_dir: str = "results/figures"


# Default configuration instance
default_config = Config()
