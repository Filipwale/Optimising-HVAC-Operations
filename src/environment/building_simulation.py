"""
HVAC Building Simulation Environment.

A Gymnasium-compatible environment for training RL agents to optimize
HVAC setpoints for energy efficiency and thermal comfort.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, Dict, Any

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config import Config, default_config
from src.environment.pmv_calculator import calculate_pmv, calculate_ppd


class HVACEnv(gym.Env):
    """
    HVAC Control Environment for Reinforcement Learning.
    
    State Space (6 dimensions):
        - Indoor temperature (normalized)
        - Outdoor temperature (normalized)
        - Relative humidity (normalized)
        - Occupancy level (0-1)
        - Hour of day (cyclical encoding: sin)
        - Hour of day (cyclical encoding: cos)
    
    Action Space:
        - Continuous: HVAC setpoint adjustment in [-1, 1] mapped to temperature change
        - Or Discrete: {decrease, maintain, increase} setpoint
    
    Reward:
        Multi-objective reward balancing energy consumption and comfort (PMV).
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}
    
    def __init__(
        self,
        config: Optional[Config] = None,
        continuous_action: bool = True,
        render_mode: Optional[str] = None,
    ):
        """
        Initialize the HVAC environment.
        
        Args:
            config: Configuration object, uses default if None
            continuous_action: If True, use continuous action space
            render_mode: Rendering mode ("human" or "rgb_array")
        """
        super().__init__()
        
        self.config = config or default_config
        self.render_mode = render_mode
        self.continuous_action = continuous_action
        
        # Unpack configuration
        self.building = self.config.building
        self.env_config = self.config.environment
        self.reward_config = self.config.reward
        
        # Define action space
        if continuous_action:
            # Continuous action: setpoint adjustment [-2°C, +2°C]
            self.action_space = spaces.Box(
                low=-1.0, high=1.0, shape=(1,), dtype=np.float32
            )
            self.action_scale = 2.0  # Maps [-1,1] to [-2°C, +2°C]
        else:
            # Discrete actions: 0=decrease, 1=maintain, 2=increase
            self.action_space = spaces.Discrete(3)
            self.discrete_action_map = {0: -1.0, 1: 0.0, 2: 1.0}
        
        # Define observation space (all normalized to [0, 1] or [-1, 1])
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(6,),
            dtype=np.float32,
        )
        
        # State variables
        self.current_step = 0
        self.indoor_temp = 22.0  # Starting indoor temperature
        self.outdoor_temp = 15.0
        self.humidity = 50.0
        self.hvac_setpoint = 22.0
        self.current_hour = 8.0  # Start at 8 AM
        
        # Episode tracking
        self.episode_energy = 0.0
        self.episode_comfort_violations = 0
        self.episode_data = []
        
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset the environment for a new episode.
        
        Args:
            seed: Random seed for reproducibility
            options: Additional options (e.g., start_hour, start_temp)
        
        Returns:
            Initial observation and info dict
        """
        super().reset(seed=seed)
        
        # Initialize state with some randomness
        self.current_step = 0
        self.current_hour = self.np_random.uniform(0, 24) if options is None else options.get("start_hour", 8.0)
        self.indoor_temp = self.np_random.uniform(20, 24) if options is None else options.get("start_temp", 22.0)
        self.outdoor_temp = self._get_outdoor_temp()
        self.humidity = self.np_random.uniform(40, 60)
        self.hvac_setpoint = self.indoor_temp
        
        # Reset episode tracking
        self.episode_energy = 0.0
        self.episode_comfort_violations = 0
        self.episode_data = []
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one step in the environment.
        
        Args:
            action: HVAC setpoint adjustment
        
        Returns:
            observation, reward, terminated, truncated, info
        """
        # Parse action
        if self.continuous_action:
            setpoint_change = float(action[0]) * self.action_scale
        else:
            setpoint_change = self.discrete_action_map[int(action)]
        
        # Update HVAC setpoint with bounds
        self.hvac_setpoint = np.clip(
            self.hvac_setpoint + setpoint_change,
            self.building.temp_setpoint_min,
            self.building.temp_setpoint_max,
        )
        
        # Simulate thermal dynamics
        self._simulate_thermal_dynamics()
        
        # Calculate HVAC energy consumption
        energy = self._calculate_energy()
        
        # Calculate comfort metrics
        pmv, ppd = self._calculate_comfort()
        
        # Calculate reward
        reward = self._calculate_reward(energy, pmv)
        
        # Update episode tracking
        self.episode_energy += energy
        if abs(pmv) > 0.5:
            self.episode_comfort_violations += 1
        
        self.episode_data.append({
            "step": self.current_step,
            "hour": self.current_hour,
            "indoor_temp": self.indoor_temp,
            "outdoor_temp": self.outdoor_temp,
            "setpoint": self.hvac_setpoint,
            "energy": energy,
            "pmv": pmv,
            "ppd": ppd,
            "reward": reward,
        })
        
        # Advance time
        self.current_step += 1
        self.current_hour = (self.current_hour + self.env_config.timestep_minutes / 60.0) % 24.0
        self.outdoor_temp = self._get_outdoor_temp()
        
        # Check termination
        terminated = False  # No terminal states in this environment
        truncated = self.current_step >= self.env_config.episode_length
        
        observation = self._get_observation()
        info = self._get_info()
        info.update({
            "energy": energy,
            "pmv": pmv,
            "ppd": ppd,
            "setpoint": self.hvac_setpoint,
        })
        
        return observation, reward, terminated, truncated, info
    
    def _simulate_thermal_dynamics(self) -> None:
        """
        Simulate building thermal dynamics using RC-network model.
        
        Updates indoor temperature based on:
        - Heat transfer through envelope
        - HVAC heating/cooling
        - Internal gains (occupants, equipment)
        """
        dt = self.env_config.timestep_minutes * 60.0  # Convert to seconds
        
        # Heat transfer through envelope (conduction)
        Q_envelope = (self.outdoor_temp - self.indoor_temp) / self.building.thermal_resistance
        
        # HVAC heat transfer (proportional control towards setpoint)
        temp_error = self.hvac_setpoint - self.indoor_temp
        hvac_power = np.clip(
            temp_error * 500.0,  # Proportional gain
            -self.building.hvac_power_max,
            self.building.hvac_power_max,
        )
        
        # Internal heat gains
        occupancy = self._get_occupancy()
        Q_internal = (
            occupancy * self.building.occupant_heat_gain * 5  # Assume 5 occupants max
            + self.building.equipment_heat_gain
        )
        
        # Temperature change using RC model
        dT = (dt / self.building.thermal_capacitance) * (
            Q_envelope + hvac_power + Q_internal
        )
        
        self.indoor_temp += dT
        
        # Clamp to reasonable bounds
        self.indoor_temp = np.clip(self.indoor_temp, 10.0, 35.0)
    
    def _calculate_energy(self) -> float:
        """
        Calculate HVAC energy consumption (W).
        
        Returns energy based on the heating/cooling required to maintain setpoint.
        """
        temp_error = abs(self.hvac_setpoint - self.indoor_temp)
        
        # Power required (simplified model)
        if self.indoor_temp < self.hvac_setpoint:
            # Heating mode
            power = min(temp_error * 200.0, self.building.hvac_power_max)
            energy = power / self.building.hvac_cop_heating
        else:
            # Cooling mode
            power = min(temp_error * 200.0, self.building.hvac_power_max)
            energy = power / self.building.hvac_cop_cooling
        
        return energy
    
    def _calculate_comfort(self) -> Tuple[float, float]:
        """
        Calculate PMV and PPD for current conditions.
        """
        # Assume radiant temperature ≈ indoor air temperature
        pmv = calculate_pmv(
            air_temp=self.indoor_temp,
            radiant_temp=self.indoor_temp,
            relative_humidity=self.humidity,
            air_velocity=self.building.air_velocity,
            metabolic_rate=self.building.metabolic_rate,
            clothing_insulation=self.building.clothing_insulation,
        )
        ppd = calculate_ppd(pmv)
        
        return pmv, ppd
    
    def _calculate_reward(self, energy: float, pmv: float) -> float:
        """
        Calculate multi-objective reward.
        
        Reward = -(ω₁ × normalized_energy + ω₂ × |PMV|)
        
        Negative because we want to minimize both energy and discomfort.
        """
        # Normalize energy to [0, 1]
        normalized_energy = energy / self.reward_config.energy_normalizer
        
        # Comfort deviation from target PMV
        comfort_deviation = abs(pmv - self.reward_config.pmv_target)
        comfort_penalty = comfort_deviation * self.reward_config.comfort_penalty_scale
        
        # Multi-objective reward
        reward = -(
            self.reward_config.omega_energy * normalized_energy
            + self.reward_config.omega_comfort * comfort_penalty
        )
        
        # Additional penalty for temperature constraint violations
        if self.indoor_temp < self.building.temp_setpoint_min - 2:
            reward -= self.reward_config.temperature_violation_penalty
        if self.indoor_temp > self.building.temp_setpoint_max + 2:
            reward -= self.reward_config.temperature_violation_penalty
        
        return reward
    
    def _get_outdoor_temp(self) -> float:
        """
        Get outdoor temperature based on time of day (sinusoidal model).
        """
        # Peak temperature at 3 PM (hour 15), minimum at 3 AM
        phase = (self.current_hour - 15.0) * (2 * np.pi / 24.0)
        return (
            self.env_config.outdoor_temp_mean
            + self.env_config.outdoor_temp_amplitude * np.cos(phase)
        )
    
    def _get_occupancy(self) -> float:
        """
        Get occupancy level for current hour.
        """
        hour_int = int(self.current_hour) % 24
        return self.env_config.occupancy_schedule.get(hour_int, 0.0)
    
    def _get_observation(self) -> np.ndarray:
        """
        Get normalized observation vector.
        """
        # Normalize indoor temperature
        temp_norm = 2.0 * (self.indoor_temp - self.env_config.temp_indoor_min) / (
            self.env_config.temp_indoor_max - self.env_config.temp_indoor_min
        ) - 1.0
        
        # Normalize outdoor temperature (use wider range for outdoor)
        outdoor_norm = 2.0 * (self.outdoor_temp - self.env_config.temp_indoor_min) / (
            self.env_config.temp_indoor_max - self.env_config.temp_indoor_min
        ) - 1.0
        
        # Normalize humidity
        humidity_norm = 2.0 * (self.humidity - self.env_config.humidity_min) / (
            self.env_config.humidity_max - self.env_config.humidity_min
        ) - 1.0
        
        # Occupancy (already 0-1, scale to [-1, 1])
        occupancy_norm = 2.0 * self._get_occupancy() - 1.0
        
        # Cyclical time encoding
        hour_sin = np.sin(2 * np.pi * self.current_hour / 24.0)
        hour_cos = np.cos(2 * np.pi * self.current_hour / 24.0)
        
        # Clamp all values to observation space bounds
        return np.clip(np.array([
            temp_norm,
            outdoor_norm,
            humidity_norm,
            occupancy_norm,
            hour_sin,
            hour_cos,
        ], dtype=np.float32), -1.0, 1.0)
    
    def _get_info(self) -> Dict[str, Any]:
        """
        Get additional info dictionary.
        """
        return {
            "indoor_temp": self.indoor_temp,
            "outdoor_temp": self.outdoor_temp,
            "humidity": self.humidity,
            "occupancy": self._get_occupancy(),
            "hour": self.current_hour,
            "step": self.current_step,
            "episode_energy": self.episode_energy,
            "episode_comfort_violations": self.episode_comfort_violations,
        }
    
    def get_episode_summary(self) -> Dict[str, Any]:
        """
        Get summary statistics for the completed episode.
        """
        if not self.episode_data:
            return {}
        
        import pandas as pd
        df = pd.DataFrame(self.episode_data)
        
        return {
            "total_energy": df["energy"].sum(),
            "mean_energy": df["energy"].mean(),
            "mean_pmv": df["pmv"].mean(),
            "mean_abs_pmv": df["pmv"].abs().mean(),
            "pmv_std": df["pmv"].std(),
            "mean_ppd": df["ppd"].mean(),
            "total_reward": df["reward"].sum(),
            "comfort_violations": self.episode_comfort_violations,
            "mean_indoor_temp": df["indoor_temp"].mean(),
            "temp_std": df["indoor_temp"].std(),
        }
    
    def render(self) -> Optional[np.ndarray]:
        """
        Render the environment (placeholder for visualization).
        """
        if self.render_mode == "human":
            print(
                f"Step {self.current_step:3d} | "
                f"Hour {self.current_hour:5.1f} | "
                f"T_in {self.indoor_temp:5.1f}°C | "
                f"T_out {self.outdoor_temp:5.1f}°C | "
                f"Setpoint {self.hvac_setpoint:5.1f}°C"
            )
        return None
    
    def close(self) -> None:
        """Clean up resources."""
        pass
