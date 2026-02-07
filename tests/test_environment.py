"""
Tests for HVAC Environment and Components.
"""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.environment.pmv_calculator import calculate_pmv, calculate_ppd, get_comfort_category
from src.environment.building_simulation import HVACEnv
from src.config import Config, default_config


class TestPMVCalculator:
    """Tests for PMV/PPD calculation."""
    
    def test_pmv_neutral_conditions(self):
        """PMV should be near 0 for neutral conditions."""
        pmv = calculate_pmv(
            air_temp=22.0,
            radiant_temp=22.0,
            relative_humidity=50.0,
            air_velocity=0.1,
            metabolic_rate=1.2,
            clothing_insulation=0.7,
        )
        # Should be close to neutral
        assert -0.5 < pmv < 0.5, f"Expected neutral PMV, got {pmv}"
    
    def test_pmv_cold_conditions(self):
        """PMV should be negative for cold conditions."""
        pmv = calculate_pmv(
            air_temp=16.0,
            radiant_temp=16.0,
            relative_humidity=50.0,
            air_velocity=0.1,
            metabolic_rate=1.0,
            clothing_insulation=0.5,
        )
        assert pmv < 0, f"Expected negative PMV for cold conditions, got {pmv}"
    
    def test_pmv_hot_conditions(self):
        """PMV should be positive for hot conditions."""
        pmv = calculate_pmv(
            air_temp=30.0,
            radiant_temp=30.0,
            relative_humidity=60.0,
            air_velocity=0.1,
            metabolic_rate=1.2,
            clothing_insulation=0.5,
        )
        assert pmv > 0, f"Expected positive PMV for hot conditions, got {pmv}"
    
    def test_pmv_bounds(self):
        """PMV should be clamped to [-3, 3]."""
        pmv_cold = calculate_pmv(
            air_temp=5.0, radiant_temp=5.0, relative_humidity=50.0,
            air_velocity=0.1, metabolic_rate=1.0, clothing_insulation=0.3,
        )
        pmv_hot = calculate_pmv(
            air_temp=40.0, radiant_temp=40.0, relative_humidity=80.0,
            air_velocity=0.1, metabolic_rate=2.0, clothing_insulation=1.0,
        )
        assert -3 <= pmv_cold <= 3
        assert -3 <= pmv_hot <= 3
    
    def test_ppd_minimum(self):
        """PPD minimum should be 5% at PMV=0."""
        ppd = calculate_ppd(0.0)
        assert ppd >= 5.0, f"Expected PPD >= 5%, got {ppd}%"
        assert ppd < 10.0, f"Expected PPD near minimum at PMV=0"
    
    def test_ppd_symmetry(self):
        """PPD should be symmetric around PMV=0."""
        ppd_neg = calculate_ppd(-1.0)
        ppd_pos = calculate_ppd(1.0)
        assert abs(ppd_neg - ppd_pos) < 0.1, "PPD should be symmetric"
    
    def test_comfort_categories(self):
        """Test comfort category classification."""
        assert get_comfort_category(0.0) == "A"
        assert get_comfort_category(0.15) == "A"
        assert get_comfort_category(0.3) == "B"
        assert get_comfort_category(0.6) == "C"
        assert get_comfort_category(1.5) == "Outside"


class TestHVACEnvironment:
    """Tests for HVAC Gymnasium environment."""
    
    def test_environment_creation(self):
        """Environment should be created without errors."""
        env = HVACEnv()
        assert env is not None
    
    def test_observation_space(self):
        """Observation space should have correct shape."""
        env = HVACEnv()
        assert env.observation_space.shape == (6,)
    
    def test_action_space_continuous(self):
        """Continuous action space should have correct shape."""
        env = HVACEnv(continuous_action=True)
        assert env.action_space.shape == (1,)
    
    def test_action_space_discrete(self):
        """Discrete action space should have 3 actions."""
        env = HVACEnv(continuous_action=False)
        assert env.action_space.n == 3
    
    def test_reset(self):
        """Reset should return valid observation and info."""
        env = HVACEnv()
        obs, info = env.reset()
        
        assert obs.shape == (6,)
        assert np.all(obs >= -1.0) and np.all(obs <= 1.0)
        assert "indoor_temp" in info
        assert "hour" in info
    
    def test_step(self):
        """Step should return valid outputs."""
        env = HVACEnv(continuous_action=True)
        env.reset()
        
        action = np.array([0.0])
        obs, reward, terminated, truncated, info = env.step(action)
        
        assert obs.shape == (6,)
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert "energy" in info
        assert "pmv" in info
    
    def test_episode_length(self):
        """Episode should truncate after episode_length steps."""
        env = HVACEnv(continuous_action=True)
        env.reset()
        
        done = False
        steps = 0
        while not done:
            obs, reward, terminated, truncated, info = env.step(np.array([0.0]))
            done = terminated or truncated
            steps += 1
            if steps > 200:  # Safety limit
                break
        
        assert steps == env.env_config.episode_length
    
    def test_heating_increases_temperature(self):
        """Setting high setpoint should increase temperature."""
        env = HVACEnv(continuous_action=True)
        env.reset()
        
        # Start with a cold room
        env.indoor_temp = 18.0
        env.hvac_setpoint = 18.0
        initial_temp = env.indoor_temp
        
        # Apply heating (increase setpoint)
        for _ in range(10):
            env.step(np.array([1.0]))  # Max increase action
        
        # Temperature should increase (towards setpoint)
        assert env.indoor_temp > initial_temp or env.indoor_temp > 20.0
    
    def test_reward_negative(self):
        """Reward should be negative (we minimize cost)."""
        env = HVACEnv(continuous_action=True)
        env.reset()
        
        _, reward, _, _, _ = env.step(np.array([0.0]))
        
        # Reward is negative because we penalize energy and discomfort
        assert reward <= 0, f"Expected non-positive reward, got {reward}"
    
    def test_episode_summary(self):
        """Episode summary should have all required metrics."""
        env = HVACEnv(continuous_action=True)
        env.reset()
        
        # Run a few steps
        for _ in range(10):
            env.step(np.array([0.0]))
        
        summary = env.get_episode_summary()
        
        assert "total_energy" in summary
        assert "mean_pmv" in summary
        assert "total_reward" in summary
        assert summary["total_energy"] >= 0


class TestConfiguration:
    """Tests for configuration system."""
    
    def test_default_config(self):
        """Default config should have all required fields."""
        config = default_config
        
        assert hasattr(config, "building")
        assert hasattr(config, "environment")
        assert hasattr(config, "reward")
        assert hasattr(config, "agent")
    
    def test_reward_weights_sum(self):
        """Reward weights should sum to 1 (by default)."""
        config = default_config
        total = config.reward.omega_energy + config.reward.omega_comfort
        assert abs(total - 1.0) < 0.01
    
    def test_temperature_bounds_valid(self):
        """Temperature bounds should be physically reasonable."""
        config = default_config
        
        assert 15 <= config.building.temp_setpoint_min <= 20
        assert 24 <= config.building.temp_setpoint_max <= 30
        assert config.building.temp_setpoint_min < config.building.temp_setpoint_max


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
