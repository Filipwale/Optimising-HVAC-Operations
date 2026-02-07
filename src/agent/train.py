"""
Training Script for HVAC RL Agent.

Uses Stable-Baselines3 PPO for training, with support for:
- TensorBoard logging
- Model checkpointing
- Evaluation callbacks
"""

import argparse
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional

import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config import Config, default_config
from src.environment.building_simulation import HVACEnv


def train_agent(
    config: Optional[Config] = None,
    total_timesteps: Optional[int] = None,
    log_dir: Optional[str] = None,
    save_path: Optional[str] = None,
    verbose: int = 1,
) -> "PPO":
    """
    Train a PPO agent on the HVAC environment.
    
    Args:
        config: Configuration object
        total_timesteps: Override for training timesteps
        log_dir: Directory for TensorBoard logs
        save_path: Path to save the trained model
        verbose: Verbosity level (0=none, 1=info, 2=debug)
    
    Returns:
        Trained PPO model
    """
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
    from stable_baselines3.common.monitor import Monitor
    
    config = config or default_config
    timesteps = total_timesteps or config.agent.total_timesteps
    
    # Setup directories
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = log_dir or os.path.join(config.logs_dir, f"ppo_{timestamp}")
    save_path = save_path or os.path.join(config.models_dir, f"ppo_{timestamp}")
    
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Create environments
    env = Monitor(HVACEnv(config=config, continuous_action=True))
    eval_env = Monitor(HVACEnv(config=config, continuous_action=True))
    
    # Setup callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(config.models_dir, "best"),
        log_path=log_dir,
        eval_freq=config.agent.eval_freq,
        n_eval_episodes=config.agent.n_eval_episodes,
        deterministic=True,
        render=False,
        verbose=verbose,
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=config.agent.eval_freq * 2,
        save_path=os.path.join(config.models_dir, "checkpoints"),
        name_prefix="hvac_ppo",
        verbose=verbose,
    )
    
    # Create model
    model = PPO(
        policy=config.agent.policy_type,
        env=env,
        learning_rate=config.agent.learning_rate,
        n_steps=config.agent.n_steps,
        batch_size=config.agent.batch_size,
        n_epochs=config.agent.n_epochs,
        gamma=config.agent.gamma,
        gae_lambda=config.agent.gae_lambda,
        clip_range=config.agent.clip_range,
        ent_coef=config.agent.ent_coef,
        vf_coef=config.agent.vf_coef,
        max_grad_norm=config.agent.max_grad_norm,
        tensorboard_log=log_dir,
        verbose=verbose,
        device="auto",
    )
    
    if verbose:
        print(f"Starting training for {timesteps:,} timesteps...")
        print(f"Logs: {log_dir}")
        print(f"Models: {save_path}")
    
    # Train
    model.learn(
        total_timesteps=timesteps,
        callback=[eval_callback, checkpoint_callback],
        progress_bar=True,
    )
    
    # Save final model
    final_path = f"{save_path}_final"
    model.save(final_path)
    if verbose:
        print(f"Training complete! Model saved to: {final_path}.zip")
    
    return model


def evaluate_agent(
    model_path: str,
    config: Optional[Config] = None,
    n_episodes: int = 10,
    render: bool = False,
    verbose: int = 1,
) -> dict:
    """
    Evaluate a trained agent.
    
    Args:
        model_path: Path to the saved model
        config: Configuration object
        n_episodes: Number of evaluation episodes
        render: Whether to render the environment
        verbose: Verbosity level
    
    Returns:
        Dictionary with evaluation metrics
    """
    from stable_baselines3 import PPO
    
    config = config or default_config
    
    # Load model
    model = PPO.load(model_path)
    
    # Create environment
    env = HVACEnv(
        config=config, 
        continuous_action=True,
        render_mode="human" if render else None,
    )
    
    # Run evaluation
    episode_rewards = []
    episode_energies = []
    episode_pmvs = []
    episode_lengths = []
    
    for ep in range(n_episodes):
        obs, info = env.reset()
        done = False
        episode_reward = 0
        steps = 0
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            steps += 1
            
            if render:
                env.render()
        
        summary = env.get_episode_summary()
        episode_rewards.append(episode_reward)
        episode_energies.append(summary.get("total_energy", 0))
        episode_pmvs.append(summary.get("mean_abs_pmv", 0))
        episode_lengths.append(steps)
        
        if verbose:
            print(
                f"Episode {ep+1:3d}: "
                f"Reward={episode_reward:8.2f}, "
                f"Energy={summary.get('total_energy', 0):8.2f}W, "
                f"|PMV|={summary.get('mean_abs_pmv', 0):5.2f}"
            )
    
    results = {
        "mean_reward": np.mean(episode_rewards),
        "std_reward": np.std(episode_rewards),
        "mean_energy": np.mean(episode_energies),
        "mean_abs_pmv": np.mean(episode_pmvs),
        "mean_episode_length": np.mean(episode_lengths),
        "n_episodes": n_episodes,
    }
    
    if verbose:
        print("\n=== Evaluation Summary ===")
        print(f"Mean Reward: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
        print(f"Mean Energy: {results['mean_energy']:.2f} W")
        print(f"Mean |PMV|:  {results['mean_abs_pmv']:.2f}")
    
    return results


def run_baseline(
    config: Optional[Config] = None,
    n_episodes: int = 10,
    strategy: str = "static",
    setpoint: float = 22.0,
    verbose: int = 1,
) -> dict:
    """
    Run a baseline controller for comparison.
    
    Args:
        config: Configuration object
        n_episodes: Number of episodes
        strategy: "static" (fixed setpoint) or "random"
        setpoint: Fixed setpoint for static strategy
        verbose: Verbosity level
    
    Returns:
        Dictionary with baseline metrics
    """
    config = config or default_config
    env = HVACEnv(config=config, continuous_action=True)
    
    episode_rewards = []
    episode_energies = []
    episode_pmvs = []
    
    for ep in range(n_episodes):
        obs, info = env.reset()
        done = False
        episode_reward = 0
        
        while not done:
            if strategy == "static":
                # No action (maintain current setpoint)
                action = np.array([0.0])
            else:
                # Random action
                action = env.action_space.sample()
            
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_reward += reward
        
        summary = env.get_episode_summary()
        episode_rewards.append(episode_reward)
        episode_energies.append(summary.get("total_energy", 0))
        episode_pmvs.append(summary.get("mean_abs_pmv", 0))
    
    results = {
        "strategy": strategy,
        "mean_reward": np.mean(episode_rewards),
        "std_reward": np.std(episode_rewards),
        "mean_energy": np.mean(episode_energies),
        "mean_abs_pmv": np.mean(episode_pmvs),
    }
    
    if verbose:
        print(f"\n=== Baseline ({strategy}) ===")
        print(f"Mean Reward: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
        print(f"Mean Energy: {results['mean_energy']:.2f} W")
        print(f"Mean |PMV|:  {results['mean_abs_pmv']:.2f}")
    
    return results


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Train or evaluate HVAC RL agent"
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Evaluate a trained model instead of training",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to model for evaluation",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=50000,
        help="Training timesteps (default: 50000)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Evaluation episodes (default: 10)",
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Run baseline comparison",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render environment during evaluation",
    )
    parser.add_argument(
        "-v", "--verbose",
        type=int,
        default=1,
        help="Verbosity level (0-2)",
    )
    
    args = parser.parse_args()
    
    # Create results directories
    os.makedirs("results/models", exist_ok=True)
    os.makedirs("results/logs", exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)
    
    if args.baseline:
        # Run baseline comparison
        print("Running baseline comparisons...")
        run_baseline(strategy="static", verbose=args.verbose)
        run_baseline(strategy="random", verbose=args.verbose)
    elif args.eval:
        # Evaluate trained model
        if args.model is None:
            # Try to find best model
            best_path = "results/models/best/best_model.zip"
            if os.path.exists(best_path):
                args.model = best_path
            else:
                print("Error: No model specified. Use --model path/to/model.zip")
                sys.exit(1)
        
        evaluate_agent(
            model_path=args.model,
            n_episodes=args.episodes,
            render=args.render,
            verbose=args.verbose,
        )
    else:
        # Train new model
        train_agent(
            total_timesteps=args.timesteps,
            verbose=args.verbose,
        )


if __name__ == "__main__":
    main()
