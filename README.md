# Optimising HVAC Operation Using Reinforcement Learning

A simulation demonstrating intelligent HVAC control through Reinforcement Learning, balancing energy efficiency with thermal comfort.

## Context

**The Dual Challenge**: The built environment must reduce energy consumption for net-zero goals while maintaining healthy indoor air quality and thermal comfort. Static setpoints often fail both objectives.

**Solution**: An RL agent learns optimal HVAC control policies by minimizing the multi-objective cost function:

$$J = \min \sum_{t=1}^{T} (\omega_1 \cdot Energy_t + \omega_2 \cdot |PMV_t|)$$

Where:
- $\omega_1$, $\omega_2$ are weights balancing carbon reduction vs. occupant wellbeing
- $PMV$ is the Predicted Mean Vote (-3 cold to +3 hot, 0 is ideal)


## Installation

```bash
cd /path/to/Optimising\ HVAC\ Operations
pip install -r requirements.txt
```

## Quick Start

### Train the Agent
```bash
python -m src.agent.train --timesteps 50000
```

### Evaluate Performance
```bash
python -m src.agent.train --eval --model results/models/best_model.zip
```

### Interactive Analysis
```bash
jupyter notebook notebooks/case_study.ipynb
```

## Project Structure

```
├── src/
│   ├── environment/
│   │   ├── building_simulation.py   # Gymnasium environment
│   │   └── pmv_calculator.py        # ISO 7730 comfort calculation
│   ├── agent/
│   │   ├── reward_function.py       # Multi-objective reward
│   │   └── train.py                 # Training script
│   ├── analysis/
│   │   └── visualize.py             # Plotting utilities
│   └── config.py                    # Hyperparameters
├── notebooks/
│   └── case_study.ipynb             # Interactive walkthrough
├── results/
│   ├── models/                      # Saved checkpoints
│   ├── logs/                        # TensorBoard logs
│   └── figures/                     # Generated plots
└── tests/                           # Unit tests
```

## Mathematical Foundation

### Thermal Dynamics (RC-Network Model)

$$T_{in}^{t+1} = T_{in}^t + \frac{\Delta t}{C} \left[ \frac{T_{out}^t - T_{in}^t}{R} + Q_{HVAC}^t + Q_{internal}^t \right]$$

Where:
- $C$ = Thermal capacitance of the zone (J/K)
- $R$ = Thermal resistance of the envelope (K/W)
- $Q_{HVAC}$ = Heating/cooling power (W)
- $Q_{internal}$ = Internal heat gains (occupants, equipment)

### Predicted Mean Vote (PMV)

Following ISO 7730 / ASHRAE Standard 55, PMV captures thermal sensation:
- Inputs: Air temperature, radiant temperature, humidity, air velocity, metabolic rate, clothing
- Output: PMV scale from -3 (cold) to +3 (hot), with 0 being thermally neutral

### PPD (Predicted Percentage Dissatisfied)

$$PPD = 100 - 95 \cdot e^{-(0.03353 \cdot PMV^4 + 0.2179 \cdot PMV^2)}$$

## Configuration

Key parameters in `src/config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `omega_1` | 0.5 | Energy penalty weight |
| `omega_2` | 0.5 | Comfort penalty weight |
| `learning_rate` | 3e-4 | PPO learning rate |
| `episode_length` | 96 | Steps per episode (24h @ 15min) |

## Results

After training, the agent learns to:
1. **Pre-cool/pre-heat** before occupancy peaks
2. **Widen deadbands** during unoccupied hours
3. **Balance trade-offs** based on configured weights

See `notebooks/case_study.ipynb` for detailed analysis and visualizations.

## Future Research Directions

1. **Multi-Zone Control**: Extend to buildings with multiple thermal zones
2. **Real Weather Integration**: Use forecast APIs for predictive control
3. **Model Predictive Control Comparison**: Benchmark RL against MPC
4. **Transfer Learning**: Train on simulation, fine-tune on real buildings
5. **Occupancy Prediction**: Integrate ML-based occupancy forecasting

## References

- ISO 7730:2005 - Ergonomics of the thermal environment
- ASHRAE Standard 55 - Thermal Environmental Conditions for Human Occupancy
- Schulman et al. (2017) - Proximal Policy Optimization Algorithms
- Zhang & Lam (2018) - Practical implementation of reinforcement learning for HVAC control

## License

MIT License - See LICENSE file for details.
