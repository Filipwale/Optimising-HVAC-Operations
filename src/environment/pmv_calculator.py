"""
PMV (Predicted Mean Vote) and PPD (Predicted Percentage Dissatisfied) Calculator.

Implements the Fanger comfort model following ISO 7730:2005 standard.
PMV predicts mean thermal sensation on a scale from -3 (cold) to +3 (hot).
"""

import numpy as np
from typing import Tuple


def calculate_pmv(
    air_temp: float,
    radiant_temp: float,
    relative_humidity: float,
    air_velocity: float,
    metabolic_rate: float = 1.2,
    clothing_insulation: float = 0.7,
) -> float:
    """
    Calculate Predicted Mean Vote (PMV) using the Fanger model.
    
    Args:
        air_temp: Air temperature (°C)
        radiant_temp: Mean radiant temperature (°C)
        relative_humidity: Relative humidity (%)
        air_velocity: Air velocity (m/s)
        metabolic_rate: Metabolic rate (met), 1 met = 58.15 W/m²
        clothing_insulation: Clothing insulation (clo), 1 clo = 0.155 m²K/W
    
    Returns:
        PMV value on scale from -3 (cold) to +3 (hot), 0 is neutral.
    
    Reference:
        ISO 7730:2005, ASHRAE Standard 55
    """
    # Convert units
    M = metabolic_rate * 58.15  # W/m² (met to W/m²)
    W = 0  # External work, typically 0 for office work
    I_cl = clothing_insulation * 0.155  # m²K/W (clo to SI units)
    
    # Water vapor pressure (Pa) using simplified formula
    p_sat = 610.78 * np.exp((17.27 * air_temp) / (air_temp + 237.3))
    p_a = (relative_humidity / 100.0) * p_sat
    
    # Clothing surface area factor
    if I_cl <= 0.078:
        f_cl = 1.0 + 1.290 * I_cl
    else:
        f_cl = 1.05 + 0.645 * I_cl
    
    # Clothing surface temperature (iterative calculation)
    t_cl = _calculate_clothing_temp(
        air_temp, radiant_temp, air_velocity, M, W, I_cl, f_cl
    )
    
    # Convective heat transfer coefficient
    h_c = _calculate_convective_coefficient(t_cl, air_temp, air_velocity)
    
    # PMV calculation using Fanger's equation
    pmv = _fanger_pmv(
        M, W, I_cl, f_cl, air_temp, radiant_temp, p_a, t_cl, h_c
    )
    
    # Clamp to valid range
    return np.clip(pmv, -3.0, 3.0)


def _calculate_clothing_temp(
    t_a: float,
    t_r: float,
    v: float,
    M: float,
    W: float,
    I_cl: float,
    f_cl: float,
    max_iter: int = 100,
    tol: float = 0.001,
) -> float:
    """
    Iteratively calculate clothing surface temperature.
    
    Uses Newton-Raphson iteration to solve the heat balance equation.
    Includes numerical stability safeguards.
    """
    # Initial guess: close to skin temperature
    t_cl = 35.7 - 0.028 * (M - W)
    
    # Clamp radiant temp to reasonable range to prevent overflow
    t_r_safe = np.clip(t_r, -50.0, 60.0)
    t_a_safe = np.clip(t_a, -50.0, 60.0)
    
    for _ in range(max_iter):
        # Clamp t_cl to prevent numerical overflow
        t_cl = np.clip(t_cl, -20.0, 60.0)
        
        h_c = _calculate_convective_coefficient(t_cl, t_a_safe, v)
        
        # Calculate radiation term with bounds checking
        t_cl_k = t_cl + 273.0
        t_r_k = t_r_safe + 273.0
        
        # Prevent extreme values
        t_cl_k = np.clip(t_cl_k, 200.0, 350.0)
        t_r_k = np.clip(t_r_k, 200.0, 350.0)
        
        rad_term = 3.96e-8 * f_cl * (t_cl_k ** 4 - t_r_k ** 4)
        conv_term = f_cl * h_c * (t_cl - t_a_safe)
        
        # Heat balance equation for clothing surface
        t_cl_new = 35.7 - 0.028 * (M - W) - I_cl * (rad_term + conv_term)
        
        # Clamp new value
        t_cl_new = np.clip(t_cl_new, -20.0, 60.0)
        
        if abs(t_cl_new - t_cl) < tol:
            return t_cl_new
        
        # Apply damping for stability
        t_cl = 0.5 * t_cl + 0.5 * t_cl_new
    
    return t_cl


def _calculate_convective_coefficient(
    t_cl: float, t_a: float, v: float
) -> float:
    """
    Calculate convective heat transfer coefficient.
    
    Uses the greater of natural and forced convection.
    """
    # Natural convection
    h_c_natural = 2.38 * abs(t_cl - t_a) ** 0.25
    
    # Forced convection
    h_c_forced = 12.1 * np.sqrt(v)
    
    return max(h_c_natural, h_c_forced)


def _fanger_pmv(
    M: float,
    W: float,
    I_cl: float,
    f_cl: float,
    t_a: float,
    t_r: float,
    p_a: float,
    t_cl: float,
    h_c: float,
) -> float:
    """
    Calculate PMV using Fanger's thermal comfort equation.
    """
    # Metabolic heat production minus external work
    H = M - W
    
    # Heat loss components
    # 1. Heat loss through skin (sensible + evaporative)
    E_sk = 0.42 * (H - 58.15)  # Skin evaporative heat loss
    E_res_s = 0.0014 * M * (34.0 - t_a)  # Respiratory sensible
    E_res_l = 1.7e-5 * M * (5867.0 - p_a)  # Respiratory latent
    E_diff = 3.05e-3 * (5733.0 - 6.99 * H - p_a)  # Diffusion through skin
    
    # 2. Heat loss from clothing surface (radiation + convection)
    R_cl = 3.96e-8 * f_cl * ((t_cl + 273.0) ** 4 - (t_r + 273.0) ** 4)
    C_cl = f_cl * h_c * (t_cl - t_a)
    
    # Thermal sensation coefficient
    ts_coef = 0.303 * np.exp(-0.036 * M) + 0.028
    
    # PMV equation
    pmv = ts_coef * (
        H
        - E_diff
        - max(0, E_sk)
        - E_res_s
        - E_res_l
        - R_cl
        - C_cl
    )
    
    return pmv


def calculate_ppd(pmv: float) -> float:
    """
    Calculate Predicted Percentage Dissatisfied (PPD) from PMV.
    
    Args:
        pmv: Predicted Mean Vote value (-3 to +3)
    
    Returns:
        PPD as percentage (5% minimum even at PMV=0)
    
    Reference:
        ISO 7730:2005, Equation 5
    """
    ppd = 100.0 - 95.0 * np.exp(
        -(0.03353 * pmv ** 4 + 0.2179 * pmv ** 2)
    )
    return np.clip(ppd, 5.0, 100.0)


def calculate_comfort_metrics(
    air_temp: float,
    radiant_temp: float,
    relative_humidity: float,
    air_velocity: float = 0.1,
    metabolic_rate: float = 1.2,
    clothing_insulation: float = 0.7,
) -> Tuple[float, float]:
    """
    Convenience function to calculate both PMV and PPD.
    
    Args:
        air_temp: Air temperature (°C)
        radiant_temp: Mean radiant temperature (°C)
        relative_humidity: Relative humidity (%)
        air_velocity: Air velocity (m/s), default 0.1
        metabolic_rate: Metabolic rate (met), default 1.2 (office)
        clothing_insulation: Clothing insulation (clo), default 0.7
    
    Returns:
        Tuple of (PMV, PPD)
    """
    pmv = calculate_pmv(
        air_temp, radiant_temp, relative_humidity,
        air_velocity, metabolic_rate, clothing_insulation
    )
    ppd = calculate_ppd(pmv)
    return pmv, ppd


# Comfort category thresholds from ISO 7730
COMFORT_CATEGORIES = {
    "A": {"pmv_range": (-0.2, 0.2), "ppd_max": 6},
    "B": {"pmv_range": (-0.5, 0.5), "ppd_max": 10},
    "C": {"pmv_range": (-0.7, 0.7), "ppd_max": 15},
}


def get_comfort_category(pmv: float) -> str:
    """
    Determine the ISO 7730 comfort category based on PMV.
    
    Returns:
        Category "A", "B", "C", or "Outside" if PMV exceeds all thresholds.
    """
    abs_pmv = abs(pmv)
    
    if abs_pmv <= 0.2:
        return "A"
    elif abs_pmv <= 0.5:
        return "B"
    elif abs_pmv <= 0.7:
        return "C"
    else:
        return "Outside"
