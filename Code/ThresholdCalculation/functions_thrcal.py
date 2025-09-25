"""
DESCRIPTION: Core functions for estimating beta mixture models.
AUTHOR: Pablo Ferri-Borredà
DATE: 24/09/25
"""

# MODULES IMPORT
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln
from tqdm import tqdm

# SETTINGS
EPS = 1e-12  # Epsilon for numerical stability to avoid log(0) or division by zero


# --- Utility Functions ---

def _beta_pdf(y: np.ndarray, a: float, b: float) -> np.ndarray:
    """
    Numerically stable probability density function for the Beta distribution.

    Args:
        y (np.ndarray): Input data, expected to be in [0, 1].
        a (float): Alpha shape parameter.
        b (float): Beta shape parameter.

    Returns:
        np.ndarray: The probability density at each point in y.
    """
    y = np.clip(y, EPS, 1 - EPS)
    log_pdf = (a - 1) * np.log(y) + (b - 1) * np.log(1 - y) - betaln(a, b)
    return np.exp(log_pdf)


def _moments_update_vec(r: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """
    Update beta parameters (a, b) using the method of moments.

    Args:
        r (np.ndarray): Responsibility weights for each data point.
        y (np.ndarray): The data points.

    Returns:
        Tuple[float, float]: Updated (a, b) parameters.
    """
    W = np.sum(r)
    if W < EPS:
        return 1.0, 1.0  # Return default non-informative prior if component vanishes

    m = np.sum(r * y) / W
    v = np.sum(r * (y - m) ** 2) / W

    # Prevent variance from being too small, which can cause instability
    if v < EPS:
        return 1.0, 1.0

    temp = m * (1 - m) / v - 1
    # Ensure parameters are positive
    a = max(m * temp, 1e-3)
    b = max((1 - m) * temp, 1e-3)
    return a, b


def compute_overlap(
        a_i: float, b_i: float, weight_i: float,
        a_j: float, b_j: float, weight_j: float,
        grid: np.ndarray
) -> float:
    """
    Calculates the overlapping area between two weighted beta distributions.

    Args:
        a_i, b_i (float): Parameters for the first beta distribution.
        weight_i (float): Weight of the first component.
        a_j, b_j (float): Parameters for the second beta distribution.
        weight_j (float): Weight of the second component.
        grid (np.ndarray): A grid of points (e.g., from np.linspace) to approximate the integral.

    Returns:
        float: The overlapping area integral.
    """
    f_i = weight_i * _beta_pdf(grid, a_i, b_i)
    f_j = weight_j * _beta_pdf(grid, a_j, b_j)
    return np.trapz(np.minimum(f_i, f_j), grid)


def compute_bic(loglik: float, k: int, n: int) -> float:
    """
    Computes the Bayesian Information Criterion (BIC).

    Args:
        loglik (float): The log-likelihood of the model.
        k (int): The number of free parameters in the model.
        n (int): The number of data points used for fitting.

    Returns:
        float: The BIC score.
    """
    return -2 * loglik + k * np.log(n)


# --- Model Estimation Functions ---

def estimate_single_beta(data: np.ndarray, max_iter: int = 100, tol: float = 1e-6) -> Dict[str, Any]:
    """
    Estimates a single Beta distribution using the method of moments.

    Args:
        data (np.ndarray): Input data.
        max_iter (int): Maximum number of iterations (though it usually converges in 1).
        tol (float): Tolerance for convergence.

    Returns:
        Dict[str, Any]: A dictionary containing model parameters and statistics.
    """
    cont_mask = (data > EPS) & (data < 1 - EPS)
    y = data[cont_mask]
    n = len(y)

    # Initialize with method of moments
    m = np.mean(y)
    v = np.var(y)
    temp = m * (1 - m) / (v + EPS) - 1
    a, b = max(m * temp, 1e-3), max((1 - m) * temp, 1e-3)

    ll_history = []
    for it in tqdm(range(max_iter), desc="Fitting Single Beta"):
        a_new, b_new = _moments_update_vec(np.ones_like(y), y)
        ll = np.sum(np.log(_beta_pdf(y, a_new, b_new) + EPS))
        ll_history.append(ll)

        if it > 0 and abs(ll_history[-1] - ll_history[-2]) < tol:
            break
        a, b = a_new, b_new

    return {
        'model': 'standard_beta', 'a': a, 'b': b, 'loglik': ll_history[-1],
        'k': 2, 'iterations': it + 1, 'BIC': compute_bic(ll_history[-1], 2, n)
    }


def estimate_two_component_beta(
        data: np.ndarray,
        max_iter: int = 100,
        tol: float = 1e-6,
        lambda_overlap: float = 100.0,
        lambda_placement: float = 100.0,
        heavy_component: str = 'right'
) -> Dict[str, Any]:
    """
    Estimates a two-component continuous Beta mixture model using a penalized EM algorithm.

    Args:
        data (np.ndarray): Input data.
        max_iter (int): Maximum number of iterations.
        tol (float): Convergence tolerance.
        lambda_overlap (float): Penalty strength for component overlap.
        lambda_placement (float): Penalty strength for component mean placement.
        heavy_component (str): Which component should have the larger mean.
                               Accepts 'right' (comp 2 > comp 1) or 'left' (comp 1 > comp 2).

    Returns:
        Dict[str, Any]: A dictionary containing model parameters and statistics.
    """
    cont_mask = (data > EPS) & (data < 1 - EPS)
    y = data[cont_mask]
    n = len(y)

    # Initialize parameters
    omega = 0.6  # Weight for the second component
    a1, b1, a2, b2 = 2, 2, 2, 2
    ll_history: List[float] = []

    def _objective_func(theta: np.ndarray, r: np.ndarray) -> float:
        a1_p, b1_p, a2_p, b2_p = theta
        ll_pen = -np.sum(
            (1 - r) * np.log(_beta_pdf(y, a1_p, b1_p) + EPS) +
            r * np.log(_beta_pdf(y, a2_p, b2_p) + EPS)
        )
        grid = np.linspace(0.001, 0.999, 100)
        overlap = compute_overlap(a1_p, b1_p, 1.0, a2_p, b2_p, 1.0, grid)
        penalty_overlap = lambda_overlap * overlap

        mean1 = a1_p / (a1_p + b1_p)
        mean2 = a2_p / (a2_p + b2_p)

        if heavy_component == 'right':
            # Penalize if mean of component 1 is greater than mean of component 2
            penalty_placement = lambda_placement * max(0, mean1 - mean2)
        elif heavy_component == 'left':
            # Penalize if mean of component 2 is greater than mean of component 1
            penalty_placement = lambda_placement * max(0, mean2 - mean1)
        else:
            penalty_placement = 0

        return ll_pen + penalty_overlap + penalty_placement

    for it in tqdm(range(max_iter), desc=f"Fitting 2-Comp Beta ({heavy_component} heavy)"):
        # E-step
        f1 = (1 - omega) * _beta_pdf(y, a1, b1)
        f2 = omega * _beta_pdf(y, a2, b2)
        total_density = f1 + f2 + EPS
        r = f2 / total_density

        # M-step
        omega = np.mean(r)
        a1, b1 = _moments_update_vec(1 - r, y)
        a2, b2 = _moments_update_vec(r, y)

        ll = np.sum(np.log(total_density + EPS))
        ll_history.append(ll)
        if it > 0 and abs(ll_history[-1] - ll_history[-2]) < tol:
            break

        # Penalized M-step update
        theta0 = np.array([a1, b1, a2, b2])
        res = minimize(_objective_func, theta0, args=(r,), method='L-BFGS-B', bounds=[(1e-3, None)] * 4)
        if res.success:
            a1, b1, a2, b2 = res.x

    return {
        'model': f'two_component_beta_{heavy_component}_heavy', 'omega': omega,
        'a1': a1, 'b1': b1, 'a2': a2, 'b2': b2, 'loglik': ll_history[-1],
        'k': 5, 'iterations': it + 1, 'BIC': compute_bic(ll_history[-1], 5, n)
    }


def estimate_three_component_beta(
        data: np.ndarray,
        max_iter: int = 100,
        tol: float = 1e-6,
        lambda_overlap: float = 50.0,
        lambda_placement: float = 198.0
) -> Dict[str, Any]:
    """
    Estimates a three-component continuous Beta mixture model using a penalized EM algorithm.

    Args:
        data (np.ndarray): Input data.
        max_iter (int): Maximum number of iterations.
        tol (float): Convergence tolerance.
        lambda_overlap (float): Penalty strength for component overlap.
        lambda_placement (float): Penalty strength for component mean placement.

    Returns:
        Dict[str, Any]: A dictionary containing model parameters and statistics.
    """
    cont_mask = (data > EPS) & (data < 1 - EPS)
    y = data[cont_mask]
    n = len(y)

    # Initialize parameters
    omega1, omega2, omega3 = 0.1, 0.5, 0.4
    a1, b1, a2, b2, a3, b3 = 2, 2, 2, 2, 2, 2
    ll_history: List[float] = []

    def _objective_func(theta: np.ndarray, r1: np.ndarray, r2: np.ndarray, r3: np.ndarray) -> float:
        a1_p, b1_p, a2_p, b2_p, a3_p, b3_p = theta
        ll_pen = -np.sum(
            r1 * np.log(_beta_pdf(y, a1_p, b1_p) + EPS) +
            r2 * np.log(_beta_pdf(y, a2_p, b2_p) + EPS) +
            r3 * np.log(_beta_pdf(y, a3_p, b3_p) + EPS)
        )
        grid = np.linspace(0.001, 0.999, 100)
        overlap12 = compute_overlap(a1_p, b1_p, 1.0, a2_p, b2_p, 1.0, grid)
        overlap13 = compute_overlap(a1_p, b1_p, 1.0, a3_p, b3_p, 1.0, grid)
        overlap23 = compute_overlap(a2_p, b2_p, 1.0, a3_p, b3_p, 1.0, grid)
        penalty_overlap = lambda_overlap * (overlap12 + overlap13 + overlap23)

        mean1 = a1_p / (a1_p + b1_p)
        mean2 = a2_p / (a2_p + b2_p)
        mean3 = a3_p / (a3_p + b3_p)
        # Penalize if means are not ordered: mean1 < mean2 < mean3
        penalty_placement = lambda_placement * (max(0, mean1 - mean2) + max(0, mean2 - mean3))

        return ll_pen + penalty_overlap + penalty_placement

    for it in tqdm(range(max_iter), desc="Fitting 3-Comp Beta"):
        # E-step
        f1 = omega1 * _beta_pdf(y, a1, b1)
        f2 = omega2 * _beta_pdf(y, a2, b2)
        f3 = omega3 * _beta_pdf(y, a3, b3)
        total_density = f1 + f2 + f3 + EPS

        r1 = f1 / total_density
        r2 = f2 / total_density
        r3 = f3 / total_density

        ll = np.sum(np.log(total_density + EPS))
        ll_history.append(ll)
        if it > 0 and abs(ll_history[-1] - ll_history[-2]) < tol:
            break

        # M-step
        omega1, omega2, omega3 = np.mean(r1), np.mean(r2), np.mean(r3)
        a1, b1 = _moments_update_vec(r1, y)
        a2, b2 = _moments_update_vec(r2, y)
        a3, b3 = _moments_update_vec(r3, y)

        # Penalized M-step update
        theta0 = np.array([a1, b1, a2, b2, a3, b3])
        res = minimize(_objective_func, theta0, args=(r1, r2, r3), method='L-BFGS-B', bounds=[(1e-3, None)] * 6)
        if res.success:
            a1, b1, a2, b2, a3, b3 = res.x

    return {
        'model': 'three_component_beta', 'omega1': omega1, 'omega2': omega2, 'omega3': omega3,
        'a1': a1, 'b1': b1, 'a2': a2, 'b2': b2, 'a3': a3, 'b3': b3,
        'loglik': ll_history[-1], 'k': 8, 'iterations': it + 1, 'BIC': compute_bic(ll_history[-1], 8, n)
    }