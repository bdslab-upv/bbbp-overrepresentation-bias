"""
DESCRIPTION: Main script to estimate and visualize beta mixture models.
AUTHOR: Pablo Ferri-Borredà
DATE: 24/09/25
"""

# MODULES IMPORT
import pickle
from os.path import join
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.axes import Axes
from scipy.optimize import brentq
from scipy.stats import beta

from ThresholdCalculation import functions_thrcal as fn

# --- CONFIGURATION ---
CONFIG = {
    # Data settings
    # you must update the following paths to point to your data
    'data_directory': 'path/to/your/data_directory',  # <-- Set your directory here
    'filename': 'your_filename.pkl',  # <-- Set your filename here
    # Training settings
    'full_train': True,
    'kfold_id': 0,
    # Filtering settings
    'drop_approx_collisions': False,
    'collision_threshold': 0.062,
    # EM algorithm settings
    'em_iterations': 100,
    'em_tolerance': 1e-6,
    # Penalty settings for penalized models
    'model2_lambda_overlap': 148.0,
    'model2_lambda_placement': 128.0,
    'model3_lambda_overlap': 50.0,
    'model3_lambda_placement': 198.0,
    'model4_lambda_overlap': 50.0,
    'model4_lambda_placement': 198.0,
    # Plotting settings
    'plot_font_size': 18,
}
# Derived settings
CONFIG['kfold'] = None if CONFIG['full_train'] else CONFIG['kfold_id']
CONFIG['filter_threshold'] = CONFIG['collision_threshold'] if CONFIG['drop_approx_collisions'] else -1.0


def load_and_prepare_data(config: Dict[str, Any], filepath: str) -> np.ndarray:
    """
    Loads and preprocesses the distance data from a specified file.

    The input file is expected to be a dictionary where keys represent data partitions
    (e.g., ('train', 'complete')) and values are pandas Series of Jaccard distances.

    Args:
        config (Dict[str, Any]): A dictionary containing configuration settings,
                                 such as which data split to use and the filtering threshold.
        filepath (str): The full path to the .pkl file containing the distance data, which is a
                        dictionary of pandas Series. The keys represent a specific partition
                        (e.g., train, test) and the values are pandas Series where the index is
                        a compound reference and the values are the nearest neighbor distances.

    Returns:
        np.ndarray: A 1D NumPy array of the filtered distance values.
    """

    print(f"Loading data from: {filepath}")
    with open(filepath, 'rb') as handle:
        distances_split = pickle.load(handle)

    if config['full_train']:
        data_key = ('train', 'complete')
    else:
        data_key = ('puretrain', f"kfold_{config['kfold']}")

    distances = distances_split[data_key]
    print(f"Data shape before filtering: {distances.shape}")

    filtered_distances = distances[distances > config['filter_threshold']]
    print(f"Data shape after filtering: {filtered_distances.shape}")
    return filtered_distances


def fit_and_evaluate_models(data: np.ndarray, config: Dict[str, Any]) -> Tuple[List[Dict], Dict]:
    """Fits all candidate models and selects the best one based on BIC."""
    print("\n--- Fitting Candidate Models ---")
    model1 = fn.estimate_single_beta(
        data, max_iter=config['em_iterations'], tol=config['em_tolerance']
    )

    model2 = fn.estimate_two_component_beta(
        data, max_iter=config['em_iterations'], tol=config['em_tolerance'],
        lambda_overlap=config['model2_lambda_overlap'],
        lambda_placement=config['model2_lambda_placement'],
        heavy_component='right'
    )

    model3 = fn.estimate_two_component_beta(
        data, max_iter=config['em_iterations'], tol=config['em_tolerance'],
        lambda_overlap=config['model3_lambda_overlap'],
        lambda_placement=config['model3_lambda_placement'],
        heavy_component='left'
    )

    model4 = fn.estimate_three_component_beta(
        data, max_iter=config['em_iterations'], tol=config['em_tolerance'],
        lambda_overlap=config['model4_lambda_overlap'],
        lambda_placement=config['model4_lambda_placement']
    )

    models = [model1, model2, model3, model4]

    print("\n--- Model Evaluation (BIC) ---")
    for m in models:
        print(f"{m['model']}: {m['BIC']:.2f}")

    best_model = min(models, key=lambda m: m['BIC'])
    print(f"\nBest model according to BIC: {best_model['model']}")
    return models, best_model


def calculate_threshold(model: Dict[str, Any]) -> float:
    """Calculates the intersection point between the first two components of a model."""
    print("\n--- Calculating Threshold ---")

    # Define the function whose root we want to find
    def f(x: float) -> float:
        return (model['omega1'] * beta.pdf(x, model['a1'], model['b1']) -
                model['omega2'] * beta.pdf(x, model['a2'], model['b2']))

    # Find the root using Brent's method
    try:
        x_eq = brentq(f, 1e-3, 1 - 1e-3)
        threshold = round(x_eq, 3)
        print(f"Intersection point (threshold) found at x = {threshold}")
        return threshold
    except ValueError:
        print("Could not find an intersection point in the given interval.")
        return np.nan


def plot_mixture_density(
        ax: Axes,
        model: Dict[str, Any],
        data: np.ndarray,
        title: str,
        threshold: float = None
):
    """
    Generic function to plot a fitted beta mixture density against a data histogram.

    Args:
        ax (Axes): The matplotlib axes object to plot on.
        model (Dict): The fitted model dictionary from the estimation functions.
        data (np.ndarray): The raw data for the histogram.
        title (str): The title for the plot.
        threshold (float, optional): If provided, plots a vertical line for the threshold.
    """
    x_grid = np.linspace(0.001, 0.999, 1000)
    colors = ['#1f77b4', '#2ca02c', '#9467bd']  # Blue, Green, Purple

    ax.hist(data, bins=50, density=True, alpha=0.3, color='lightgray',
            edgecolor='white', linewidth=1.2, label='Data Histogram')

    if model['model'].startswith('two_component'):
        # Comp 1 is 'high', Comp 2 is 'standard' in model3's original logic
        comp1 = (1 - model['omega']) * beta.pdf(x_grid, model['a1'], model['b1'])
        comp2 = model['omega'] * beta.pdf(x_grid, model['a2'], model['b2'])
        components = [comp1, comp2]
        labels = ['High Distances', 'Standard Distances']
        plot_colors = [colors[2], colors[1]]

    elif model['model'] == 'three_component_beta':
        comp1 = model['omega1'] * beta.pdf(x_grid, model['a1'], model['b1'])
        comp2 = model['omega2'] * beta.pdf(x_grid, model['a2'], model['b2'])
        comp3 = model['omega3'] * beta.pdf(x_grid, model['a3'], model['b3'])
        components = [comp1, comp2, comp3]
        labels = ['Near-Collision', 'Standard', 'High']
        plot_colors = colors

    else:  # Fallback for single beta or other models
        comp = beta.pdf(x_grid, model['a'], model['b'])
        components = [comp]
        labels = ['Standard Beta']
        plot_colors = [colors[1]]

    for comp, color, label in zip(components, plot_colors, labels):
        ax.plot(x_grid, comp, lw=2.5, color=color, label=label)
        ax.fill_between(x_grid, comp, color=color, alpha=0.1)

    if threshold is not None and not np.isnan(threshold):
        ax.axvline(threshold, color='red', linestyle='--', linewidth=2,
                   label=f'Threshold = {threshold:.3f}')
        ax.text(threshold + 0.01, ax.get_ylim()[1] * 0.8, 'Threshold',
                color='red', rotation=90, va='center', fontsize=12)

    ax.set_xlabel('Distance to Nearest Compound', labelpad=10)
    ax.set_ylabel('Density', labelpad=10)
    ax.set_title(title, pad=15)
    ax.legend(frameon=True, framealpha=0.85, edgecolor='gray', loc='upper right')


def main():
    """Main execution script."""
    # Setup plotting style
    sns.set_style("whitegrid")
    plt.rcParams.update({
        'font.size': CONFIG['plot_font_size'], 'font.family': 'serif',
        'axes.spines.top': False, 'axes.spines.right': False,
    })

    # 1. Load and process data
    distances_filepath = join(CONFIG['data_directory'], CONFIG['filename'])
    distances_data = load_and_prepare_data(CONFIG, distances_filepath)

    # 2. Fit models and find the best one
    all_models, best_model = fit_and_evaluate_models(distances_data, CONFIG)

    # 3. Perform post-analysis (e.g., threshold calculation on a specific model)
    model3 = all_models[2]
    model4 = all_models[3]
    calculated_threshold = calculate_threshold(model4)

    # 4. Plot results
    # Plot for the two-component model (Model 3)
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    plot_mixture_density(
        ax=ax1,
        model=model3,
        data=distances_data,
        title='Two-Component Mixture Density (No Approx. Collisions)'
    )
    plt.tight_layout()

    # Plot for the three-component model (Model 4)
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    plot_mixture_density(
        ax=ax2,
        model=model4,
        data=distances_data,
        title='Three-Component Mixture Density (No Exact Collisions)',
        threshold=calculated_threshold
    )
    plt.tight_layout()

    plt.show(block=True)


if __name__ == "__main__":
    main()
