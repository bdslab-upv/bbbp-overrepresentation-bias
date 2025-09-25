"""
DESCRIPTION: functions for overrepresentation-aware data splitting in cheminformatics.
AUTHOR: Pablo Ferri-Borredà
DATE: 23/09/25
"""

# MODULES IMPORT
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Dict, List, Tuple, Generator

import numpy as np
from pandas import DataFrame, concat
from sklearn.model_selection import train_test_split


# MAIN SPLITTING ORCHESTRATOR
def split_data(
        *,
        dataset: DataFrame,
        distances_frame: DataFrame,
        molecular_representations_prefix: str,
        molecular_descriptors_prefix: str,
        ecfp_column: str,
        label_column: str,
        inchi_column: str,
        threshold_approximate_collisions: float,
        shuffle_data: bool = True,
        test_ratio: float = 0.25,
        number_kfolds: int = 4,
        random_seed: int = 42
) -> Dict:
    """
    Orchestrates the entire data splitting process.

    This process includes:
    1.  An initial stratified train-test split.
    2.  Removal of exact collisions within each set and between sets.
    3.  Removal of approximate collisions.
    4.  Stratified sampling to ensure test sets are comparable.
    5.  Creation of cross-validation folds from the final training data.

    Args:
        dataset (DataFrame): The complete dataset to be split.
        distances_frame (DataFrame): A square DataFrame containing pairwise molecular distances.
        molecular_representations_prefix (str): Prefix for molecular representation columns.
        molecular_descriptors_prefix (str): Prefix for molecular descriptor columns.
        ecfp_column (str): Column name for Extended-Connectivity Fingerprints.
        label_column (str): Column name for the target label.
        inchi_column (str): Column name for the InChI key identifier.
        threshold_approximate_collisions (float): Distance threshold to consider molecules as approximate collision.
        shuffle_data (bool): If True, shuffle the dataset before splitting. Defaults to True.
        test_ratio (float): The proportion of the dataset to allocate to the test set. Defaults to 0.25.
        number_kfolds (int): The number of folds for cross-validation. Defaults to 4.
        random_seed (int): The seed for all random operations. Defaults to 42.

    Returns:
        Dict: A nested dictionary containing all data splits ('InChI', 'exact', 'exact_approximate')
              with their respective train, test, and cross-validation sets.
    """
    # 1. Initial Setup & Data Preparation
    if shuffle_data:
        dataset = dataset.sample(frac=1, replace=False, random_state=random_seed)

    mol_repr_ids = [c for c in dataset.columns if molecular_representations_prefix in c]
    mol_desc_ids = [c for c in dataset.columns if molecular_descriptors_prefix in c]
    feature_identifiers = [inchi_column] + mol_repr_ids + mol_desc_ids
    label_identifiers = [label_column]

    X = dataset[feature_identifiers]
    y = dataset[label_identifiers]

    # 2. Initial Stratified Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_ratio, random_state=random_seed, shuffle=True, stratify=y
    )
    train_df_initial = concat([X_train, y_train], axis=1)
    test_df_initial = concat([X_test, y_test], axis=1)

    # 3. Exact Collisions Removal
    # Remove collisions within the training set
    train_df_exact = _drop_internal_exact_collisions(train_df_initial, ecfp_column=ecfp_column,
                                                     label_column=label_column)
    # Remove collisions within the test set
    test_df_exact_internal = _drop_internal_exact_collisions(test_df_initial, ecfp_column=ecfp_column,
                                                             label_column=label_column)
    # Remove collisions from the test set that exist in the training set
    test_df_exact = _drop_exact_collisions_test(data_test=test_df_exact_internal, data_train=train_df_exact,
                                                ecfp_column=ecfp_column, label_column=label_column,
                                                inchi_column=inchi_column)

    # 4. Approximate Collisions Removal
    # Remove collisions within the training set
    train_df_final = _drop_internal_approximate_collisions(data=train_df_exact, distances_frame=distances_frame,
                                                           label_column=label_column,
                                                           threshold=threshold_approximate_collisions)
    # Remove collisions within the test set
    test_df_approx_internal = _drop_internal_approximate_collisions(data=test_df_exact, distances_frame=distances_frame,
                                                                    label_column=label_column,
                                                                    threshold=threshold_approximate_collisions)
    # Remove collisions from the test set that are similar to molecules in the training set
    test_df_final = _drop_approximate_collisions_test(data_test=test_df_approx_internal, data_train=train_df_final,
                                                      distances_frame=distances_frame, label_column=label_column,
                                                      threshold=threshold_approximate_collisions)

    # 5. Stratified Sampling of Test Sets
    # This ensures all test sets have the same size and class distribution as the most filtered one,
    # allowing for a fair comparison of model performance across different data cleaning levels.
    test_df_initial_sampled = _stratified_sample(
        frame2sample=test_df_initial, frame_reference=test_df_final,
        label_column=label_column, random_seed=random_seed
    )
    test_df_exact_sampled = _stratified_sample(
        frame2sample=test_df_exact, frame_reference=test_df_final,
        label_column=label_column, random_seed=random_seed
    )

    # 6. Final Data Arrangement
    data_split = {
        'InChI': {('train', 'complete'): train_df_initial, 'test': test_df_initial_sampled},
        'exact': {('train', 'complete'): train_df_exact, 'test': test_df_exact_sampled},
        'exact_approximate': {('train', 'complete'): train_df_final, 'test': test_df_final}
    }

    # 7. Cross-Validation Splitting
    data_split = _split_cross_validation(
        data_split=data_split, number_folds=number_kfolds,
        feature_identifiers=feature_identifiers, label_identifiers=label_identifiers
    )

    return data_split


def _drop_internal_exact_collisions(
        data: DataFrame, ecfp_column: str, label_column: str, keep_when_discrepancy: bool = False
) -> DataFrame:
    """Removes exact collisions from within a single DataFrame."""
    data[ecfp_column] = data[ecfp_column].apply(tuple)

    # Filter collisions with the same label
    mask_same_label = data[[ecfp_column, label_column]].duplicated()
    data = data[~mask_same_label]

    # Filter collisions with different labels
    mask_different_label = data[[ecfp_column]].duplicated(keep=keep_when_discrepancy)
    data = data[~mask_different_label]

    data[ecfp_column] = data[ecfp_column].apply(list)
    return data


def _drop_exact_collisions_test(
        *, data_test: DataFrame, data_train: DataFrame, ecfp_column: str, label_column: str, inchi_column: str
) -> DataFrame:
    """Removes exact collisions from the test set that are present in the train set."""
    train_size = data_train.shape[0]
    last_train_inchi = data_train[inchi_column].iloc[-1]

    data_merged = concat([data_train, data_test], axis=0)

    data_merged_filtered = _drop_internal_exact_collisions(data=data_merged, ecfp_column=ecfp_column,
                                                           label_column=label_column, keep_when_discrepancy='first')

    # Verify that no training data was deleted
    last_train_inchi_after_drop = data_merged_filtered[inchi_column].iloc[train_size - 1]
    if last_train_inchi != last_train_inchi_after_drop:
        raise ValueError('Training data was improperly filtered during test set cleaning.')

    return data_merged_filtered.iloc[train_size:]


def _drop_internal_approximate_collisions(
        *, data: DataFrame, distances_frame: DataFrame, label_column: str, threshold: float
) -> DataFrame:
    """
    Removes approximate collisions from within a single DataFrame.

    This logic keeps all molecules that are not direct near-duplicates of each other.
    For a similarity chain A-B-C, it will remove B but keep both A and C,
    as they are not directly similar.
    """
    original_indexes = data.index.tolist()

    # 1. Efficiently find all similar pairs with matching labels
    dist_stacked = distances_frame.stack().reset_index()
    dist_stacked.columns = ['MOLECULE_INDEX_1', 'MOLECULE_INDEX_2', 'DISTANCE']

    similar_pairs = dist_stacked[
        (dist_stacked['DISTANCE'] <= threshold) &
        (dist_stacked['DISTANCE'] > 0) &
        (dist_stacked['MOLECULE_INDEX_1'] < dist_stacked['MOLECULE_INDEX_2']) &
        (dist_stacked['MOLECULE_INDEX_1'].isin(original_indexes)) &
        (dist_stacked['MOLECULE_INDEX_2'].isin(original_indexes))
        ]

    if similar_pairs.empty:
        return data

    labels1 = data.loc[similar_pairs['MOLECULE_INDEX_1'], label_column].values
    labels2 = data.loc[similar_pairs['MOLECULE_INDEX_2'], label_column].values
    agreeing_pairs = similar_pairs[labels1 == labels2]

    # 2. Build a symmetric "neighbor map"
    # For each pair (A, B), we note that B is A's neighbor and A is B's neighbor.
    neighbors_map = defaultdict(list)
    for _, row in agreeing_pairs.iterrows():
        idx1 = row['MOLECULE_INDEX_1']
        idx2 = row['MOLECULE_INDEX_2']
        neighbors_map[idx1].append(idx2)
        neighbors_map[idx2].append(idx1)

    # 3. Iteratively remove neighbors
    # This loop ensures that a molecule is only removed if it's a neighbor of a
    # molecule that is *currently* still in the dataset.
    indexes_to_keep = original_indexes.copy()
    for idx in original_indexes:
        if idx in indexes_to_keep:  # Only process if it hasn't been removed already
            # Remove all neighbors of the current molecule
            neighbors_to_remove = neighbors_map[idx]
            indexes_to_keep = [
                keep_idx for keep_idx in indexes_to_keep
                if keep_idx not in neighbors_to_remove
            ]

    return data.loc[indexes_to_keep]


def _drop_approximate_collisions_test(
        *, data_test: DataFrame, data_train: DataFrame, distances_frame: DataFrame, label_column: str, threshold: float
) -> DataFrame:
    """Removes molecules from the test set that are too similar to molecules in the train set."""
    train_indexes = data_train.index
    test_indexes = data_test.index

    # Prepare stacked distances for efficient filtering
    dist_stacked = distances_frame.stack().reset_index()
    dist_stacked.columns = ['MOLECULE_INDEX_1', 'MOLECULE_INDEX_2', 'DISTANCE']

    # Find pairs of molecules (one from train, one from test) that are too similar
    similar_pairs = dist_stacked[
        (dist_stacked['DISTANCE'] <= threshold) &
        (dist_stacked['DISTANCE'] > 0) &
        (dist_stacked['MOLECULE_INDEX_1'].isin(train_indexes)) &
        (dist_stacked['MOLECULE_INDEX_2'].isin(test_indexes))
        ]

    if not similar_pairs.empty:
        # Add labels to check for agreement
        labels1 = data_train.loc[similar_pairs['MOLECULE_INDEX_1'], label_column].values
        labels2 = data_test.loc[similar_pairs['MOLECULE_INDEX_2'], label_column].values

        # Identify test molecules to remove if they are similar to a train molecule with the same label
        agreeing_pairs = similar_pairs[labels1 == labels2]
        indexes_to_remove = set(agreeing_pairs['MOLECULE_INDEX_2'])

        final_test_indexes = [idx for idx in test_indexes if idx not in indexes_to_remove]
        return data_test.loc[final_test_indexes]

    return data_test


def _stratified_sample(
        *, frame2sample: DataFrame, frame_reference: DataFrame, label_column: str, random_seed: int
) -> DataFrame:
    """Samples rows from a source frame to match the size and class distribution of a reference frame."""
    n_samples_total = frame_reference.shape[0]
    class_freqs = frame_reference[label_column].value_counts(normalize=True)
    sample_sizes = (class_freqs * n_samples_total).round().astype(int)

    # Adjust for rounding errors
    diff = n_samples_total - sample_sizes.sum()
    if diff != 0:
        sample_sizes[sample_sizes.idxmax()] += diff

    sampled_dfs = [
        frame2sample[frame2sample[label_column] == cls].sample(n=n_samples, random_state=random_seed)
        for cls, n_samples in sample_sizes.items()
    ]

    return concat(sampled_dfs).sample(frac=1, random_state=random_seed)


# --- CROSS-VALIDATION CLASSES ---

class Splitter(ABC):
    """Abstract base class for data splitting strategies."""

    def __init__(self, random_seed: int = 8374):
        if not isinstance(random_seed, int):
            raise TypeError("random_seed must be an integer.")
        self._random_seed = random_seed

    @property
    def random_seed(self) -> int:
        return self._random_seed

    @abstractmethod
    def split(self, data_frame: DataFrame) -> Generator:
        """Yields train and evaluation data frames."""
        raise NotImplementedError

    @staticmethod
    def _get_number_data(data_frame: DataFrame) -> int:
        return data_frame.shape[0]


class CrossvalSplitter(Splitter):
    """Implements k-fold cross-validation splitting."""

    def __init__(self, number_folds: int = 4):
        super().__init__()
        if not isinstance(number_folds, int):
            raise TypeError("number_folds must be an integer.")
        if not 2 < number_folds < 11:
            raise ValueError("number_folds should be between 3 and 10.")
        self._number_folds = number_folds

    @property
    def number_folds(self) -> int:
        return self._number_folds

    def split(self, data_frame: DataFrame) -> Generator[Tuple[DataFrame, DataFrame], None, None]:
        """Generates train/validation splits for each fold."""
        data_shuffled = data_frame.sample(frac=1, random_state=self.random_seed)
        fold_indexes = np.array_split(np.arange(data_shuffled.shape[0]), self.number_folds)

        for i in range(self.number_folds):
            val_idx = fold_indexes[i]
            train_idx = np.concatenate([fold_indexes[j] for j in range(self.number_folds) if i != j])

            yield data_shuffled.iloc[train_idx], data_shuffled.iloc[val_idx]


def _split_cross_validation(
        *, data_split: Dict, number_folds: int, feature_identifiers: List[str], label_identifiers: List[str]
) -> Dict:
    """Applies cross-validation splitting to the training sets in the data_split dictionary."""
    for dataset_id in data_split.keys():
        train_complete = data_split[dataset_id][('train', 'complete')]

        splitter = CrossvalSplitter(number_folds=number_folds)
        cv_generator = splitter.split(train_complete)

        cv_splits = {}
        for k, (train_fold_df, val_fold_df) in enumerate(cv_generator):
            cv_splits[(f'kfold_{k}', 'puretrain')] = train_fold_df
            cv_splits[(f'kfold_{k}', 'validation')] = val_fold_df

        data_split[dataset_id][('train', 'cross_validation')] = cv_splits

    return data_split
