"""
DESCRIPTION: Main script for executing an overrepresentation-aware data splitting protocol.
AUTHOR: Pablo Ferri-Borredà
DATE: 23/09/25
"""

# MODULES IMPORT
import argparse
import pickle
from typing import Final

from OverrepresentationAwareDataSplitting.functions_ovrsplit import split_data

# --- CONFIGURATION SETTINGS ---
SHUFFLE_DATA: Final[bool] = True
TEST_RATIO: Final[float] = 0.25
NUMBER_KFOLDS: Final[int] = 4
RANDOM_SEED: Final[int] = 60221023
MOLECULAR_REPRESENTATIONS_PREFIX: Final[str] = 'REPR_'
MOLECULAR_DESCRIPTORS_PREFIX: Final[str] = 'DESC_'
ECFP_COLUMN: Final[str] = 'REPR_EXTENDED_CONNECTIVITY_FINGERPRINTS'
LABEL_COLUMN: Final[str] = 'BBBP'
INCHI_COLUMN: Final[str] = 'ICI'
THRESHOLD_APPROXIMATE_COLLISIONS: Final[float] = 0.062


# MODIFICATION: The main function now accepts filepaths as arguments
def main(data_path: str, distances_path: str) -> dict:
    """
    Main function to load data from specified paths, perform splitting, and return the results.
    """
    print("🚀 Starting the data splitting process...")

    # 1. LOAD DATA
    print(f"Loading prepared dataset from: {data_path}")
    # Load data from the provided path
    # Assuming the file is a pickle containing the DataFrame directly.
    # If the original function returned a dict, you might need to adjust,
    # e.g., data_prepared = Reader.load_pickle(data_path)['ici']
    with open(data_path, 'rb') as handle:
        data_prepared = pickle.load(handle)

    print(f"Loading distances matrix from: {distances_path}")
    # Load distances frame from the provided path
    with open(distances_path, 'rb') as handle:
        distances_frame = pickle.load(handle)
    print("Data loaded successfully.")

    # 2. FORMAT DATA
    # This section remains unchanged
    molecular_representations_columns = (
        'MOLECULAR_ACCESS_SYSTEM_FINGERPRINTS', 'MOLECULAR_ACCESS_SYSTEM_FINGERPRINTS_INDEXES',
        'EXTENDED_CONNECTIVITY_FINGERPRINTS', 'EXTENDED_CONNECTIVITY_FINGERPRINTS_INDEXES',
        'SMILES_TOKENS_ISOMERIC', 'GRAPH'
    )
    rename_dict = {col: f'REPR_{col}' for col in molecular_representations_columns}
    data_prepared.rename(columns=rename_dict, inplace=True)
    print("Column names formatted.")

    # 3. EXECUTE DATA SPLITTING
    # This section remains unchanged
    print("Executing overrepresentation-aware data splitting...")
    data_split = split_data(
        dataset=data_prepared,
        distances_frame=distances_frame,
        shuffle_data=SHUFFLE_DATA,
        test_ratio=TEST_RATIO,
        number_kfolds=NUMBER_KFOLDS,
        molecular_representations_prefix=MOLECULAR_REPRESENTATIONS_PREFIX,
        molecular_descriptors_prefix=MOLECULAR_DESCRIPTORS_PREFIX,
        ecfp_column=ECFP_COLUMN,
        label_column=LABEL_COLUMN,
        inchi_column=INCHI_COLUMN,
        threshold_approximate_collisions=THRESHOLD_APPROXIMATE_COLLISIONS,
        random_seed=RANDOM_SEED
    )
    print("Data splitting complete.")
    print(f"✅ Process finished. Data split into {len(data_split)} different strategies.")
    print("Split details:", data_split.keys())

    return data_split


# MODIFICATION: The main execution block now handles command-line arguments
if __name__ == "__main__":
    # 1. Set up the argument parser
    parser = argparse.ArgumentParser(description="Overrepresentation-aware data splitting script.")

    # 2. Define the command-line arguments
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to the prepared data file (e.g., a pickled DataFrame)."
    )
    parser.add_argument(
        "--distances_path",
        type=str,
        required=True,
        help="Path to the distances matrix file (e.g., a pickled DataFrame)."
    )

    # 3. Parse the arguments provided by the user
    args = parser.parse_args()

    # 4. Call the main function with the user-provided paths
    data_split_results = main(data_path=args.data_path, distances_path=args.distances_path)
