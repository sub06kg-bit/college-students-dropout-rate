# src/config.py

import os

# Random seed and test split
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")

# Dataset filenames
PRIMARY_DATASET = os.path.join(DATA_DIR, "student_dropout_dataset.csv")
UCI_DATASET = os.path.join(DATA_DIR, "student-mat.csv")

# Misc
TARGET_COLUMN = "Dropout_Risk"  # Updated target column for preprocessing
