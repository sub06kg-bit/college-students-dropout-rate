# src/data_loader.py

import pandas as pd
from .config import DATASETS

def load_primary_dataset():
    """
    Loads Kaggle Student Dropout dataset
    """
    df = pd.read_csv(DATASETS["kaggle"])
    return df
