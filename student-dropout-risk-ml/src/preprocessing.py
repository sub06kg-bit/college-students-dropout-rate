import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess_data(df):
    """
    Robust preprocessing for Kaggle Student Dropout Dataset
    Supports both numeric and string target encodings.
    """

    # --------------------------------------------------
    # STEP 1: Clean column names
    # --------------------------------------------------
    df.columns = (
        df.columns
        .str.strip()
        .str.replace("\u00a0", " ", regex=True)
        .str.replace(" +", " ", regex=True)
    )

    # --------------------------------------------------
    # STEP 2: Detect target column
    # --------------------------------------------------
    target_candidates = [c for c in df.columns if c.lower() == "target"]

    if not target_candidates:
        raise ValueError(
            f"Target column not found.\nColumns detected:\n{df.columns.tolist()}"
        )

    original_target = target_candidates[0]

    # --------------------------------------------------
    # STEP 3: Normalize target values
    # --------------------------------------------------
    df[original_target] = df[original_target].astype(str).str.strip().str.lower()

    # Supported encodings
    target_mapping = {
        "graduate": 0,   # Low Risk
        "enrolled": 1,   # Medium Risk
        "dropout": 2,    # High Risk
        "2": 0,
        "1": 1,
        "0": 2
    }

    df["Dropout_Risk"] = df[original_target].map(target_mapping)

    if df["Dropout_Risk"].isna().any():
        raise ValueError(
            f"Dropout_Risk mapping failed.\n"
            f"Unique target values found:\n{df[original_target].unique()}"
        )

    # --------------------------------------------------
    # STEP 4: Drop original target
    # --------------------------------------------------
    df = df.drop(columns=[original_target])

    # --------------------------------------------------
    # STEP 5: Split features and labels
    # --------------------------------------------------
    X = df.drop(columns=["Dropout_Risk"])
    y = df["Dropout_Risk"]

    # --------------------------------------------------
    # STEP 6: Encode categorical variables
    # --------------------------------------------------
    X = pd.get_dummies(X, drop_first=True)

    # --------------------------------------------------
    # STEP 7: Feature scaling
    # --------------------------------------------------
    scaler = StandardScaler()
    X[X.columns] = scaler.fit_transform(X[X.columns])

    return X, y, X.columns.tolist()
