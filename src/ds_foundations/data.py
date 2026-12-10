from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path.cwd().parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

def load_health_data():
    columns = [
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
    ]

    df = pd.read_csv(
        RAW_DATA_DIR / "heart_disease" / "processed.cleveland.data",
        header=None,
        names=columns,
        na_values="?",
    )

    return df