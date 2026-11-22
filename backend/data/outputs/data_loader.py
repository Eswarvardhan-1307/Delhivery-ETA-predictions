import os
from pathlib import Path
from typing import Optional
import pandas as pd
from backend.utils.config import settings
from backend.utils.logging_config import logger


def load_raw_dataset(path: Optional[Path] = None) -> pd.DataFrame:
    """Load the raw Delhivery delivery dataset."""
    target_path = path or settings.DATA_PATH
    if not os.path.exists(target_path):
        logger.warning(f"Dataset not found at {target_path}")
        return pd.DataFrame()

    logger.info(f"Loading raw dataset from {target_path}")
    df = pd.read_csv(target_path)
    logger.info(f"Loaded {len(df):,} rows with {df.shape[1]} columns")
    return df


# Compatibility alias
load_raw_data = load_raw_dataset
