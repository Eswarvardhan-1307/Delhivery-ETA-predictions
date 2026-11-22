import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Tuple

import pandas as pd

from backend.utils.config import settings


def _output_path(filename: str) -> Path:
    path = settings.OUTPUTS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Required output artifact not found: {path}")
    return path


@lru_cache(maxsize=16)
def _read_json(path: str) -> Any:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def load_json_output(filename: str) -> Any:
    return _read_json(str(_output_path(filename)))


@lru_cache(maxsize=16)
def _read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def load_csv_output(filename: str) -> pd.DataFrame:
    return _read_csv(str(_output_path(filename))).copy()


@lru_cache(maxsize=16)
def _read_parquet(path: str, columns: Optional[Tuple[str, ...]]) -> pd.DataFrame:
    selected_columns = list(columns) if columns is not None else None
    return pd.read_parquet(path, columns=selected_columns)


def load_parquet_output(
    filename: str, columns: Optional[Tuple[str, ...]] = None
) -> pd.DataFrame:
    return _read_parquet(str(_output_path(filename)), columns).copy()


@lru_cache(maxsize=8)
def _read_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def load_text_output(filename: str) -> str:
    return _read_text(str(_output_path(filename)))
