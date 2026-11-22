import os
from pathlib import Path
from typing import ClassVar
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    BASE_DIR: ClassVar[Path] = Path(__file__).resolve().parent.parent.parent
    DATA_PATH: ClassVar[Path] = BASE_DIR / "data" / "delivery_data.csv"
    OUTPUTS_DIR: ClassVar[Path] = BASE_DIR / "backend" / "data" / "outputs"
    STORAGE_DIR: ClassVar[Path] = OUTPUTS_DIR
    PROCESSED_DIR: ClassVar[Path] = OUTPUTS_DIR
    ARTIFACTS_DIR: ClassVar[Path] = OUTPUTS_DIR
    REPORTS_DIR: ClassVar[Path] = OUTPUTS_DIR
    RESULTS_DIR: ClassVar[Path] = OUTPUTS_DIR

    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = True
    LOG_LEVEL: str = "INFO"

settings = Settings()
