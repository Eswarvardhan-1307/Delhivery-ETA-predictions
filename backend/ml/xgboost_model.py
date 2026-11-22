from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd
from backend.utils.config import settings
from backend.utils.logging_config import logger

class XGBoostModel:
    def __init__(self, reg_path: Optional[Path] = None, clf_path: Optional[Path] = None):
        self.reg_path = reg_path or settings.ARTIFACTS_DIR / "xgboost" / "reg.json"
        self.clf_path = clf_path or settings.ARTIFACTS_DIR / "xgboost" / "clf.json"
        self.bundle_path = settings.OUTPUTS_DIR / "xgboost_model.joblib"
        self.regressor = None
        self.classifier = None
        self.fusion_regressor = None
        self.fusion_classifier = None
        self.load_error: Optional[str] = None
        self.is_loaded = False
        self.fusion_loaded = False
        self._load_models()

    def _load_models(self) -> None:
        try:
            import xgboost as xgb
        except Exception as e:
            logger.warning(f"Could not load XGBoost models: {e}")
            self.load_error = str(e)
            return

        if self.reg_path.is_file() and self.clf_path.is_file():
            try:
                self.regressor = xgb.XGBRegressor()
                self.regressor.load_model(str(self.reg_path))
                logger.info(f"Loaded XGBoost regressor from {self.reg_path}")
                self.classifier = xgb.XGBClassifier()
                self.classifier.load_model(str(self.clf_path))
                logger.info(f"Loaded XGBoost classifier from {self.clf_path}")
            except Exception as e:
                logger.warning(f"Could not load XGBoost models: {e}", exc_info=True)
                self.load_error = str(e)
        elif self.bundle_path.is_file():
            try:
                import joblib

                bundle = joblib.load(self.bundle_path)
                self.regressor = bundle.get("eta_regressor_baseline")
                self.classifier = bundle.get("delay_classifier_baseline")
                self.fusion_regressor = bundle.get("eta_regressor_fusion")
                self.fusion_classifier = bundle.get("delay_classifier_fusion")
                if self.regressor is None or self.classifier is None:
                    raise ValueError(
                        "The XGBoost bundle does not contain baseline regressor and classifier models"
                    )
                self.fusion_loaded = (
                    self.fusion_regressor is not None
                    and self.fusion_classifier is not None
                )
                logger.info(f"Loaded XGBoost models from {self.bundle_path}")
            except Exception as e:
                logger.warning(
                    f"Could not load XGBoost bundle at {self.bundle_path}: {e}",
                    exc_info=True,
                )
                self.load_error = str(e)
        else:
            self.load_error = (
                f"No XGBoost bundle or paired model files found under {settings.OUTPUTS_DIR}"
            )
            logger.warning(self.load_error)
        self.is_loaded = self.regressor is not None and self.classifier is not None

    def predict(self, X: pd.DataFrame) -> Tuple[float, float, bool]:
        """Predict ETA and delay probability using the loaded XGBoost models."""
        if not self.is_loaded or self.regressor is None or self.classifier is None:
            raise RuntimeError("Trained XGBoost regressor and classifier are not available.")

        log_pred = float(self.regressor.predict(X)[0])
        predicted_eta = float(np.expm1(log_pred))
        delay_prob = float(self.classifier.predict_proba(X)[0, 1])
        is_delayed = bool(self.classifier.predict(X)[0])
        if not np.isfinite(predicted_eta) or predicted_eta <= 0:
            raise ValueError(f"XGBoost produced an invalid ETA value: {predicted_eta}")
        if not np.isfinite(delay_prob) or not 0.0 <= delay_prob <= 1.0:
            raise ValueError(f"XGBoost produced an invalid delay probability: {delay_prob}")

        return (
            predicted_eta,
            delay_prob,
            is_delayed,
        )
