from __future__ import annotations
import importlib
from typing import Any
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_is_fitted
from .causilo import CausiloDependencyError


class _CausiloV15Base(BaseEstimator):
    _backend_name = ""

    def __init__(
        self,
        *,
        n_estimators: int | None = None,
        device: str | list[str] | tuple[str, ...] = "auto",
        use_kv_cache: bool = False,
        retain_preprocessing: bool = True,
        random_state: int | None = 42,
        mode: str | None = None,
        max_context: int | None = None,
        device_memory_budget_bytes: dict[str, int] | None = None,
        checkpoint_path: str | None = None,
        model_version: str = "1.5",
    ) -> None:
        self.n_estimators = n_estimators
        self.device = device
        self.use_kv_cache = use_kv_cache
        self.retain_preprocessing = retain_preprocessing
        self.random_state = random_state
        self.mode = mode
        self.max_context = max_context
        self.device_memory_budget_bytes = device_memory_budget_bytes
        self.checkpoint_path = checkpoint_path
        self.model_version = model_version

    @classmethod
    def _backend_class(cls):
        message = (
            f"{cls._backend_name} requires the causilo==1.5.1. "
            "Install it with `pip install causilo==1.5.1`."
        )
        try:
            module = importlib.import_module("causilo")
        except ImportError as exc:
            raise CausiloDependencyError(message) from exc
        if getattr(module, "__version__", None) != "1.5.1":
            raise CausiloDependencyError(message)
        backend = getattr(module, cls._backend_name, None)
        if backend is None:
            raise CausiloDependencyError(message)
        return backend

    def _load_backend(self):
        for name in ("n_estimators", "max_context"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer or None.")
        if self.mode not in (None, "default", "light"):
            raise ValueError("mode must be 'default', 'light', or None.")
        if self.mode is not None and self.n_estimators is not None:
            raise ValueError("Specify either mode or n_estimators, not both.")
        if self.random_state is not None and (
            isinstance(self.random_state, (bool, np.bool_))
            or not isinstance(self.random_state, (int, np.integer))
            or self.random_state < 0
        ):
            raise ValueError("random_state must be a nonnegative integer or None.")
        if self.model_version != "1.5":
            raise ValueError("This Causilo integration requires model_version='1.5'.")
        return self._backend_class()(
            n_estimators=None if self.n_estimators is None else int(self.n_estimators),
            device=self.device,
            use_kv_cache=self.use_kv_cache,
            retain_preprocessing=self.retain_preprocessing,
            random_state=None if self.random_state is None else int(self.random_state),
            mode=self.mode,
            max_context=None if self.max_context is None else int(self.max_context),
            device_memory_budget_bytes=self.device_memory_budget_bytes,
            checkpoint_path=self.checkpoint_path,
            model_version=self.model_version,
        )

    @staticmethod
    def _prepare_X(X: Any):
        if sparse.issparse(X):
            required_bytes = X.shape[0] * X.shape[1] * np.dtype(np.float32).itemsize
            if required_bytes > 2 * 1024**3:
                raise MemoryError("Densifying the Causilo matrix would exceed 2 GiB.")
            X = X.astype(np.float32).toarray()
        if not hasattr(X, "shape"):
            X = np.asarray(X)
        if len(X.shape) != 2 or min(X.shape) < 1:
            raise ValueError("X must be a nonempty two-dimensional feature matrix.")
        if isinstance(X, pd.DataFrame):
            if not X.columns.is_unique:
                raise ValueError("Causilo feature names must be unique.")
            numeric = X.select_dtypes(include=[np.number])
            if numeric.size and any(
                np.isinf(column.to_numpy(dtype=np.complex128, na_value=np.nan)).any()
                for _, column in numeric.items()
            ):
                raise ValueError("X contains infinite feature values.")
        elif isinstance(X, np.ndarray) and X.dtype.kind in "iufc":
            if np.isinf(X).any():
                raise ValueError("X contains infinite feature values.")
        return X

    def _clear_fit(self):
        for name in ("model_", "classes_", "n_features_in_", "feature_names_in_"):
            self.__dict__.pop(name, None)

    @staticmethod
    def _check_target(X, y, groups):
        if y.ndim != 1 or X.shape[0] != y.shape[0]:
            raise ValueError("y must contain one target per training sample.")
        if X.shape[0] < 2:
            raise ValueError("Causilo requires at least two training samples.")
        if groups is not None and np.asarray(groups).shape != (y.shape[0],):
            raise ValueError("groups must contain one value per training sample.")

    def _store_fit(self, model, X):
        self.model_ = model
        self.n_features_in_ = X.shape[1]
        if hasattr(X, "columns") and all(isinstance(name, str) for name in X.columns):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)

    def _validate_predict_X(self, X: Any):
        check_is_fitted(self, ("model_", "n_features_in_"))
        X = self._prepare_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {X.shape[1]}."
            )
        if hasattr(self, "feature_names_in_") and hasattr(X, "columns"):
            if set(X.columns) != set(self.feature_names_in_):
                raise ValueError(
                    "Prediction feature names must match training features."
                )
            X = X.loc[:, self.feature_names_in_]
        return X


class CausiloV15Classifier(ClassifierMixin, _CausiloV15Base):
    _backend_name = "CausiloClassifier"

    def fit(self, X: Any, y: Any, groups: Any = None):
        self._clear_fit()
        X = self._prepare_X(X)
        y = np.asarray(y)
        self._check_target(X, y, groups)
        if pd.isna(y).any():
            raise ValueError("Classification targets must not contain missing values.")
        encoder = LabelEncoder().fit(y)
        if len(encoder.classes_) < 2:
            raise ValueError("CausiloClassifier requires at least two classes.")
        model = self._load_backend()
        model.fit(X, encoder.transform(y))
        self._store_fit(model, X)
        self.classes_ = encoder.classes_
        return self

    def _class_output(self, X, method):
        X = self._validate_predict_X(X)
        check_is_fitted(self, "classes_")
        values = np.asarray(getattr(self.model_, method)(X), dtype=np.float64)
        expected_shape = (X.shape[0], len(self.classes_))
        if values.shape != expected_shape or not np.isfinite(values).all():
            raise ValueError(f"Causilo returned invalid {method} output.")
        backend_classes = np.asarray(self.model_.classes_)
        if backend_classes.shape != self.classes_.shape or not np.array_equal(
            np.sort(backend_classes), np.arange(len(self.classes_))
        ):
            raise ValueError("Causilo returned an unexpected class ordering.")
        return values[:, np.argsort(backend_classes)]

    def predict_proba(self, X: Any) -> np.ndarray:
        probabilities = self._class_output(X, "predict_proba")
        if np.any(probabilities < 0) or not np.allclose(
            probabilities.sum(axis=1), 1.0, atol=1e-5
        ):
            raise ValueError("Causilo produced invalid class probabilities.")
        return probabilities

    def predict_logits(self, X: Any) -> np.ndarray:
        return self._class_output(X, "predict_logits")

    def predict(self, X: Any) -> np.ndarray:
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]


class CausiloV15Regressor(RegressorMixin, _CausiloV15Base):
    _backend_name = "CausiloRegressor"

    def fit(self, X: Any, y: Any, groups: Any = None):
        self._clear_fit()
        X = self._prepare_X(X)
        y = np.asarray(y, dtype=np.float64)
        self._check_target(X, y, groups)
        if not np.isfinite(y).all():
            raise ValueError("Regression targets must be finite.")
        model = self._load_backend()
        model.fit(X, y)
        self._store_fit(model, X)
        return self

    def predict(
        self, X: Any, *, output_type: str = "mean", quantiles: Any = None
    ) -> np.ndarray:
        X = self._validate_predict_X(X)
        if output_type not in {"mean", "median", "quantiles", "raw"}:
            raise ValueError(
                "output_type must be 'mean', 'median', 'quantiles', or 'raw'."
            )
        if output_type == "quantiles":
            quantiles = np.asarray(quantiles, dtype=np.float64)
            if (
                quantiles.ndim != 1
                or not quantiles.size
                or not np.isfinite(quantiles).all()
                or np.any((quantiles <= 0) | (quantiles >= 1))
            ):
                raise ValueError(
                    "quantiles must contain probabilities strictly between zero and one."
                )
            expected_shape = (X.shape[0], len(quantiles))
        else:
            if quantiles is not None:
                raise ValueError("quantiles requires output_type='quantiles'.")
            expected_shape = (
                (X.shape[0], 999) if output_type == "raw" else (X.shape[0],)
            )
        kwargs = {"output_type": output_type}
        if quantiles is not None:
            kwargs["quantiles"] = quantiles.tolist()
        values = np.asarray(self.model_.predict(X, **kwargs), dtype=np.float64)
        if values.shape != expected_shape or not np.isfinite(values).all():
            raise ValueError("Causilo returned invalid regression predictions.")
        return values

    def predict_quantiles(self, X: Any, quantiles: Any = None) -> np.ndarray:
        if quantiles is None:
            return self.predict(X, output_type="raw")
        return self.predict(X, output_type="quantiles", quantiles=quantiles)
