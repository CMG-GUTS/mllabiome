from __future__ import annotations
import copy
import importlib
from typing import Any
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted


class LatticeDependencyError(ImportError):
    pass


class _LatticeBase(BaseEstimator):
    def _backend_class(self):
        try:
            module = importlib.import_module("lattice")
            backend = getattr(module, type(self)._backend_name)
        except (ImportError, AttributeError) as exc:
            raise LatticeDependencyError(
                "Lattice requires the official hachure-ai/Lattice package. Run `uv sync --inexact --extra lattice`."
            ) from exc
        return backend

    def _backend_params(self):
        params = copy.deepcopy(self.get_params(deep=False))
        if params["model_path"] == "auto":
            params["model_path"] = None
        if params["outlier_threshold"] is None:
            params.pop("outlier_threshold")
        import torch

        device = params["device"]
        if device == "auto" or device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        device = torch.device(device)
        if device.type != "cuda":
            if params["use_amp"] == "auto":
                params["use_amp"] = False
            if params["use_fa3"] == "auto":
                params["use_fa3"] = False
        params["device"] = str(device)
        return params

    @staticmethod
    def _prepare_X(X):
        if sparse.issparse(X):
            if X.shape[0] * X.shape[1] * np.dtype(np.float32).itemsize > 2 * 1024**3:
                raise MemoryError("Densifying the Lattice input would exceed 2 GiB.")
            X = X.astype(np.float32).toarray()
        if not hasattr(X, "shape"):
            X = np.asarray(X)
        if len(X.shape) != 2 or min(X.shape) == 0:
            raise ValueError("X must be a nonempty two-dimensional feature matrix.")
        return X

    def _fit_model(self, X, y, groups):
        X = self._prepare_X(X)
        y = np.asarray(y)
        if y.ndim != 1 or y.shape[0] != X.shape[0]:
            raise ValueError("y must contain one target per training row.")
        if groups is not None and np.asarray(groups).shape != (X.shape[0],):
            raise ValueError("groups must contain one value per training row.")
        if self._backend_name == "LatticeClassifier":
            check_classification_targets(y)
            if np.unique(y).size < 2:
                raise ValueError("LatticeClassifier requires at least two classes.")
        else:
            y = np.asarray(y, dtype=np.float64)
            if not np.isfinite(y).all():
                raise ValueError("Regression targets must be finite.")
        backend = self._backend_class()
        params = self._backend_params()
        if params["device"].split(":", 1)[0] == "mps":
            adapter = importlib.import_module("._lattice_mps", __package__)
            backend = getattr(adapter, "MPS" + self._backend_name)
        model = backend(**params)
        model.fit(X, y)
        self.model_ = model
        self.n_features_in_ = int(X.shape[1])
        self.n_samples_in_ = int(X.shape[0])
        if hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        if hasattr(X, "columns") and all(isinstance(c, str) for c in X.columns):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def _prediction_X(self, X):
        check_is_fitted(self, ("model_", "n_features_in_"))
        X = self._prepare_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {X.shape[1]}."
            )
        if hasattr(self, "feature_names_in_") and hasattr(X, "columns"):
            if not np.array_equal(np.asarray(X.columns), self.feature_names_in_):
                raise ValueError(
                    "Prediction feature names must match training feature names."
                )
        return X


class LatticeClassifier(ClassifierMixin, _LatticeBase):
    _backend_name = "LatticeClassifier"

    def __init__(
        self,
        *,
        n_estimators=8,
        norm_methods=None,
        feat_shuffle_method="latin",
        outlier_threshold=None,
        batch_size=8,
        kv_cache=False,
        model_path="auto",
        model_size="default",
        device="auto",
        use_amp="auto",
        use_fa3="auto",
        offload_mode="auto",
        disk_offload_dir=None,
        random_state=42,
        n_jobs=None,
        verbose=False,
        inference_config=None,
        ensemble_mode="global",
        categorical_indices=None,
        preprocessing="auto",
        kv_cache_device="auto",
        class_shuffle_method="shift",
        softmax_temperature=None,
        average_logits=True,
        support_many_classes=True,
    ):
        self.n_estimators = n_estimators
        self.norm_methods = norm_methods
        self.feat_shuffle_method = feat_shuffle_method
        self.outlier_threshold = outlier_threshold
        self.batch_size = batch_size
        self.kv_cache = kv_cache
        self.model_path = model_path
        self.model_size = model_size
        self.device = device
        self.use_amp = use_amp
        self.use_fa3 = use_fa3
        self.offload_mode = offload_mode
        self.disk_offload_dir = disk_offload_dir
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.inference_config = inference_config
        self.ensemble_mode = ensemble_mode
        self.categorical_indices = categorical_indices
        self.preprocessing = preprocessing
        self.kv_cache_device = kv_cache_device
        self.class_shuffle_method = class_shuffle_method
        self.softmax_temperature = softmax_temperature
        self.average_logits = average_logits
        self.support_many_classes = support_many_classes

    def fit(self, X: Any, y: Any, groups: Any = None):
        self._fit_model(X, y, groups)
        self.classes_ = np.asarray(self.model_.classes_).copy()
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        X = self._prediction_X(X)
        proba = np.asarray(self.model_.predict_proba(X), dtype=np.float64)
        if (
            proba.shape != (X.shape[0], len(self.classes_))
            or not np.isfinite(proba).all()
            or (proba < 0).any()
        ):
            raise ValueError("Lattice returned invalid class probabilities.")
        if not np.allclose(proba.sum(axis=1), 1.0, atol=1e-5):
            raise ValueError("Lattice class probabilities do not sum to one.")
        return proba

    def predict(self, X: Any) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def decision_function(self, X: Any) -> np.ndarray:
        X = self._prediction_X(X)
        return np.asarray(self.model_.decision_function(X))


class LatticeRegressor(RegressorMixin, _LatticeBase):
    _backend_name = "LatticeRegressor"

    def __init__(
        self,
        *,
        n_estimators=8,
        norm_methods=None,
        feat_shuffle_method="latin",
        outlier_threshold=None,
        batch_size=8,
        kv_cache=False,
        model_path="auto",
        model_size="default",
        device="auto",
        use_amp="auto",
        use_fa3="auto",
        offload_mode="auto",
        disk_offload_dir=None,
        random_state=42,
        n_jobs=None,
        verbose=False,
        inference_config=None,
        ensemble_mode="global",
        categorical_indices=None,
        preprocessing="auto",
        kv_cache_device="auto",
    ):
        self.n_estimators = n_estimators
        self.norm_methods = norm_methods
        self.feat_shuffle_method = feat_shuffle_method
        self.outlier_threshold = outlier_threshold
        self.batch_size = batch_size
        self.kv_cache = kv_cache
        self.model_path = model_path
        self.model_size = model_size
        self.device = device
        self.use_amp = use_amp
        self.use_fa3 = use_fa3
        self.offload_mode = offload_mode
        self.disk_offload_dir = disk_offload_dir
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.inference_config = inference_config
        self.ensemble_mode = ensemble_mode
        self.categorical_indices = categorical_indices
        self.preprocessing = preprocessing
        self.kv_cache_device = kv_cache_device

    def fit(self, X: Any, y: Any, groups: Any = None):
        return self._fit_model(X, y, groups)

    def predict(self, X: Any) -> np.ndarray:
        X = self._prediction_X(X)
        result = np.asarray(self.model_.predict(X), dtype=np.float64)
        if result.shape != (X.shape[0],) or not np.isfinite(result).all():
            raise ValueError("Lattice returned invalid regression predictions.")
        return result
