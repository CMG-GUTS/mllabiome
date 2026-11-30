from __future__ import annotations

import torch
from lattice import LatticeClassifier, LatticeRegressor


class _CPUPreprocessingMixin:
    def _fit_lattice_ensemble(self, X, y, classification):
        device = self.device_
        if device.type != "mps":
            return super()._fit_lattice_ensemble(X, y, classification)
        self.device_ = torch.device("cpu")
        try:
            return super()._fit_lattice_ensemble(X, y, classification)
        finally:
            self.device_ = device

    def _ensemble_data(self, X=None, mode="both", feature_mask=None):
        if (
            self.device_.type != "mps"
            or getattr(self, "preprocessing_", "legacy") != "lattice"
        ):
            return super()._ensemble_data(X, mode, feature_mask)
        generator = self.ensemble_generator_
        generator.to(torch.device("cpu"))
        if hasattr(generator, "iter_transform"):
            return generator.iter_transform(X, mode, feature_mask)
        return generator.transform(X, mode=mode, feature_mask=feature_mask).items()


class MPSLatticeClassifier(_CPUPreprocessingMixin, LatticeClassifier):
    pass


class MPSLatticeRegressor(_CPUPreprocessingMixin, LatticeRegressor):
    pass
