from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from collections.abc import Mapping

import numpy as np
from sklearn.preprocessing import StandardScaler

from .multimodal_fusion import _standardized_blocks


class BackendFusion:
    def __init__(self, spec, random_state=42):
        self.spec = spec
        self.random_state = int(random_state)

    def _fit_blocks(self, blocks):
        matrices = _standardized_blocks(blocks)
        self.modalities_ = tuple(matrices)
        if len(matrices) < 2:
            raise ValueError('This fusion requires at least two modalities.')
        n = len(next(iter(matrices.values())))
        if n < 3 or any(len(X) != n or X.shape[1] == 0 for X in matrices.values()):
            raise ValueError('Fusion requires aligned nonempty training blocks.')
        self.scalers_ = {}
        self.masks_ = {}
        self.widths_ = {}
        for name, X in matrices.items():
            self.widths_[name] = X.shape[1]
            mask = X.std(axis=0) > 1e-12
            if not mask.any():
                raise ValueError(f'Modality {name!r} has no varying training features.')
            self.masks_[name] = mask
            self.scalers_[name] = StandardScaler().fit(X[:, mask])
        return self._blocks(matrices)

    def _blocks(self, blocks):
        matrices = _standardized_blocks(blocks)
        if set(matrices) != set(self.modalities_):
            raise ValueError('Fusion modalities must match the fitted modalities.')
        n = len(next(iter(matrices.values())))
        result = []
        for name in self.modalities_:
            X = matrices[name]
            if X.shape != (n, self.widths_[name]):
                raise ValueError(f'Unexpected shape for modality {name!r}.')
            result.append(self.scalers_[name].transform(X[:, self.masks_[name]]))
        return result

    def _count(self, arrays, reserve=0):
        requested = self.spec.component_values()[0]
        limit = min(min(X.shape[1], X.shape[0] - 1) for X in arrays) - reserve
        if limit < 1:
            raise ValueError('Insufficient training rank for the requested fusion.')
        return min(limit, 8 if requested is None else int(requested))

    def _linear_coordinates(self, weights):
        self.coordinate_blocks_ = []
        for name, W in zip(self.modalities_, weights):
            W = np.asarray(W, dtype=float)
            if W.ndim != 2 or W.shape[0] != self.masks_[name].sum():
                raise ValueError('Backend projection does not match input features.')
            full = np.zeros((self.widths_[name], W.shape[1]))
            full[self.masks_[name]] = W / self.scalers_[name].scale_[:, None]
            self.coordinate_blocks_.append((name, full))


class CCAZooFusion(BackendFusion):
    def fit(self, blocks):
        arrays = self._fit_blocks(blocks)
        try:
            from cca_zoo import linear
        except ImportError as exc:
            raise ImportError('Install mllabiome[cca] (CCA-Zoo 4.x).') from exc
        k = self._count(arrays)
        key = self.spec.key
        if key == 'intermediate_rcca':
            if len(arrays) != 2:
                raise ValueError('Ridge CCA requires two modalities; use GCCA for more.')
            self.model_ = linear.RidgeCCA(n_components=k, shrinkage=self.spec.regularization)
        elif key == 'intermediate_gcca':
            self.model_ = linear.GCCA(n_components=k, shrinkage=self.spec.regularization)
        elif key == 'intermediate_mcca':
            self.model_ = linear.MCCA(n_components=k, shrinkage=self.spec.regularization)
        elif key == 'intermediate_sparse_cca':
            from cca_zoo.sparse import PMDCCA
            self.model_ = PMDCCA(n_components=k, l1_bound=self.spec.cca_l1_bound, random_state=self.random_state)
        elif key == 'intermediate_kernel_cca':
            from cca_zoo.nonparametric import KCCA
            self.model_ = KCCA(n_components=k, shrinkage=self.spec.regularization, kernel='rbf')
        else:
            raise ValueError(f'Unknown CCA integration {key!r}.')
        self.model_.fit(arrays)
        weights = getattr(self.model_, 'weights_', None)
        if weights is not None and key != "intermediate_kernel_cca":
            self._linear_coordinates(weights)
        return self

    def transform(self, blocks):
        scores = self.model_.transform(self._blocks(blocks))
        return np.concatenate([np.asarray(Z, dtype=float) for Z in scores], axis=1)


class MFAFusion(BackendFusion):
    def fit(self, blocks):
        from sklearn.decomposition import PCA

        arrays = self._fit_blocks(blocks)
        self.block_scales_ = [float(np.linalg.svd(X, compute_uv=False)[0]) for X in arrays]
        X = np.concatenate([A / s for A, s in zip(arrays, self.block_scales_)], axis=1)
        requested = self.spec.component_values()[0]
        k = min(X.shape[0] - 1, X.shape[1], 8 if requested is None else int(requested))
        self.model_ = PCA(n_components=k, svd_solver='full').fit(X)
        coefficients = []
        start = 0
        for name, A, scale in zip(self.modalities_, arrays, self.block_scales_):
            stop = start + A.shape[1]
            full = np.zeros((self.widths_[name], k))
            full[self.masks_[name]] = self.model_.components_[:, start:stop].T / scale / self.scalers_[name].scale_[:, None]
            coefficients.append(full)
            start = stop
        self.coordinate_blocks_ = [(None, np.concatenate(coefficients, axis=0))]
        return self

    def transform(self, blocks):
        arrays = self._blocks(blocks)
        return self.model_.transform(np.concatenate([X / s for X, s in zip(arrays, self.block_scales_)], axis=1))


class RLinearFusion(BackendFusion):
    def fit(self, blocks, y=None, task=None):
        arrays = self._fit_blocks(blocks)
        method = self.spec.key.removeprefix('intermediate_')
        if method == 'diablo' and task != 'classification':
            raise ValueError('DIABLO requires classification outcomes.')
        if method == 'o2pls' and len(arrays) != 2:
            raise ValueError('O2PLS requires exactly two modalities.')
        orth = int(self.spec.orthogonal_components) if method == 'o2pls' else 0
        k = self._count(arrays, reserve=orth)
        rscript = os.environ.get('MLLABIOME_RSCRIPT') or shutil.which('Rscript')
        if not rscript:
            raise ImportError('Rscript is required. Install R and mixOmics or OmicsPLS; set MLLABIOME_RSCRIPT if needed.')
        if method == 'diablo':
            target = np.asarray(y)
            if target.ndim != 1 or len(target) != len(arrays[0]) or len(np.unique(target)) < 2:
                raise ValueError('DIABLO requires aligned outcomes with at least two classes.')
            _, target = np.unique(target, return_inverse=True)
        keep = self.spec.keep_features
        if isinstance(keep, Mapping) and set(keep) - set(self.modalities_):
            raise ValueError('keep_features references an unknown modality.')
        keeps = [min(X.shape[1], int(keep.get(name, 10) if isinstance(keep, Mapping) else keep)) for name, X in zip(self.modalities_, arrays)]
        if min(keeps) < 1:
            raise ValueError('keep_features must be positive.')
        with tempfile.TemporaryDirectory(prefix='mllabiome-fusion-') as tmp:
            root = Path(tmp)
            for i, X in enumerate(arrays, 1):
                np.savetxt(root / f'block{i}.tsv', X, delimiter='\t')
            if method == 'diablo':
                np.savetxt(root / 'target.tsv', target, fmt='%d')
            args = [str(rscript), '--vanilla', str(Path(__file__).parent / '_r' / 'fusion_backends.R'), str(root), method, str(len(arrays)), str(k), str(self.spec.design_strength), str(orth), ','.join(map(str, keeps)), str(self.spec.component_scope), str(self.random_state % 2147483647)]
            completed = subprocess.run(args, capture_output=True, text=True, timeout=600)
            if completed.returncode:
                raise RuntimeError(f'{method} backend failed: {completed.stderr.strip() or completed.stdout.strip()}')
            self.projections_ = [np.loadtxt(root / f'projection{i}.tsv', delimiter='\t', ndmin=2) for i in range(1, len(arrays) + 1)]
            self.offsets_ = [np.loadtxt(root / f'offset{i}.tsv', delimiter='\t', ndmin=1).reshape(1, -1) for i in range(1, len(arrays) + 1)]
        if any(not np.isfinite(W).all() for W in self.projections_ + self.offsets_):
            raise ValueError('R fusion produced nonfinite projections.')
        self._linear_coordinates(self.projections_)
        return self

    def transform(self, blocks):
        arrays = self._blocks(blocks)
        return np.concatenate([X @ W + b for X, W, b in zip(arrays, self.projections_, self.offsets_)], axis=1)
