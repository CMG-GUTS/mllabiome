from __future__ import annotations
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from .brain.explanation import BrainTraceabilityConfig
    from .brain.representations import Brain
from .advanced_ensemble import ADVANCED_AGGREGATIONS
from ._evaluation_protocols import (
    SUPPORTED_EVALUATION_PROTOCOLS,
    is_lodo_protocol,
    normalize_evaluation_protocol,
)
from .data import Data
from .federated.config import Federated
from .ensemble_aggregation import (
    PROBABILITY_PRESERVING_AGGREGATIONS,
    SUPPORTED_AGGREGATIONS,
)
from .explainability_methods import (
    ALE,
    AnatomicalTraceability,
    SHAP,
    Permutation,
    apply_profile,
    method_has_local,
    normalise_profile,
)
from .integrations import Integration
from .learners import validate_model_specs
from .selection_policy import validate_auroc_tolerance
from .metrics import (
    canonical_metric_name,
    metric_passes_threshold,
    metric_requires_probability_semantics,
)
from .modalities import Modality, Samples
from .utils import (
    CLASSIFICATION_METRIC_COLUMNS,
    REGRESSION_METRIC_COLUMNS,
    TAXONOMIC_LEVELS,
)


class SweepTask(str, Enum):
    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    MULTILABEL = "multilabel"
    MULTIOUTPUT = "multioutput"

    @classmethod
    def parse(cls, value: Any) -> SweepTask:
        token = str(value).strip().casefold().replace("-", "_")
        aliases = {
            "binary": cls.CLASSIFICATION.value,
            "multiclass": cls.CLASSIFICATION.value,
            "continuous": cls.REGRESSION.value,
            "multi_output": cls.MULTIOUTPUT.value,
        }
        try:
            return cls(aliases.get(token, token))
        except ValueError as exc:
            raise ValueError(f"Unsupported task {value!r}.") from exc


class LocalExplanationMode(str, Enum):
    AUTO = "auto"
    NONE = "none"
    REPRESENTATIVE = "representative"
    REQUESTED = "requested"
    REPRESENTATIVE_AND_REQUESTED = "representative_and_requested"

    @classmethod
    def parse(cls, value: Any) -> LocalExplanationMode:
        token = str(value).strip().casefold().replace("-", "_")
        aliases = {
            "": cls.AUTO.value,
            "off": cls.NONE.value,
            "false": cls.NONE.value,
            "representatives": cls.REPRESENTATIVE.value,
            "samples": cls.REQUESTED.value,
            "both": cls.REPRESENTATIVE_AND_REQUESTED.value,
            "representative_requested": cls.REPRESENTATIVE_AND_REQUESTED.value,
        }
        try:
            return cls(aliases.get(token, token))
        except ValueError as exc:
            allowed = ", ".join(repr(mode.value) for mode in cls)
            raise ValueError(
                f"Explainability.local_explanations must be one of {allowed}."
            ) from exc


def _default_transformations():
    from .transformations import Transformation

    return (Transformation("arcsine_sqrt"),)


@dataclass(frozen=True)
class MPDR:
    resolution: str
    levels: tuple[str, ...]
    count_transformation: str


@dataclass(frozen=True)
class MPMA:
    config_id: str
    mpdr: MPDR
    learner: str


@dataclass
class BaseSelection:
    metrics: Mapping[str, float] = field(
        default_factory=lambda: {"AUROC": 0.5, "MCC": 0.5}
    )
    normalization: str = "chance_adjusted"
    include_inactive: bool = True
    include_configurations: tuple[tuple[str, str, str], ...] = ()
    auroc_tolerance: float | None = None
    strategy: str = "weighted_inner_metrics"
    pareto_compare_metric: str = "log_loss"

    def __post_init__(self) -> None:
        if not isinstance(self.metrics, Mapping) or not self.metrics:
            raise ValueError("BaseSelection.metrics must be a nonempty mapping.")
        weights: dict[str, float] = {}
        for name, weight in self.metrics.items():
            metric = canonical_metric_name(str(name))
            value = float(weight)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(
                    "BaseSelection metric weights must be nonnegative and finite."
                )
            weights[metric] = weights.get(metric, 0.0) + value
        total = sum(weights.values())
        if total <= 0.0:
            raise ValueError(
                "BaseSelection metric weights must contain a positive value."
            )
        self.metrics = {
            name: value / total for name, value in weights.items() if value > 0.0
        }
        self.normalization = str(self.normalization).strip().casefold()
        if self.normalization not in {"chance_adjusted", "none"}:
            raise ValueError(
                "BaseSelection.normalization must be 'chance_adjusted' or 'none'."
            )
        if self.normalization == "chance_adjusted" and not set(self.metrics).issubset(
            {"AUROC", "MCC"}
        ):
            raise ValueError("Chance-adjusted selection supports AUROC and MCC only.")
        self.strategy = str(self.strategy).strip().casefold()
        pareto_strategies = {
            "pareto_auroc_logloss_ideal",
            "pareto_auroc_mcc_ideal",
            "pareto_best_inner_ideal",
        }
        if self.strategy not in {"weighted_inner_metrics", *pareto_strategies}:
            raise ValueError("Unsupported BaseSelection.strategy")
        if self.strategy in pareto_strategies:
            if self.metrics != {"AUROC": 1.0} or self.normalization != "none":
                raise ValueError(
                    "Pareto base selection requires metrics={'AUROC': 1.0} and normalization='none'."
                )
            if self.auroc_tolerance is not None:
                raise ValueError(
                    "Pareto base selection does not use an AUROC tolerance."
                )
        self.pareto_compare_metric = canonical_metric_name(self.pareto_compare_metric)
        if (
            self.strategy == "pareto_best_inner_ideal"
            and self.pareto_compare_metric not in {"AUROC", "MCC", "log_loss"}
        ):
            raise ValueError(
                "Pareto automatic comparison requires AUROC, MCC or log_loss."
            )
        self.auroc_tolerance = validate_auroc_tolerance(
            self.auroc_tolerance, "BaseSelection.auroc_tolerance"
        )
        if self.auroc_tolerance is not None and self.metrics != {"AUROC": 1.0}:
            raise ValueError(
                "AUROC/log-loss base selection requires metrics={'AUROC': 1.0}."
            )
        if not self.include_inactive:
            raise ValueError("Base selection must include inactive configurations.")


@dataclass
class QualificationGate:
    enabled: bool = False
    metric: str = "MCC"
    threshold: float | None = None

    def __post_init__(self) -> None:
        raw = str(self.metric).strip().casefold().replace("-", "_").replace(" ", "_")
        if raw == "nmcc" and self.threshold is not None:
            self.threshold = 2.0 * float(self.threshold) - 1.0
        self.metric = canonical_metric_name(str(self.metric))
        if self.enabled and self.threshold is None:
            raise ValueError(
                "QualificationGate.threshold is required when the gate is enabled."
            )

    def qualifies(self, score: float) -> bool:
        if not self.enabled:
            return True
        if self.threshold is None:
            raise ValueError(
                "QualificationGate.threshold is required when the gate is enabled."
            )
        return metric_passes_threshold(score, float(self.threshold), self.metric)


@dataclass
class Evaluation:
    protocol: Literal[
        "repeated_nested_cv",
        "nested_cv",
        "lodo",
        "leave_one_dataset_out",
        "hierarchical_lodo",
    ] = "repeated_nested_cv"
    outer_folds: int = 5
    inner_folds: int = 3
    outer_only: bool = False
    repeats: int = 2
    random_state: int = 42
    split_manifest: str | Path | None = None
    benchmark_id: str | None = None
    inner_grouping: Literal["auto", "outer_group", "subject", "none"] = "auto"
    optimize_metric: Any = "log_loss"
    n_jobs: int | str = 1
    parallel_backend: str = "loky"
    memory_fraction: float = 0.80
    min_worker_memory_gib: float = 1.0
    resource_sample_interval_s: float = 0.10
    diagnostic_thresholds: tuple[float, ...] = ()
    decision_curve_min_threshold: float = 0.01
    decision_curve_max_threshold: float = 0.99
    decision_curve_points: int = 99
    redo: bool = False

    def __post_init__(self) -> None:
        protocol = normalize_evaluation_protocol(self.protocol)
        if protocol not in SUPPORTED_EVALUATION_PROTOCOLS:
            raise ValueError(f"Unsupported evaluation protocol {self.protocol!r}.")
        self.protocol = protocol
        if self.split_manifest is not None:
            self.split_manifest = str(Path(self.split_manifest).expanduser())
        if self.benchmark_id is not None:
            benchmark_id = str(self.benchmark_id).strip()
            self.benchmark_id = benchmark_id or None
        inner_grouping = str(self.inner_grouping).strip().casefold().replace("-", "_")
        if inner_grouping not in {"auto", "outer_group", "subject", "none"}:
            raise ValueError(
                f"Unsupported Evaluation.inner_grouping {self.inner_grouping!r}."
            )
        self.inner_grouping = inner_grouping
        self.optimize_metric = canonical_metric_name(str(self.optimize_metric))
        if int(self.inner_folds) < 2:
            raise ValueError("Evaluation.inner_folds must be at least 2.")
        if (
            protocol in {"repeated_nested_cv", "nested_cv"}
            and int(self.outer_folds) < 2
        ):
            raise ValueError("Evaluation.outer_folds must be at least 2 for nested CV.")
        if int(self.repeats) < 1:
            raise ValueError("Evaluation.repeats must be at least 1.")

    @classmethod
    def benchmark(
        cls, *, split_manifest: str | Path | None = None, **values: Any
    ) -> Evaluation:
        settings = {
            "protocol": "repeated_nested_cv",
            "outer_folds": 5,
            "inner_folds": 3,
            "repeats": 3,
            "random_state": 42,
            "benchmark_id": "mllabiome-benchmark-v1",
        }
        if split_manifest is not None:
            settings["split_manifest"] = split_manifest
        settings.update(values)
        return cls(**settings)


@dataclass
class Ensemble:
    max_sizes: tuple[int, ...] = (3,)
    sizes: tuple[int, ...] | None = None
    selection_strategies: tuple[str, ...] = (
        "top_k",
        "best_per_resolution",
        "best_per_learner_type",
        "caruana",
        "super_learner",
    )
    aggregation_strategies: tuple[str, ...] = (
        "mean_proba",
        "weighted_mean_proba",
        "median_proba",
    )
    optimize_metric: Any = "auto"
    selection_mode: str = "nested"
    pooled_super_learner_pool_size: int = 64
    auroc_tolerance: float | None = None
    final_selection_strategy: str = "single_metric"
    mpma_b_selection: str = "legacy"
    mpma_b_softening: str = "none"
    mpma_b_candidate_learners: tuple[str, ...] = ()
    ecdf_member_weights: tuple[tuple[str, float], ...] = ()
    ecdf_reference_learner: str = ""
    include_model_ensembles: bool = True
    late_integrations: tuple[Integration, ...] = ()
    include_inactive: bool = True
    threshold_score: float = 0.30
    threshold_max_members: int = 50
    include_configurations: tuple[tuple[str, str, str], ...] = ()
    exclude_config_ids: tuple[str, ...] = ()
    exclude_learners: tuple[str, ...] = ()
    exclude_resolutions: tuple[str, ...] = ()
    exclude_transformations: tuple[str, ...] = ()
    caruana_iterations: int = 125
    caruana_max_unique_members: int | None = None
    min_pretrained_members: int = 0
    pretrained_learners: tuple[str, ...] = ()
    caruana_early_stopping: bool = False
    caruana_patience: int = 25
    caruana_min_iterations: int = 25
    caruana_sorted_initial_models: int = 0
    probability_degeneracy_policy: str = "report"
    probability_degeneracy_tolerance: float = 1e-6
    advanced_selection_pool_size: int = 128
    population_iterations: int = 400
    population_archive_size: int = 32
    population_random_state: int = 42
    qdo_archive_bins: int = 6
    drep_rho: float = 0.5
    pseo_bqp_omega: float = 0.5
    pseo_bqp_swap_passes: int = 4

    def __post_init__(self) -> None:
        if (
            isinstance(self.min_pretrained_members, bool)
            or not isinstance(self.min_pretrained_members, int)
            or self.min_pretrained_members < 0
        ):
            raise ValueError(
                "Ensemble.min_pretrained_members must be a nonnegative integer."
            )
        if self.min_pretrained_members > max(self.max_sizes, default=0):
            raise ValueError(
                "Ensemble.min_pretrained_members exceeds the maximum ensemble size."
            )
        self.pretrained_learners = tuple(
            str(value).strip() for value in self.pretrained_learners
        )
        if self.min_pretrained_members and not self.pretrained_learners:
            raise ValueError(
                "Ensemble.pretrained_learners is required when min_pretrained_members is positive."
            )
        if (
            self.min_pretrained_members
            and "caruana" in self.selection_strategies
            and self.caruana_max_unique_members is not None
            and self.min_pretrained_members > self.caruana_max_unique_members
        ):
            raise ValueError(
                "Ensemble.min_pretrained_members exceeds the Caruana unique-member cap."
            )
        if self.min_pretrained_members and self.caruana_sorted_initial_models:
            raise ValueError(
                "Pretrained-constrained Caruana requires caruana_sorted_initial_models=0."
            )
        self.optimize_metric = canonical_metric_name(str(self.optimize_metric))
        self.auroc_tolerance = validate_auroc_tolerance(
            self.auroc_tolerance, "Ensemble.auroc_tolerance"
        )
        if (
            isinstance(self.caruana_iterations, bool)
            or not isinstance(self.caruana_iterations, int)
            or self.caruana_iterations < 1
        ):
            raise ValueError("Ensemble.caruana_iterations must be a positive integer.")
        if self.caruana_max_unique_members is not None and (
            isinstance(self.caruana_max_unique_members, bool)
            or not isinstance(self.caruana_max_unique_members, int)
            or self.caruana_max_unique_members < 1
        ):
            raise ValueError(
                "Ensemble.caruana_max_unique_members must be None or a positive integer."
            )
        if (
            isinstance(self.caruana_sorted_initial_models, bool)
            or not isinstance(self.caruana_sorted_initial_models, int)
            or not 0 <= self.caruana_sorted_initial_models <= self.caruana_iterations
        ):
            raise ValueError(
                "Ensemble.caruana_sorted_initial_models must lie between 0 and caruana_iterations."
            )
        if (
            self.caruana_max_unique_members is not None
            and self.caruana_sorted_initial_models > self.caruana_max_unique_members
        ):
            raise ValueError(
                "Ensemble.caruana_sorted_initial_models cannot exceed caruana_max_unique_members."
            )
        self.caruana_early_stopping = bool(self.caruana_early_stopping)
        if (
            isinstance(self.caruana_patience, bool)
            or not isinstance(self.caruana_patience, int)
            or self.caruana_patience < 1
        ):
            raise ValueError("Ensemble.caruana_patience must be a positive integer.")
        if (
            isinstance(self.caruana_min_iterations, bool)
            or not isinstance(self.caruana_min_iterations, int)
            or self.caruana_min_iterations < 1
        ):
            raise ValueError(
                "Ensemble.caruana_min_iterations must be a positive integer."
            )
        self.probability_degeneracy_policy = str(self.probability_degeneracy_policy)
        if self.probability_degeneracy_policy not in {"off", "report", "exclude"}:
            raise ValueError(
                "Ensemble.probability_degeneracy_policy must be off, report, or exclude."
            )
        self.probability_degeneracy_tolerance = float(
            self.probability_degeneracy_tolerance
        )
        if (
            not math.isfinite(self.probability_degeneracy_tolerance)
            or self.probability_degeneracy_tolerance < 0
        ):
            raise ValueError(
                "Ensemble.probability_degeneracy_tolerance must be finite and nonnegative."
            )
        for name, minimum in (
            ("advanced_selection_pool_size", 0),
            ("population_iterations", 1),
            ("population_archive_size", 2),
            ("qdo_archive_bins", 2),
            ("pseo_bqp_swap_passes", 0),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"Ensemble.{name} must be an integer >= {minimum}.")
        if (
            isinstance(self.population_random_state, bool)
            or not isinstance(self.population_random_state, int)
            or self.population_random_state < 0
        ):
            raise ValueError(
                "Ensemble.population_random_state must be a nonnegative integer."
            )
        self.drep_rho = float(self.drep_rho)
        if not math.isfinite(self.drep_rho) or not 0.0 < self.drep_rho < 1.0:
            raise ValueError("Ensemble.drep_rho must lie strictly between 0 and 1.")
        self.pseo_bqp_omega = float(self.pseo_bqp_omega)
        if (
            not math.isfinite(self.pseo_bqp_omega)
            or not 0.0 <= self.pseo_bqp_omega <= 1.0
        ):
            raise ValueError("Ensemble.pseo_bqp_omega must lie between 0 and 1.")
        self.selection_mode = str(self.selection_mode)
        if self.selection_mode not in {"nested", "pooled_grid"}:
            raise ValueError("Ensemble.selection_mode must be nested or pooled_grid.")
        self.final_selection_strategy = (
            str(self.final_selection_strategy).strip().casefold()
        )
        if self.final_selection_strategy not in {
            "single_metric",
            "pareto_auroc_logloss_ideal",
        }:
            raise ValueError(
                "Ensemble.final_selection_strategy must be single_metric or pareto_auroc_logloss_ideal."
            )
        if self.final_selection_strategy == "pareto_auroc_logloss_ideal":
            if self.selection_mode != "pooled_grid":
                raise ValueError(
                    "Pareto final ensemble selection requires selection_mode='pooled_grid'."
                )
            if self.auroc_tolerance is not None:
                raise ValueError(
                    "Pareto final ensemble selection cannot be combined with auroc_tolerance."
                )
        if (
            not isinstance(self.pooled_super_learner_pool_size, int)
            or self.pooled_super_learner_pool_size < 0
        ):
            raise ValueError(
                "Ensemble.pooled_super_learner_pool_size must be a nonnegative integer."
            )
        if self.auroc_tolerance is not None and self.optimize_metric != "AUROC":
            raise ValueError(
                "AUROC/log-loss ensemble selection requires optimize_metric='AUROC'."
            )
        self.mpma_b_selection = str(self.mpma_b_selection)
        self.mpma_b_softening = str(self.mpma_b_softening)
        self.mpma_b_candidate_learners = tuple(
            str(value) for value in self.mpma_b_candidate_learners
        )
        self.ecdf_member_weights = tuple(
            (str(name), float(weight)) for name, weight in self.ecdf_member_weights
        )
        self.ecdf_reference_learner = str(self.ecdf_reference_learner)
        names = [name for name, _ in self.ecdf_member_weights]
        if len(names) != len(set(names)) or any(not name.strip() for name in names):
            raise ValueError(
                "ECDF member weights require unique nonempty learner names."
            )
        if any(
            not math.isfinite(weight) or weight <= 0.0
            for _, weight in self.ecdf_member_weights
        ):
            raise ValueError("ECDF member weights must be positive and finite.")
        if "ecdf_weighted_quantile" in self.aggregation_strategies:
            if (
                len(self.ecdf_member_weights) < 2
                or self.ecdf_reference_learner not in names
            ):
                raise ValueError(
                    "ECDF weighted quantile aggregation requires weights for all members and a valid reference learner."
                )
        if any(not value.strip() for value in self.mpma_b_candidate_learners):
            raise ValueError(
                "Ensemble.mpma_b_candidate_learners cannot contain empty names."
            )
        if self.mpma_b_selection not in {"legacy", "consensus_medoid7"}:
            raise ValueError("Unsupported MPMA-B selection strategy")
        if self.mpma_b_softening not in {"none", "discrimination_oof"}:
            raise ValueError("Unsupported MPMA-B softening strategy")
        self.max_sizes = tuple(int(value) for value in self.max_sizes)
        if self.sizes is not None:
            self.sizes = tuple(int(value) for value in self.sizes)
        self.selection_strategies = tuple(
            str(value) for value in self.selection_strategies
        )
        self.aggregation_strategies = tuple(
            str(value) for value in self.aggregation_strategies
        )
        self.include_model_ensembles = bool(self.include_model_ensembles)
        self.late_integrations = tuple(self.late_integrations)
        if not all(
            isinstance(value, Integration) and value.stage == "late"
            for value in self.late_integrations
        ):
            raise TypeError(
                "Ensemble.late_integrations must contain only late-stage Integration instances."
            )
        if not self.max_sizes or any(value < 2 for value in self.max_sizes):
            raise ValueError("Every Ensemble.max_sizes entry must be at least 2.")
        if not self.selection_strategies:
            raise ValueError("Ensemble.selection_strategies must be non-empty.")
        if not self.aggregation_strategies:
            raise ValueError("Ensemble.aggregation_strategies must be non-empty.")


@dataclass(frozen=True)
class LocalExplanations:
    representatives: bool = True
    sample_ids: tuple[str, ...] = ()
    stored_features: int = 15
    displayed_features: int = 8
    regression_quantiles: tuple[float, ...] = (0.25, 0.50, 0.75)

    def __post_init__(self) -> None:
        object.__setattr__(self, "sample_ids", tuple(str(x) for x in self.sample_ids))
        object.__setattr__(
            self,
            "regression_quantiles",
            tuple(float(x) for x in self.regression_quantiles),
        )
        if int(self.stored_features) < 1:
            raise ValueError("LocalExplanations.stored_features must be at least 1.")
        if int(self.displayed_features) < 1:
            raise ValueError("LocalExplanations.displayed_features must be at least 1.")
        if not self.regression_quantiles or any(
            not 0.0 < x < 1.0 for x in self.regression_quantiles
        ):
            raise ValueError(
                "LocalExplanations.regression_quantiles must contain values strictly between 0 and 1."
            )


@dataclass(init=False)
class Explainability:
    targets: str | tuple[str, ...] = "auto"
    top_k: int = 30
    methods: tuple[Any, ...] = (SHAP(), Permutation(), ALE())
    anatomical_traceability: AnatomicalTraceability | None = None
    classes: str | tuple[int | str, ...] = "auto"
    profile: str = "standard"
    random_state: int = 42
    local: LocalExplanations = LocalExplanations()
    keep_cache: bool = False
    n_jobs: int | str | None = None
    parallel_backend: str | None = None
    skip_member: tuple[str, ...] = ()

    def __init__(
        self,
        targets: str | Sequence[str] = "auto",
        top_k: int = 30,
        methods: Sequence[Any] = (SHAP(), Permutation(), ALE()),
        classes: str | Sequence[int | str] = "auto",
        profile: str = "standard",
        random_state: int = 42,
        local: LocalExplanations | None = None,
        keep_cache: bool = False,
        n_jobs: int | str | None = None,
        parallel_backend: str | None = None,
        skip_member: str | Sequence[str] | None = None,
        **unknown_options: Any,
    ) -> None:
        legacy_keys = {
            "local_explanations",
            "representative_instances",
            "instance_sample_ids",
            "local_top_k",
            "top_instance_features",
            "representative_quantiles",
        }
        legacy = {
            key: unknown_options.pop(key)
            for key in tuple(unknown_options)
            if key in legacy_keys
        }
        if unknown_options:
            unknown = ", ".join(sorted(unknown_options))
            raise TypeError(f"Unknown Explainability option(s): {unknown}.")
        if local is not None and legacy:
            raise TypeError(
                "Use either Explainability.local or legacy local-explanation options, not both."
            )
        self.targets = _normalise_explainability_targets_config(targets)
        self.top_k = int(top_k)
        self.profile = normalise_profile(profile)
        anatomical = [m for m in methods if isinstance(m, AnatomicalTraceability)]
        if len(anatomical) > 1:
            raise ValueError("Only one AnatomicalTraceability configuration is allowed")
        self.anatomical_traceability = anatomical[0] if anatomical else None
        self.methods = tuple(
            apply_profile(m, self.profile)
            for m in methods
            if not isinstance(m, AnatomicalTraceability)
        )
        if not self.methods:
            raise ValueError(
                "At least one predictive explainability method is required"
            )
        self.classes = _normalise_explainability_classes_config(classes)
        self.random_state = int(random_state)
        self.local = local if local is not None else _legacy_local_explanations(legacy)
        self.keep_cache = bool(keep_cache)
        self.n_jobs = n_jobs
        self.skip_member = _normalise_explainability_skip_member(skip_member)
        self.parallel_backend = (
            None if parallel_backend is None else str(parallel_backend)
        )

    @property
    def local_explanations(self) -> str:
        return _effective_local_explanations_mode(self)

    @property
    def representative_instances(self) -> bool:
        return bool(self.local.representatives)

    @property
    def instance_sample_ids(self) -> tuple[str, ...]:
        return tuple(self.local.sample_ids)

    @property
    def local_top_k(self) -> int:
        return int(self.local.stored_features)

    @property
    def top_instance_features(self) -> int:
        return int(self.local.displayed_features)

    @property
    def representative_quantiles(self) -> tuple[float, ...]:
        return tuple(self.local.regression_quantiles)


def _legacy_local_explanations(options: Mapping[str, Any]) -> LocalExplanations:
    if not options:
        return LocalExplanations()
    representatives = bool(options.get("representative_instances", True))
    sample_ids = tuple(str(x) for x in options.get("instance_sample_ids", ()))
    stored_features = int(options.get("local_top_k", 15))
    displayed_features = int(options.get("top_instance_features", 8))
    quantiles = tuple(
        float(x) for x in options.get("representative_quantiles", (0.25, 0.50, 0.75))
    )
    mode = LocalExplanationMode.parse(options.get("local_explanations", "auto"))
    if mode is LocalExplanationMode.NONE:
        representatives = False
        sample_ids = ()
    elif mode is LocalExplanationMode.REPRESENTATIVE:
        representatives = True
        sample_ids = ()
    elif mode is LocalExplanationMode.REQUESTED:
        representatives = False
    elif mode is LocalExplanationMode.REPRESENTATIVE_AND_REQUESTED:
        representatives = True
    return LocalExplanations(
        representatives=representatives,
        sample_ids=sample_ids,
        stored_features=stored_features,
        displayed_features=displayed_features,
        regression_quantiles=quantiles,
    )


def _effective_local_explanations_mode(explainability: Any) -> str:
    methods = tuple(getattr(explainability, "methods", ()))
    if not any(method_has_local(method) for method in methods):
        return "none"
    local = getattr(explainability, "local", None)
    if local is None:
        local = _legacy_local_explanations(
            {
                "representative_instances": getattr(
                    explainability, "representative_instances", True
                ),
                "instance_sample_ids": getattr(
                    explainability, "instance_sample_ids", ()
                ),
            }
        )
    representative = bool(local.representatives)
    requested = bool(local.sample_ids)
    if representative and requested:
        return "representative_and_requested"
    if representative:
        return "representative"
    if requested:
        return "requested"
    return "none"


def _normalise_explainability_skip_member(
    value: str | Sequence[str] | None,
) -> tuple[str, ...]:
    if value is None:
        return ()
    values = (value,) if isinstance(value, str) else value
    if not isinstance(values, Sequence):
        raise TypeError(
            "Explainability.skip_member must be a string or a sequence of strings."
        )
    names = []
    for item in values:
        if not isinstance(item, str):
            raise TypeError("Explainability.skip_member entries must be strings.")
        name = item.strip().casefold()
        if not name:
            raise ValueError("Explainability.skip_member entries must be nonempty.")
        names.append(name)
    return tuple(dict.fromkeys(names))


def _normalise_explainability_targets_config(
    targets: str | Sequence[str],
) -> str | tuple[str, ...]:
    if isinstance(targets, str):
        text = targets.strip()
        return text or "auto"
    out = tuple(str(x).strip() for x in targets if str(x).strip())
    return out or "auto"


def _normalise_explainability_classes_config(
    classes: str | Sequence[int | str],
) -> str | tuple[int | str, ...]:
    if isinstance(classes, str):
        text = classes.strip()
        return text or "auto"
    out = tuple(x for x in classes if str(x).strip())
    return out or "auto"


def _configured_class_count(source: Any) -> int | None:
    labels = getattr(source, "class_labels", None)
    if labels is not None:
        return len(tuple(labels))
    label_map = getattr(source, "label_map", None)
    if label_map:
        return len({int(value) for value in label_map.values()})
    return None


def _validate_metric(
    metric: str,
    task: str,
    protocol: str,
    n_classes: int | None,
    role: str,
) -> str:
    canonical = canonical_metric_name(metric)
    if task == "classification":
        allowed = set(CLASSIFICATION_METRIC_COLUMNS)
        if canonical not in allowed:
            raise ValueError(
                f"{role}={metric!r} is not a supported classification metric. "
                f"Supported metrics: {sorted(allowed)}."
            )
        if canonical == "cohort_macro_log_loss" and not is_lodo_protocol(protocol):
            raise ValueError(
                f"{role}='cohort_macro_log_loss' requires a LODO evaluation protocol."
            )
        if n_classes is not None and n_classes > 2:
            binary_only = {
                "AUROC",
                "AUROC_MCC",
                "AUCPR",
                "AP",
                "Sensitivity",
                "Specificity",
                "PPV",
                "NPV",
            }
            if canonical in binary_only:
                alternatives = {
                    "AUROC": "AUROC_macro",
                    "AUCPR": "AUCPR_macro",
                    "AP": "AP_macro",
                }
                suggestion = alternatives.get(canonical)
                suffix = f" Use {suggestion!r}." if suggestion else ""
                raise ValueError(
                    f"{role}={canonical!r} is binary-only when the configured outcome has {n_classes} classes.{suffix}"
                )
    elif task == "regression":
        allowed = set(REGRESSION_METRIC_COLUMNS)
        if canonical not in allowed:
            raise ValueError(
                f"{role}={metric!r} is not a supported regression metric. "
                f"Supported metrics: {sorted(allowed)}."
            )
    else:
        raise ValueError(f"Unsupported task {task!r}.")
    return canonical


def _validate_sweep_configuration(sweep: Any) -> None:
    source = sweep.samples if sweep.uses_modalities else sweep.data
    if source is None:
        raise ValueError("Sweep requires a data or samples specification.")
    task = _normalise_sweep_task(source.task)
    protocol = str(sweep.evaluation.protocol)
    n_classes = _configured_class_count(source) if task == "classification" else None
    joint = not sweep.uses_modalities and (
        task == "multilabel" or (task == "multioutput" and source.joint)
    )
    if joint:
        targets = (
            (source.target_col,)
            if isinstance(source.target_col, str)
            else tuple(source.target_col)
        )
        if len(targets) < 2 or len(set(targets)) != len(targets):
            raise ValueError(
                "Joint modeling requires at least two unique target columns."
            )
        if task == "multioutput" and (
            not source.target_tasks
            or any(
                t not in source.target_tasks
                or _normalise_sweep_task(source.target_tasks[t]) != "regression"
                for t in targets
            )
        ):
            raise ValueError(
                "Joint multioutput currently supports exclusively regression targets; assign target_tasks for every target."
            )
        if sweep.gate.enabled:
            raise ValueError(
                "QualificationGate is not available for joint target evaluation."
            )
        if sweep.evaluation.outer_only:
            raise ValueError(
                "Joint target evaluation requires nested cross-validation."
            )
        if (
            sweep.base_selection.auroc_tolerance is not None
            or sweep.ensemble.auroc_tolerance is not None
        ):
            raise ValueError(
                "AUROC tolerance selection is unsupported for joint targets."
            )
        if sweep.ensemble.final_selection_strategy == "pareto_auroc_logloss_ideal":
            raise ValueError(
                "Pareto AUROC/log-loss final ensemble selection requires binary classification."
            )
        allowed = (
            {
                "log_loss",
                "brier",
                "f1_micro",
                "f1_macro",
                "f1_samples",
                "subset_accuracy",
                "hamming_loss",
                "AUROC_macro",
                "AP_macro",
            }
            if task == "multilabel"
            else {"normalized_rmse", "RMSE", "MAE", "MSE", "R2"}
        )
        if str(sweep.evaluation.optimize_metric) not in allowed:
            raise ValueError(
                f"Joint {task} optimize_metric must be one of {sorted(allowed)}."
            )
        return
    if task != "classification" and (
        sweep.base_selection.auroc_tolerance is not None
        or sweep.ensemble.auroc_tolerance is not None
    ):
        raise ValueError("AUROC/log-loss selection requires binary classification.")
    if sweep.ensemble.final_selection_strategy == "pareto_auroc_logloss_ideal":
        if task != "classification" or (n_classes is not None and int(n_classes) != 2):
            raise ValueError(
                "Pareto AUROC/log-loss final ensemble selection requires binary classification."
            )
    if task == "classification":
        for name in sweep.base_selection.metrics:
            _validate_metric(name, task, protocol, n_classes, "BaseSelection.metrics")
    sweep.evaluation.optimize_metric = _validate_metric(
        str(sweep.evaluation.optimize_metric),
        task,
        protocol,
        n_classes,
        "Evaluation.optimize_metric",
    )
    if sweep.gate.enabled:
        sweep.gate.metric = _validate_metric(
            str(sweep.gate.metric),
            task,
            protocol,
            n_classes,
            "QualificationGate.metric",
        )
    ensemble_metric = str(sweep.ensemble.optimize_metric).strip()
    if ensemble_metric.casefold() == "auto":
        ensemble_metric = (
            "log_loss"
            if task == "classification"
            else str(sweep.evaluation.optimize_metric)
        )
    sweep.ensemble.optimize_metric = _validate_metric(
        ensemble_metric,
        task,
        protocol,
        n_classes,
        "Ensemble.optimize_metric",
    )
    supported_selection = {
        "top_k",
        "best_per_resolution",
        "best_per_learner_type",
        "best_deep_ml_pair",
        "best_deep_ml_complementary_pair",
        "quality_diversity",
        "oof_top_k",
        "oof_similarity",
        "diversity",
        "performance_diversity",
        "pareto_optimal_auroc_logloss",
        "pareto_optimal_ml_dl_auroc_logloss",
        "pareto_optimal_ml_dl_auroc_logloss_capped",
        "pareto_optimal_taxonomic_rank_auroc_logloss",
        "pareto_optimal_taxonomic_rank_auroc_logloss_capped",
        "caruana",
        "caruana_constrained",
        "bagged_caruana",
        "caruana_multistart",
        "beam",
        "super_learner",
        "adaptive_super_learner",
        "safe_super_learner",
        "regularized_super_learner",
        "qo_es",
        "qdo_es",
        "drep",
        "pseo_bqp",
    }
    if sweep.ensemble.include_model_ensembles:
        unknown_selection = sorted(
            set(sweep.ensemble.selection_strategies) - supported_selection
        )
        if unknown_selection:
            raise ValueError(
                f"Unsupported ensemble selection strategy(s): {unknown_selection}."
            )
        learned = set(sweep.ensemble.selection_strategies) & {
            "caruana",
            "caruana_constrained",
            "bagged_caruana",
            "caruana_multistart",
            "beam",
            "super_learner",
            "adaptive_super_learner",
            "safe_super_learner",
            "regularized_super_learner",
            "qo_es",
            "qdo_es",
        }
        simple = set(sweep.ensemble.selection_strategies) - learned
        if (
            learned & {"qo_es", "qdo_es"}
            and "weighted_mean_proba" not in sweep.ensemble.aggregation_strategies
        ):
            raise ValueError(
                "QO-ES and QDO-ES require weighted_mean_proba to preserve learned selection frequencies."
            )
    else:
        learned = set()
        simple = set()
    if task == "classification":
        grouped_metrics = {"subject_macro_log_loss", "cohort_macro_log_loss"}
        if sweep.ensemble.optimize_metric in grouped_metrics:
            raise ValueError(
                "Ensemble.optimize_metric does not support grouped macro log-loss objectives; use 'log_loss' for probability-ensemble optimization."
            )
        if (
            sweep.evaluation.optimize_metric == "subject_macro_log_loss"
            or (sweep.gate.enabled and sweep.gate.metric == "subject_macro_log_loss")
        ) and not getattr(source, "subject_id_col", None):
            raise ValueError(
                "subject_macro_log_loss requires an explicit subject_id_col so repeated observations are aggregated by biological subject."
            )
        if sweep.ensemble.include_model_ensembles:
            if not simple and set(sweep.ensemble.aggregation_strategies) == {"cawpe"}:
                raise ValueError(
                    "CAWPE requires a non-learned member selector; Caruana and Super Learner have their own learned weights."
                )
            unknown = sorted(
                set(sweep.ensemble.aggregation_strategies) - set(SUPPORTED_AGGREGATIONS)
            )
            if unknown:
                raise ValueError(
                    f"Unsupported classification ensemble aggregation strategy(s): {unknown}."
                )
            if metric_requires_probability_semantics(sweep.ensemble.optimize_metric):
                invalid = sorted(
                    set(sweep.ensemble.aggregation_strategies)
                    - set(PROBABILITY_PRESERVING_AGGREGATIONS)
                )
                if invalid:
                    raise ValueError(
                        f"Ensemble.optimize_metric={sweep.ensemble.optimize_metric!r} requires probability-valued aggregation. "
                        f"Remove incompatible aggregation strategy(s) {invalid}; allowed strategies are "
                        f"{sorted(PROBABILITY_PRESERVING_AGGREGATIONS)}."
                    )
            if simple - {
                "pareto_optimal_auroc_logloss",
                "pareto_optimal_ml_dl_auroc_logloss",
                "pareto_optimal_ml_dl_auroc_logloss_capped",
                "pareto_optimal_taxonomic_rank_auroc_logloss",
                "pareto_optimal_taxonomic_rank_auroc_logloss_capped",
            } and not any(
                aggregation != "weighted_mean_proba"
                for aggregation in sweep.ensemble.aggregation_strategies
            ):
                raise ValueError(
                    "Simple ensemble selectors require at least one non-weighted aggregation strategy."
                )
        allowed_late = {
            "late_mean_proba",
            "late_weighted_mean_proba",
            "late_super_learner",
            "late_logistic_stacking",
            "late_logit_mean",
        }
        invalid_late = sorted(
            {item.key for item in sweep.ensemble.late_integrations} - allowed_late
        )
        if invalid_late:
            raise ValueError(
                f"Unsupported classification late integration(s): {invalid_late}."
            )
    else:
        classification_only_selection = {
            "caruana_constrained",
            "pareto_optimal_auroc_logloss",
            "pareto_optimal_ml_dl_auroc_logloss",
            "pareto_optimal_ml_dl_auroc_logloss_capped",
            "pareto_optimal_taxonomic_rank_auroc_logloss",
            "pareto_optimal_taxonomic_rank_auroc_logloss_capped",
            "best_deep_ml_pair",
            "best_deep_ml_complementary_pair",
            "quality_diversity",
            "diversity",
            "performance_diversity",
            "bagged_caruana",
            "caruana_multistart",
            "beam",
            "adaptive_super_learner",
            "safe_super_learner",
            "regularized_super_learner",
            "qo_es",
            "qdo_es",
            "drep",
            "pseo_bqp",
        }
        invalid_selection = sorted(
            set(sweep.ensemble.selection_strategies) & classification_only_selection
        )
        if invalid_selection:
            raise ValueError(
                f"Classification-only ensemble selection strategy(s) cannot be used for regression: {invalid_selection}."
            )
        classification_only_aggregation = {
            "cawpe",
            "trimmed_mean",
            "logit_mean",
            "logistic_stacking",
            "elastic_net_stacking",
            "cohort_robust_stacking",
            *ADVANCED_AGGREGATIONS,
        }
        invalid_aggregation = sorted(
            set(sweep.ensemble.aggregation_strategies) & classification_only_aggregation
        )
        if invalid_aggregation:
            raise ValueError(
                f"Classification-only ensemble aggregation strategy(s) cannot be used for regression: {invalid_aggregation}."
            )
        allowed_late = {
            "late_mean_prediction",
            "late_weighted_mean_prediction",
            "late_median_prediction",
            "late_mean_proba",
            "late_weighted_mean_proba",
            "late_super_learner",
        }
        invalid_late = sorted(
            {item.key for item in sweep.ensemble.late_integrations} - allowed_late
        )
        if invalid_late:
            raise ValueError(
                f"Unsupported regression late integration(s): {invalid_late}."
            )


def validate_sweep_class_count(sweep: Any, n_classes: int) -> None:
    if int(n_classes) < 2:
        raise ValueError("Classification requires at least two outcome classes.")
    if int(n_classes) != 2 and (
        sweep.base_selection.auroc_tolerance is not None
        or sweep.ensemble.auroc_tolerance is not None
    ):
        raise ValueError("AUROC/log-loss selection requires binary classification.")
    if (
        int(n_classes) != 2
        and sweep.ensemble.final_selection_strategy == "pareto_auroc_logloss_ideal"
    ):
        raise ValueError(
            "Pareto AUROC/log-loss final ensemble selection requires binary classification."
        )
    protocol = str(sweep.evaluation.protocol)
    sweep.evaluation.optimize_metric = _validate_metric(
        str(sweep.evaluation.optimize_metric),
        "classification",
        protocol,
        int(n_classes),
        "Evaluation.optimize_metric",
    )
    for name in sweep.base_selection.metrics:
        _validate_metric(
            name, "classification", protocol, int(n_classes), "BaseSelection.metrics"
        )
    if sweep.gate.enabled:
        sweep.gate.metric = _validate_metric(
            str(sweep.gate.metric),
            "classification",
            protocol,
            int(n_classes),
            "QualificationGate.metric",
        )
    sweep.ensemble.optimize_metric = _validate_metric(
        str(sweep.ensemble.optimize_metric),
        "classification",
        protocol,
        int(n_classes),
        "Ensemble.optimize_metric",
    )


@dataclass(frozen=True)
class Explore:
    ranks: tuple[str, ...] = ("genus", "species")
    top_taxa: int = 12
    heatmap_top: int = 30
    min_prevalence: float = 0.10
    detection_limit: float = 0.0
    zero_replacement: float | None = None
    permutations: int = 999
    bootstrap_replicates: int = 2000
    confidence_level: float = 0.95
    differential_abundance: str = "auto"
    da_covariates: tuple[str, ...] = ()
    da_alpha: float = 0.05
    da_label_top: int = 8
    ancombc2_runtime: str = "auto"
    ancombc2_p_adjust_method: str = "holm"
    ancombc2_pseudo_sens: bool = True
    ancombc2_structural_zeros: bool = True
    ancombc2_neg_lb: bool | None = None
    ancombc2_workers: int = 1
    unifrac_tree_path: str | Path | None = None
    unifrac_feature_to_tip: Mapping[str, str] | str | Path | None = None
    unifrac_rank: str = "species"
    unifrac_alpha: float = 0.5
    unifrac_unmatched: str = "error"
    unifrac_min_sample_coverage: float = 0.95
    random_state: int = 42

    def __post_init__(self) -> None:
        ranks = tuple(
            dict.fromkeys(str(value).strip().casefold() for value in self.ranks)
        )
        invalid = sorted(set(ranks) - set(TAXONOMIC_LEVELS) - {"all", "raw"})
        if invalid:
            raise ValueError(f"Unsupported Explore.ranks: {invalid!r}.")
        if int(self.top_taxa) < 1:
            raise ValueError("Explore.top_taxa must be at least 1.")
        if int(self.heatmap_top) < 2:
            raise ValueError("Explore.heatmap_top must be at least 2.")
        if not 0.0 <= float(self.min_prevalence) <= 1.0:
            raise ValueError("Explore.min_prevalence must be between 0 and 1.")
        if float(self.detection_limit) < 0.0:
            raise ValueError("Explore.detection_limit cannot be negative.")
        if (
            self.zero_replacement is not None
            and not 0.0 < float(self.zero_replacement) < 1.0
        ):
            raise ValueError(
                "Explore.zero_replacement must be between 0 and 1 when provided."
            )
        if int(self.permutations) < 99:
            raise ValueError("Explore.permutations must be at least 99.")
        if int(self.bootstrap_replicates) < 200:
            raise ValueError("Explore.bootstrap_replicates must be at least 200.")
        if not 0.50 < float(self.confidence_level) < 1.0:
            raise ValueError("Explore.confidence_level must be between 0.50 and 1.0.")
        backend = str(self.differential_abundance).strip().casefold().replace("-", "_")
        aliases = {"ancom_bc2": "ancombc2", "clr_model": "clr", "none": "off"}
        backend = aliases.get(backend, backend)
        if backend not in {"auto", "ancombc2", "clr", "off"}:
            raise ValueError(
                "Explore.differential_abundance must be one of: auto, ancombc2, clr, off."
            )
        covariates = tuple(
            dict.fromkeys(str(value).strip() for value in self.da_covariates)
        )
        if any(not value for value in covariates):
            raise ValueError("Explore.da_covariates cannot contain empty names.")
        if not 0.0 < float(self.da_alpha) < 1.0:
            raise ValueError("Explore.da_alpha must be between 0 and 1.")
        if int(self.da_label_top) < 0:
            raise ValueError("Explore.da_label_top cannot be negative.")
        runtime = str(self.ancombc2_runtime).strip().casefold()
        if runtime not in {"auto", "system", "managed"}:
            raise ValueError(
                "Explore.ancombc2_runtime must be one of: auto, system, managed."
            )
        p_adjust = str(self.ancombc2_p_adjust_method).strip()
        if p_adjust not in {
            "holm",
            "hochberg",
            "hommel",
            "bonferroni",
            "BH",
            "BY",
            "fdr",
            "none",
        }:
            raise ValueError("Unsupported Explore.ancombc2_p_adjust_method.")
        if int(self.ancombc2_workers) < 1:
            raise ValueError("Explore.ancombc2_workers must be at least 1.")
        if self.unifrac_rank not in TAXONOMIC_LEVELS:
            raise ValueError("Explore.unifrac_rank must be a taxonomic rank.")
        if (
            not math.isfinite(float(self.unifrac_alpha))
            or not 0 <= float(self.unifrac_alpha) <= 1
        ):
            raise ValueError("Explore.unifrac_alpha must lie in [0, 1].")
        if self.unifrac_unmatched not in {"error", "drop"}:
            raise ValueError("Explore.unifrac_unmatched must be 'error' or 'drop'.")
        if (
            not math.isfinite(float(self.unifrac_min_sample_coverage))
            or not 0 < float(self.unifrac_min_sample_coverage) <= 1
        ):
            raise ValueError("Explore.unifrac_min_sample_coverage must lie in (0, 1].")
        object.__setattr__(self, "ranks", ranks)
        object.__setattr__(self, "top_taxa", int(self.top_taxa))
        object.__setattr__(self, "heatmap_top", int(self.heatmap_top))
        object.__setattr__(self, "min_prevalence", float(self.min_prevalence))
        object.__setattr__(self, "detection_limit", float(self.detection_limit))
        if self.zero_replacement is not None:
            object.__setattr__(self, "zero_replacement", float(self.zero_replacement))
        object.__setattr__(self, "permutations", int(self.permutations))
        object.__setattr__(self, "bootstrap_replicates", int(self.bootstrap_replicates))
        object.__setattr__(self, "confidence_level", float(self.confidence_level))
        object.__setattr__(self, "differential_abundance", backend)
        object.__setattr__(self, "da_covariates", covariates)
        object.__setattr__(self, "da_alpha", float(self.da_alpha))
        object.__setattr__(self, "da_label_top", int(self.da_label_top))
        object.__setattr__(self, "ancombc2_runtime", runtime)
        object.__setattr__(self, "ancombc2_p_adjust_method", p_adjust)
        object.__setattr__(self, "ancombc2_workers", int(self.ancombc2_workers))
        object.__setattr__(self, "random_state", int(self.random_state))


@dataclass(frozen=True)
class Robustness:
    covariates: tuple[str, ...] = ()
    technical: tuple[str, ...] = ()
    subgroups: tuple[str, ...] = ()
    targets: tuple[str, ...] = ("mpma_b", "mpma_e")
    top_k: int = 30
    min_subgroup_size: int = 10
    min_subgroup_clusters: int | None = None
    min_class_clusters: int = 5
    bootstrap_replicates: int = 2000
    confidence_level: float = 0.95
    min_bootstrap_valid_fraction: float = 0.80
    random_state: int = 42

    def __post_init__(self) -> None:
        targets = tuple(
            str(value).strip().casefold().replace("-", "_") for value in self.targets
        )
        invalid = sorted(set(targets) - {"mpma_b", "mpma_e"})
        if invalid:
            raise ValueError(f"Unsupported Robustness.targets: {invalid!r}.")
        if int(self.top_k) < 1:
            raise ValueError("Robustness.top_k must be at least 1.")
        if int(self.min_subgroup_size) < 2:
            raise ValueError("Robustness.min_subgroup_size must be at least 2.")
        if (
            self.min_subgroup_clusters is not None
            and int(self.min_subgroup_clusters) < 2
        ):
            raise ValueError(
                "Robustness.min_subgroup_clusters must be at least 2 when provided."
            )
        if int(self.min_class_clusters) < 1:
            raise ValueError("Robustness.min_class_clusters must be at least 1.")
        if int(self.bootstrap_replicates) < 200:
            raise ValueError("Robustness.bootstrap_replicates must be at least 200.")
        if not 0.50 < float(self.confidence_level) < 1.0:
            raise ValueError(
                "Robustness.confidence_level must be between 0.50 and 1.0."
            )
        if not 0.50 <= float(self.min_bootstrap_valid_fraction) <= 1.0:
            raise ValueError(
                "Robustness.min_bootstrap_valid_fraction must be between 0.50 and 1.0."
            )
        object.__setattr__(self, "targets", targets)
        object.__setattr__(
            self,
            "covariates",
            tuple(dict.fromkeys(str(value) for value in self.covariates)),
        )
        object.__setattr__(
            self,
            "technical",
            tuple(dict.fromkeys(str(value) for value in self.technical)),
        )
        object.__setattr__(
            self,
            "subgroups",
            tuple(dict.fromkeys(str(value) for value in self.subgroups)),
        )
        object.__setattr__(self, "top_k", int(self.top_k))
        object.__setattr__(self, "min_subgroup_size", int(self.min_subgroup_size))
        if self.min_subgroup_clusters is not None:
            object.__setattr__(
                self, "min_subgroup_clusters", int(self.min_subgroup_clusters)
            )
        object.__setattr__(self, "min_class_clusters", int(self.min_class_clusters))
        object.__setattr__(self, "bootstrap_replicates", int(self.bootstrap_replicates))
        object.__setattr__(self, "confidence_level", float(self.confidence_level))
        object.__setattr__(
            self,
            "min_bootstrap_valid_fraction",
            float(self.min_bootstrap_valid_fraction),
        )
        object.__setattr__(self, "random_state", int(self.random_state))


@dataclass(frozen=True)
class Inference:
    abundance_path: Path | str
    targets: tuple[str, ...] = ("mpma_b", "mpma_e")
    metadata_path: Path | str | None = None
    format: str = "same"
    sample_id_col: str | None = None
    feature_policy: str = "strict"
    allow_training_sample_overlap: bool = False
    save_weights: bool = True
    training_abundance_scale: str | None = None
    inference_abundance_scale: str | None = None
    conformal_alpha: float | None = None
    conformal_calibration_predictions: Path | str | None = None
    conformal_calibration_labels: Path | str | None = None

    def __post_init__(self) -> None:
        targets = tuple(
            dict.fromkeys(
                str(value).strip().casefold().replace("-", "_")
                for value in self.targets
            )
        )
        invalid = sorted(set(targets) - {"mpma_b", "mpma_e"})
        if invalid or not targets:
            raise ValueError(
                f"Inference.targets must contain one or both of 'mpma_b' and 'mpma_e'; got {invalid or targets!r}."
            )
        format_value = str(self.format).strip().casefold().replace("-", "_")
        if format_value not in {
            "same",
            "mllab",
            "matrix_tsv",
            "metaphlan",
            "metaphlan_tsv",
            "profile_tsv",
            "csv",
            "wide_csv",
        }:
            raise ValueError(f"Unsupported Inference.format {self.format!r}.")
        policy = str(self.feature_policy).strip().casefold().replace("-", "_")
        if policy not in {"strict", "zero_fill"}:
            raise ValueError(
                "Inference.feature_policy must be 'strict' or 'zero_fill'."
            )
        if not isinstance(self.save_weights, bool):
            raise TypeError("Inference.save_weights must be a boolean.")
        if self.conformal_alpha is not None and not self.save_weights:
            raise ValueError(
                "Conformal prediction requires save_weights=True to verify frozen model artifacts."
            )
        conformal_fields = (
            self.conformal_alpha,
            self.conformal_calibration_predictions,
            self.conformal_calibration_labels,
        )
        if any(value is not None for value in conformal_fields):
            if not all(value is not None for value in conformal_fields):
                raise ValueError(
                    "Conformal inference requires alpha, calibration predictions and calibration labels."
                )
            if not 0 < float(self.conformal_alpha) < 1:
                raise ValueError("Inference.conformal_alpha must lie in (0, 1).")
        for field_name in ("training_abundance_scale", "inference_abundance_scale"):
            raw_scale = getattr(self, field_name)
            scale = None if raw_scale is None else str(raw_scale).strip().casefold()
            if scale in {"", "auto"}:
                scale = None
            if scale is not None and scale not in {
                "counts",
                "percentage",
                "proportion",
            }:
                raise ValueError(
                    f"Inference.{field_name} must be 'counts', 'percentage', 'proportion', or None."
                )
            object.__setattr__(self, field_name, scale)
        sample_id_col = (
            None if self.sample_id_col is None else str(self.sample_id_col).strip()
        )
        if sample_id_col == "":
            sample_id_col = None
        object.__setattr__(self, "targets", targets)
        object.__setattr__(self, "format", format_value)
        object.__setattr__(self, "feature_policy", policy)
        object.__setattr__(self, "sample_id_col", sample_id_col)
        object.__setattr__(
            self,
            "allow_training_sample_overlap",
            bool(self.allow_training_sample_overlap),
        )


@dataclass
class Sweep:
    data: Data | None
    experiment_dir: Path | str
    resolutions: Sequence[tuple[str, Sequence[str]] | str] = field(
        default_factory=lambda: (("species", ("species",)),)
    )
    count_transformations: Sequence[Any] = field(
        default_factory=_default_transformations
    )
    learners: Any = field(default_factory=tuple)
    learner_resolutions: Mapping[str, Sequence[str]] = field(default_factory=dict)
    evaluation: Evaluation = field(default_factory=Evaluation)
    base_selection: BaseSelection = field(default_factory=BaseSelection)
    federated: Federated | None = None
    gate: QualificationGate = field(default_factory=QualificationGate)
    ensemble: Ensemble = field(default_factory=Ensemble)
    explore: Explore = field(default_factory=Explore)
    explainability: Explainability = field(default_factory=Explainability)
    robustness: Robustness | None = None
    inference: Inference | None = None
    title: str = "mllabiome sweep"
    samples: Samples | None = None
    modalities: Sequence[Modality] = field(default_factory=tuple)
    brain_traceability: BrainTraceabilityConfig | None = None
    brain: Brain | None = None
    representations: Mapping[str, Sequence[Any]] = field(default_factory=dict)
    transformations: Mapping[str, Sequence[Any]] = field(default_factory=dict)
    integrations: Sequence[Integration] = field(
        default_factory=lambda: (Integration("unimodal"),)
    )
    include_representation_impact: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.include_representation_impact, bool):
            raise TypeError("Sweep.include_representation_impact must be a boolean.")
        if self.brain is not None:
            from .brain.representations import attach_brain_representations

            attach_brain_representations(self)
        validate_model_specs(self.learners, context="Sweep.learners / MODELS")
        late_integrations = tuple(
            item
            for item in self.integrations
            if isinstance(item, Integration) and item.stage == "late"
        )
        if late_integrations != self.ensemble.late_integrations:
            self.ensemble = replace(self.ensemble, late_integrations=late_integrations)
        _validate_sweep_configuration(self)

    def root(self) -> Path:
        return Path(self.experiment_dir)

    @property
    def uses_modalities(self) -> bool:
        return self.samples is not None or bool(self.modalities)


def build_sweep_from_module(mod: Any) -> Sweep:
    if hasattr(mod, "VIEWS"):
        raise TypeError(
            "VIEWS is not supported. Use MODALITIES with mllabiome.Modality(...)."
        )
    if hasattr(mod, "build_sweep"):
        obj = mod.build_sweep()
        if not isinstance(obj, Sweep):
            raise TypeError("build_sweep() must return mllabiome.Sweep.")
        return obj
    if hasattr(mod, "SWEEP"):
        obj = mod.SWEEP
        if not isinstance(obj, Sweep):
            raise TypeError("SWEEP must be an instance of mllabiome.Sweep.")
        return obj
    if hasattr(mod, "SAMPLES") or hasattr(mod, "MODALITIES"):
        missing = [
            name
            for name in ("EXPERIMENT_DIR", "SAMPLES", "MODALITIES")
            if not hasattr(mod, name)
        ]
        if missing:
            raise TypeError(f"Modality-based config is missing: {', '.join(missing)}.")
        samples = mod.SAMPLES
        modalities = tuple(mod.MODALITIES)
        if not isinstance(samples, Samples):
            raise TypeError("SAMPLES must be an instance of mllabiome.Samples(...).")
        if not modalities or not all(
            isinstance(modality, Modality) for modality in modalities
        ):
            raise TypeError(
                "MODALITIES must contain one or more mllabiome.Modality(...) instances."
            )
        if hasattr(mod, "TRANSFORMATIONS"):
            transformations = mod.TRANSFORMATIONS
        elif hasattr(mod, "_build_transformations"):
            transformations = mod._build_transformations()
        else:
            transformations = {}
        if hasattr(mod, "MODELS"):
            learners = mod.MODELS
        elif hasattr(mod, "_build_models"):
            learners = mod._build_models()
        else:
            raise TypeError(
                "Modality-based config must define MODELS or _build_models()."
            )
        integrations = tuple(getattr(mod, "INTEGRATIONS", (Integration("unimodal"),)))
        if not all(isinstance(item, Integration) for item in integrations):
            raise TypeError(
                "INTEGRATIONS must contain mllabiome.Integration(...) instances."
            )
        ensemble_explicit = hasattr(mod, "ENSEMBLE")
        ensemble = getattr(mod, "ENSEMBLE", Ensemble())
        late_integrations = tuple(item for item in integrations if item.stage == "late")
        if late_integrations:
            ensemble = replace(
                ensemble,
                include_model_ensembles=bool(ensemble_explicit),
                late_integrations=late_integrations,
            )
        return Sweep(
            data=None,
            title=getattr(mod, "TITLE", Path(mod.EXPERIMENT_DIR).name),
            include_representation_impact=getattr(
                mod, "INCLUDE_REPRESENTATION_IMPACT", True
            ),
            experiment_dir=mod.EXPERIMENT_DIR,
            learners=learners,
            learner_resolutions=getattr(mod, "LEARNER_RESOLUTIONS", {}),
            evaluation=getattr(mod, "EVALUATION", Evaluation()),
            base_selection=getattr(mod, "BASE_SELECTION", BaseSelection()),
            federated=getattr(mod, "FEDERATED", None),
            gate=getattr(mod, "GATE", QualificationGate()),
            ensemble=ensemble,
            explore=getattr(mod, "EXPLORE", Explore()),
            explainability=getattr(mod, "EXPLAINABILITY", Explainability()),
            robustness=getattr(mod, "ROBUSTNESS", None),
            inference=getattr(mod, "INFERENCE", None),
            samples=samples,
            modalities=modalities,
            representations=getattr(mod, "REPRESENTATIONS", {}),
            transformations=transformations,
            integrations=integrations,
        )
    required = ["EXPERIMENT_DIR", "DATA"]
    missing = [name for name in required if not hasattr(mod, name)]
    if missing:
        raise TypeError(
            "Config must define "
            + ", ".join(required)
            + f". Missing: {', '.join(missing)}."
        )
    data = mod.DATA
    if not isinstance(data, Data):
        raise TypeError("DATA must be an instance of mllabiome.Data(...).")
    if hasattr(mod, "RESOLUTIONS"):
        resolutions = mod.RESOLUTIONS
    elif hasattr(mod, "_RESOLUTION_SETS"):
        resolutions = mod._RESOLUTION_SETS
    else:
        raise TypeError(
            "Config must define RESOLUTIONS. Legacy _RESOLUTION_SETS is still accepted for compatibility."
        )
    if hasattr(mod, "COUNT_TRANSFORMATIONS"):
        count_transformations = mod.COUNT_TRANSFORMATIONS
    elif hasattr(mod, "_build_count_transformations"):
        count_transformations = mod._build_count_transformations()
    else:
        raise TypeError(
            "Config must define COUNT_TRANSFORMATIONS. Legacy _build_count_transformations() is still accepted for compatibility."
        )
    if hasattr(mod, "MODELS"):
        learners = mod.MODELS
    elif hasattr(mod, "_build_models"):
        learners = mod._build_models()
    else:
        raise TypeError(
            "Config must define MODELS as explicit (name, estimator) pairs. Legacy _build_models() is still accepted for compatibility."
        )
    validate_model_specs(learners, context="MODELS")
    return Sweep(
        title=getattr(mod, "TITLE", Path(mod.EXPERIMENT_DIR).name),
        include_representation_impact=getattr(
            mod, "INCLUDE_REPRESENTATION_IMPACT", True
        ),
        experiment_dir=mod.EXPERIMENT_DIR,
        data=data,
        resolutions=resolutions,
        count_transformations=count_transformations,
        learners=learners,
        learner_resolutions=getattr(mod, "LEARNER_RESOLUTIONS", {}),
        evaluation=getattr(mod, "EVALUATION", Evaluation()),
        base_selection=getattr(mod, "BASE_SELECTION", BaseSelection()),
        federated=getattr(mod, "FEDERATED", None),
        gate=getattr(mod, "GATE", QualificationGate()),
        ensemble=getattr(mod, "ENSEMBLE", Ensemble()),
        explore=getattr(mod, "EXPLORE", Explore()),
        explainability=getattr(mod, "EXPLAINABILITY", Explainability()),
        robustness=getattr(mod, "ROBUSTNESS", None),
        inference=getattr(mod, "INFERENCE", None),
    )


def _normalise_sweep_task(value: str) -> str:
    return SweepTask.parse(value).value


def sweep_task(sweep: Sweep) -> str:
    if sweep.uses_modalities:
        if sweep.samples is None:
            raise ValueError("Modality-based sweeps require Samples.")
        return _normalise_sweep_task(sweep.samples.task)
    if sweep.data is None:
        raise ValueError("Data-based sweeps require Data.")
    return _normalise_sweep_task(sweep.data.task)
