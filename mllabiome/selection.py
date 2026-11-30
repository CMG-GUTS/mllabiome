from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from .selection_policy import rank_auroc_log_loss
from .metrics import (
    aggregate_validation_metric,
    canonical_metric_name,
    compute_metrics,
    compute_regression_metrics,
    metric_is_loss,
)
from .storage import read_table, table_exists, write_table
from . import cooperative_store
from .transformations import _count_transformation_name
from .utils import CLASSIFICATION_METRIC_COLUMNS, dump_json_standard
from .mpma_vnext import consensus_medoid, choose_softening, soften_probabilities
from .pareto_selection import rank_pareto_auroc_logloss, rank_pareto_auroc_mcc


def _eligible_config_ids(configs: pd.DataFrame, plan: Any | None = None) -> set[str]:
    if configs is None or configs.empty or "config_id" not in configs.columns:
        return set()
    frame = configs.copy()
    include_inactive = (
        bool(getattr(plan, "include_inactive", True)) if plan is not None else True
    )
    if not include_inactive and "active" in frame.columns:
        active = pd.to_numeric(frame["active"], errors="coerce").fillna(0).astype(int)
        frame = frame[active.eq(1)]
    if plan is not None:
        whitelist = getattr(plan, "include_configurations", ())
        if whitelist:
            allowed = {tuple(map(str, triple)) for triple in whitelist}
            required = {"learner", "resolution", "count_transformation"}
            missing = required - set(frame.columns)
            if missing:
                raise ValueError(
                    f"Base-selection whitelist requires registry columns: {sorted(missing)}"
                )
            matching = [
                (str(learner), str(resolution), str(transformation)) in allowed
                for learner, resolution, transformation in frame[
                    ["learner", "resolution", "count_transformation"]
                ].itertuples(index=False, name=None)
            ]
            frame = frame.loc[matching]
        exclude_ids = {str(x) for x in getattr(plan, "exclude_config_ids", ())}
        exclude_learners = {str(x) for x in getattr(plan, "exclude_learners", ())}
        exclude_resolutions = {str(x) for x in getattr(plan, "exclude_resolutions", ())}
        exclude_transformations = {
            _count_transformation_name(x)
            for x in getattr(plan, "exclude_transformations", ())
        }
        if exclude_ids:
            frame = frame[~frame["config_id"].astype(str).isin(exclude_ids)]
        if exclude_learners and "learner" in frame.columns:
            frame = frame[~frame["learner"].astype(str).isin(exclude_learners)]
        if exclude_resolutions and "resolution" in frame.columns:
            frame = frame[~frame["resolution"].astype(str).isin(exclude_resolutions)]
        if exclude_transformations and "count_transformation" in frame.columns:
            frame = frame[
                ~frame["count_transformation"].astype(str).isin(exclude_transformations)
            ]
    candidates = (
        tuple(getattr(plan, "mpma_b_candidate_learners", ()))
        if plan is not None
        else ()
    )
    if candidates:
        if "learner" not in frame.columns:
            raise ValueError("MPMA-B learner selection requires learner metadata.")
        available = set(frame["learner"].astype(str))
        unknown = sorted(set(candidates) - available)
        if unknown:
            raise ValueError(f"Unknown MPMA-B candidate learners: {unknown}.")
        frame = frame[frame["learner"].astype(str).isin(candidates)]
    return set(frame["config_id"].astype(str))


def _qualified_pairs(qualification: pd.DataFrame | None) -> set[tuple[str, str]] | None:
    if qualification is None or (
        qualification.empty and len(qualification.columns) == 0
    ):
        return None
    required = {"split_key", "config_id", "qualified"}
    missing = required - set(qualification.columns)
    if missing:
        raise ValueError(
            f"Qualification table is missing required columns: {sorted(missing)}"
        )
    q = qualification.copy()
    q["qualified"] = (
        pd.to_numeric(q["qualified"], errors="coerce").fillna(0).astype(int)
    )
    q = q[q["qualified"].eq(1)]
    return set(zip(q["split_key"].astype(str), q["config_id"].astype(str)))


def _qualified_config_ids_for_splits(
    qualification: pd.DataFrame | None, split_keys: set[str]
) -> set[str] | None:
    pairs = _qualified_pairs(qualification)
    if pairs is None:
        return None
    keys = {str(value) for value in split_keys}
    if not keys:
        return set()
    candidates = {config_id for _, config_id in pairs}
    return {
        config_id
        for config_id in candidates
        if all((split_key, config_id) in pairs for split_key in keys)
    }


def _config_metadata(configs: pd.DataFrame) -> dict[str, dict[str, Any]]:
    if configs is None or configs.empty or "config_id" not in configs.columns:
        return {}
    frame = configs.drop_duplicates("config_id", keep="last")
    return {str(row["config_id"]): row for row in frame.to_dict(orient="records")}


def _inner_score(group: pd.DataFrame, metric: str) -> tuple[float, float]:
    return aggregate_validation_metric(group, metric)


def _complete_config_scores(
    inner: pd.DataFrame,
    metric: str,
    eligible_ids: set[str],
    qualification: pd.DataFrame | None = None,
) -> pd.DataFrame:
    metric = canonical_metric_name(metric)
    required = {"split_key", "inner_key", "config_id", metric}
    missing = required - set(inner.columns)
    if missing:
        raise ValueError(
            f"Inner-results table is missing required columns: {sorted(missing)}"
        )
    frame = inner.copy()
    frame["split_key"] = frame["split_key"].astype(str)
    frame["inner_key"] = frame["inner_key"].astype(str)
    frame["config_id"] = frame["config_id"].astype(str)
    frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    if eligible_ids:
        frame = frame[frame["config_id"].isin(eligible_ids)]
    if "ok" in frame.columns:
        frame["_ok"] = pd.to_numeric(frame["ok"], errors="coerce").fillna(0).astype(int)
    else:
        frame["_ok"] = 1
    qualified = _qualified_pairs(qualification)
    rows: list[dict[str, Any]] = []
    for split_key, split_frame in frame.groupby("split_key", sort=True):
        expected_keys = tuple(sorted(x for x in split_frame["inner_key"].unique() if x))
        expected_set = set(expected_keys)
        if not expected_set:
            continue
        for config_id, group in split_frame.groupby("config_id", sort=True):
            if (
                qualified is not None
                and (str(split_key), str(config_id)) not in qualified
            ):
                continue
            group = group.drop_duplicates("inner_key", keep="last")
            valid = group[
                group["_ok"].eq(1) & np.isfinite(group[metric].to_numpy(dtype=float))
            ]
            valid_keys = set(valid["inner_key"].astype(str))
            if valid_keys != expected_set:
                continue
            score, spread = _inner_score(valid, metric)
            rows.append(
                {
                    "outer_split_key": str(split_key),
                    "config_id": str(config_id),
                    "selection_metric": str(metric),
                    "inner_score": score,
                    "inner_score_std": spread,
                    "n_inner_folds": len(valid),
                }
            )
    return pd.DataFrame(rows)


def _base_selection_scores(
    inner: pd.DataFrame,
    configs: pd.DataFrame,
    base_selection: Any,
    *,
    by_outer: bool,
) -> pd.DataFrame:
    metrics = tuple(base_selection.metrics)
    pareto_strategy = str(base_selection.strategy)
    extra_metrics = set()
    if base_selection.auroc_tolerance is not None or pareto_strategy in {
        "pareto_auroc_logloss_ideal",
        "pareto_best_inner_ideal",
    }:
        extra_metrics.add("log_loss")
    if pareto_strategy in {"pareto_auroc_mcc_ideal", "pareto_best_inner_ideal"}:
        extra_metrics.add("MCC")
    required = {"config_id", "inner_key", *metrics, *extra_metrics}
    if by_outer:
        required.add("split_key")
    missing = required - set(inner.columns)
    if missing:
        raise ValueError(
            f"Inner results lack base-selection columns: {sorted(missing)}"
        )
    eligible = _eligible_config_ids(configs, base_selection)
    if not eligible:
        return pd.DataFrame()
    frame = inner.copy()
    frame["config_id"] = frame["config_id"].astype(str)
    frame["inner_key"] = frame["inner_key"].astype(str)
    if "split_key" in frame:
        frame["split_key"] = frame["split_key"].astype(str)
    frame = frame.loc[frame["config_id"].isin(eligible)]
    keys = ["split_key", "inner_key"] if "split_key" in inner else ["inner_key"]
    frame = frame.drop_duplicates(["config_id", *keys], keep="last")
    for metric in set(metrics) | extra_metrics:
        frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    if "ok" in frame:
        frame = frame.loc[pd.to_numeric(frame["ok"], errors="coerce").fillna(0).eq(1)]
    frame = frame.loc[
        np.isfinite(
            frame[list(set(metrics) | extra_metrics)].to_numpy(dtype=float)
        ).all(axis=1)
    ]
    scope = ["split_key"] if by_outer else []
    if by_outer:
        full = inner.copy()
        full["split_key"] = full["split_key"].astype(str)
        full["inner_key"] = full["inner_key"].astype(str)
        expected = {
            str(key): set(group["inner_key"].astype(str))
            for key, group in full.groupby("split_key", sort=True)
        }
    else:
        if "split_key" in inner:
            full = inner[["split_key", "inner_key"]].astype(str)
            expected = {None: set(map(tuple, full.drop_duplicates().to_numpy()))}
        else:
            expected = {None: set(inner["inner_key"].astype(str))}
    rows = []
    grouped = frame.groupby([*scope, "config_id"], sort=True)
    for group_key, group in grouped:
        split_key, config_id = (
            group_key
            if by_outer
            else (None, group_key[0] if isinstance(group_key, tuple) else group_key)
        )
        if by_outer:
            observed = set(group["inner_key"].astype(str))
        elif "split_key" in group:
            observed = set(
                zip(group["split_key"].astype(str), group["inner_key"].astype(str))
            )
        else:
            observed = set(group["inner_key"].astype(str))
        if observed != expected.get(split_key, set()) or not observed:
            continue
        transformed = np.zeros(len(group), dtype=float)
        row = {
            "config_id": str(config_id),
            "selection_metric": "+".join(
                f"{k}:{v:g}" for k, v in base_selection.metrics.items()
            ),
            "n_inner_folds": int(len(group)),
        }
        if by_outer:
            row["outer_split_key"] = str(split_key)
        for metric, weight in base_selection.metrics.items():
            values = group[metric].to_numpy(dtype=float)
            if base_selection.normalization == "chance_adjusted" and metric == "AUROC":
                values = 2.0 * values - 1.0
            elif metric_is_loss(metric):
                values = -values
            transformed += float(weight) * values
            row[f"inner_{metric}_mean"] = float(group[metric].mean())
            row[f"inner_{metric}_std"] = (
                float(group[metric].std(ddof=1)) if len(group) > 1 else 0.0
            )
        row["inner_score"] = float(transformed.mean())
        row["inner_score_std"] = (
            float(transformed.std(ddof=1)) if len(transformed) > 1 else 0.0
        )
        for metric in extra_metrics:
            row[f"inner_{metric}_mean"] = float(group[metric].mean())
            row[f"inner_{metric}_std"] = (
                float(group[metric].std(ddof=1)) if len(group) > 1 else 0.0
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _rank_base_selection(scores: pd.DataFrame, base_selection: Any) -> pd.DataFrame:
    if base_selection.strategy == "pareto_auroc_logloss_ideal":
        return rank_pareto_auroc_logloss(
            scores, "inner_AUROC_mean", "inner_log_loss_mean", "config_id"
        )
    if base_selection.strategy == "pareto_auroc_mcc_ideal":
        return rank_pareto_auroc_mcc(
            scores, "inner_AUROC_mean", "inner_MCC_mean", "config_id"
        )
    if base_selection.strategy == "pareto_best_inner_ideal":
        alternatives = (
            (
                "auroc_logloss",
                rank_pareto_auroc_logloss(
                    scores, "inner_AUROC_mean", "inner_log_loss_mean", "config_id"
                ),
            ),
            (
                "auroc_mcc",
                rank_pareto_auroc_mcc(
                    scores, "inner_AUROC_mean", "inner_MCC_mean", "config_id"
                ),
            ),
        )
        metric = base_selection.pareto_compare_metric
        key = f"inner_{metric}_mean"
        contenders = []
        for label, ranked in alternatives:
            if ranked.empty:
                continue
            candidate = ranked.iloc[0].to_dict()
            candidate["pareto_selected_objective"] = label
            candidate["pareto_comparison_metric"] = metric
            contenders.append(candidate)
        if not contenders:
            return pd.DataFrame()
        contenders.sort(
            key=lambda row: (
                float(row[key]) if metric == "log_loss" else -float(row[key]),
                float(row["inner_log_loss_mean"]),
                -float(row["inner_AUROC_mean"]),
                str(row["config_id"]),
            )
        )
        return pd.DataFrame(contenders)
    if base_selection.auroc_tolerance is not None:
        return rank_auroc_log_loss(
            scores,
            "inner_AUROC_mean",
            "inner_log_loss_mean",
            base_selection.auroc_tolerance,
            ("config_id",),
        )
    return scores.sort_values(
        ["inner_score", "config_id"], ascending=[False, True], kind="mergesort"
    )


def _selected_base_row(
    best: dict[str, Any],
    metadata: dict[str, Any],
    *,
    final: bool,
    base_selection: Any,
) -> dict[str, Any]:
    row = dict(best)
    row["selection_basis"] = (
        "all_inner_validation_for_final_refit"
        if final
        else "outer_fold_inner_validation"
    )
    row["selection_strategy"] = (
        base_selection.strategy
        if base_selection.strategy.startswith("pareto_")
        else "auroc_constrained_log_loss"
        if base_selection.auroc_tolerance is not None
        else "weighted_inner_metrics"
    )
    if base_selection.auroc_tolerance is not None:
        row["auroc_tolerance"] = float(base_selection.auroc_tolerance)
    if base_selection.strategy == "pareto_best_inner_ideal":
        row["pareto_compare_metric"] = base_selection.pareto_compare_metric
    row["selection_normalization"] = base_selection.normalization
    row["selection_weights"] = dict(base_selection.metrics)
    row["include_inactive"] = True
    for key in (
        "mpdr_id",
        "count_transformation",
        "resolution",
        "levels",
        "learner",
        "candidate_family",
        "modalities",
        "integration",
        "integration_n_components",
    ):
        if key in metadata:
            row[key] = metadata[key]
    return row


def select_mpma_b_by_outer_fold(
    inner: pd.DataFrame,
    configs: pd.DataFrame,
    metric: str,
    plan: Any | None = None,
    qualification: pd.DataFrame | None = None,
    inner_predictions: pd.DataFrame | None = None,
    base_selection: Any | None = None,
) -> pd.DataFrame:
    if base_selection is not None:
        scores = _base_selection_scores(inner, configs, base_selection, by_outer=True)
        if scores.empty:
            return pd.DataFrame()
        metadata = _config_metadata(configs)
        selections = []
        for outer_split_key, group in scores.groupby("outer_split_key", sort=True):
            winner = _rank_base_selection(group, base_selection).iloc[0].to_dict()
            selections.append(
                _selected_base_row(
                    winner,
                    metadata.get(str(winner["config_id"]), {}),
                    final=False,
                    base_selection=base_selection,
                )
            )
        return pd.DataFrame(selections)
    metric = canonical_metric_name(metric)
    eligible_ids = _eligible_config_ids(configs, plan)
    if not eligible_ids:
        return pd.DataFrame()
    scores = _complete_config_scores(inner, metric, eligible_ids, qualification)
    if scores.empty:
        return pd.DataFrame()
    metadata = _config_metadata(configs)
    selected: list[dict[str, Any]] = []
    for outer_split_key, group in scores.groupby("outer_split_key", sort=True):
        winner = (
            group.sort_values(
                ["inner_score", "config_id"],
                ascending=[metric_is_loss(metric), True],
                kind="mergesort",
            )
            .iloc[0]
            .to_dict()
        )
        if (
            getattr(plan, "mpma_b_selection", "legacy") == "consensus_medoid7"
            and metric == "log_loss"
        ):
            if inner_predictions is None:
                raise ValueError(
                    "Consensus-medoid selection requires inner-OOF predictions"
                )
            within = inner_predictions[
                inner_predictions["outer_split_key"]
                .astype(str)
                .eq(str(outer_split_key))
            ]
            chosen = consensus_medoid(within, group["config_id"].astype(str).tolist())
            winner = group[group["config_id"].astype(str).eq(chosen)].iloc[0].to_dict()
        meta = metadata.get(str(winner["config_id"]), {})
        row = {
            "outer_split_key": str(outer_split_key),
            "config_id": str(winner["config_id"]),
            "selection_basis": "outer_fold_inner_validation",
            "selection_metric": str(metric),
            "inner_score": float(winner["inner_score"]),
            "inner_score_std": float(winner["inner_score_std"]),
            "n_inner_folds": int(winner["n_inner_folds"]),
        }
        for key in (
            "mpdr_id",
            "count_transformation",
            "resolution",
            "levels",
            "learner",
            "candidate_family",
            "modalities",
            "integration",
            "integration_n_components",
        ):
            if key in meta:
                row[key] = meta[key]
        if getattr(
            plan, "mpma_b_softening", "none"
        ) == "discrimination_oof" and metric in set(CLASSIFICATION_METRIC_COLUMNS) - {
            "log_loss",
            "brier",
            "subject_macro_log_loss",
            "cohort_macro_log_loss",
        }:
            if inner_predictions is None:
                raise ValueError("OOF probability softening requires inner predictions")
            within = inner_predictions[
                inner_predictions["outer_split_key"]
                .astype(str)
                .eq(str(outer_split_key))
            ]
            if any(str(column).startswith("proba_") for column in within.columns):
                row["probability_softening_alpha"] = choose_softening(
                    within, str(winner["config_id"])
                )
        if getattr(plan, "mpma_b_selection", "legacy") != "legacy":
            row["mpma_b_selection_strategy"] = str(plan.mpma_b_selection)
        selected.append(row)
    return pd.DataFrame(selected)


def select_final_mpma_candidate(
    inner: pd.DataFrame,
    configs: pd.DataFrame,
    metric: str,
    plan: Any | None = None,
    qualification: pd.DataFrame | None = None,
    inner_predictions: pd.DataFrame | None = None,
    base_selection: Any | None = None,
) -> dict[str, Any]:
    if base_selection is not None:
        scores = _base_selection_scores(inner, configs, base_selection, by_outer=False)
        if scores.empty:
            return {}
        winner = _rank_base_selection(scores, base_selection).iloc[0].to_dict()
        return _selected_base_row(
            winner,
            _config_metadata(configs).get(str(winner["config_id"]), {}),
            final=True,
            base_selection=base_selection,
        )
    metric = canonical_metric_name(metric)
    eligible_ids = _eligible_config_ids(configs, plan)
    if not eligible_ids:
        return {}
    required = {"inner_key", "config_id", metric}
    missing = required - set(inner.columns)
    if missing:
        raise ValueError(
            f"Inner-results table is missing required columns: {sorted(missing)}"
        )
    frame = inner.copy()
    frame["inner_key"] = frame["inner_key"].astype(str)
    frame["config_id"] = frame["config_id"].astype(str)
    frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    if eligible_ids:
        frame = frame[frame["config_id"].isin(eligible_ids)]
    if _qualified_pairs(qualification) is not None:
        if "split_key" not in inner.columns:
            raise ValueError(
                "Inner-results table must contain split_key when qualification filtering is enabled."
            )
        qualified_ids = _qualified_config_ids_for_splits(
            qualification, set(inner["split_key"].astype(str).unique())
        )
        frame = frame[frame["config_id"].isin(qualified_ids or set())]
    if "ok" in frame.columns:
        ok = pd.to_numeric(frame["ok"], errors="coerce").fillna(0).astype(int)
        frame = frame[ok.eq(1)]
    frame = frame[np.isfinite(frame[metric].to_numpy(dtype=float))]
    expected_keys = set(inner["inner_key"].astype(str).unique())
    rows: list[dict[str, Any]] = []
    for config_id, group in frame.groupby("config_id", sort=True):
        group = group.drop_duplicates("inner_key", keep="last")
        if set(group["inner_key"].astype(str)) != expected_keys:
            continue
        score, spread = _inner_score(group, metric)
        rows.append(
            {
                "config_id": str(config_id),
                "inner_score": score,
                "inner_score_std": spread,
                "n_inner_folds": len(group),
            }
        )
    if not rows:
        return {}
    ranked = pd.DataFrame(rows).sort_values(
        ["inner_score", "config_id"],
        ascending=[metric_is_loss(metric), True],
        kind="mergesort",
    )
    best = ranked.iloc[0].to_dict()
    if (
        getattr(plan, "mpma_b_selection", "legacy") == "consensus_medoid7"
        and metric == "log_loss"
    ):
        if inner_predictions is None:
            raise ValueError(
                "Consensus-medoid selection requires inner-OOF predictions"
            )
        chosen = consensus_medoid(
            inner_predictions, ranked["config_id"].astype(str).tolist()
        )
        best = ranked[ranked["config_id"].astype(str).eq(chosen)].iloc[0].to_dict()
    meta = _config_metadata(configs).get(str(best["config_id"]), {})
    out = {
        "config_id": str(best["config_id"]),
        "selection_basis": "all_inner_validation_for_final_refit",
        "selection_metric": str(metric),
        "inner_score": float(best["inner_score"]),
        "inner_score_std": float(best["inner_score_std"]),
        "n_inner_folds": int(best["n_inner_folds"]),
    }
    for key in (
        "mpdr_id",
        "count_transformation",
        "resolution",
        "levels",
        "learner",
    ):
        if key in meta:
            out[key] = meta[key]
    if getattr(
        plan, "mpma_b_softening", "none"
    ) == "discrimination_oof" and metric in set(CLASSIFICATION_METRIC_COLUMNS) - {
        "log_loss",
        "brier",
        "subject_macro_log_loss",
        "cohort_macro_log_loss",
    }:
        if inner_predictions is None:
            raise ValueError("OOF probability softening requires inner predictions")
        if any(
            str(column).startswith("proba_") for column in inner_predictions.columns
        ):
            out["probability_softening_alpha"] = choose_softening(
                inner_predictions, str(best["config_id"])
            )
    if getattr(plan, "mpma_b_selection", "legacy") != "legacy":
        out["mpma_b_selection_strategy"] = str(plan.mpma_b_selection)
    return out


def selected_mpma_b_outer_predictions(
    selection: pd.DataFrame,
    outer_predictions: pd.DataFrame,
) -> pd.DataFrame:
    if selection is None or selection.empty:
        return pd.DataFrame()
    required_selection = {"outer_split_key", "config_id"}
    required_predictions = {"config_id", "sample_id", "y_true", "y_pred"}
    if not required_selection.issubset(selection.columns):
        raise ValueError("Selection table must contain outer_split_key and config_id.")
    if not required_predictions.issubset(outer_predictions.columns):
        raise ValueError(
            "Outer-predictions table is missing required prediction columns."
        )
    pred = outer_predictions.copy()
    if "outer_split_key" not in pred.columns:
        if "split_key" not in pred.columns:
            raise ValueError(
                "Outer-predictions table must contain outer_split_key or split_key."
            )
        pred["outer_split_key"] = pred["split_key"]
    pred["outer_split_key"] = pred["outer_split_key"].astype(str)
    pred["config_id"] = pred["config_id"].astype(str)
    sel = selection.copy()
    sel["outer_split_key"] = sel["outer_split_key"].astype(str)
    sel["config_id"] = sel["config_id"].astype(str)
    if sel.duplicated("outer_split_key").any():
        raise ValueError(
            "MPMA-B selection must contain exactly one selected config per outer split."
        )
    key_cols = ["outer_split_key", "config_id"]
    keep = [
        c
        for c in (
            "outer_split_key",
            "config_id",
            "selection_metric",
            "inner_score",
            "inner_score_std",
            "n_inner_folds",
            "probability_softening_alpha",
        )
        if c in sel.columns
    ]
    out = pred.merge(sel[keep], on=key_cols, how="inner", validate="many_to_one")
    if "probability_softening_alpha" in out.columns:
        pcols = [
            str(column) for column in out.columns if str(column).startswith("proba_")
        ]
        if pcols:
            for alpha, indices in out.groupby(
                "probability_softening_alpha", dropna=False
            ).groups.items():
                if pd.notna(alpha) and float(alpha) > 0.0:
                    out.loc[indices, pcols] = soften_probabilities(
                        out.loc[indices, pcols].to_numpy(dtype=float), float(alpha)
                    )
                    if len(pcols) == 2 and "y_proba_pos" in out.columns:
                        out.loc[indices, "y_proba_pos"] = out.loc[
                            indices, pcols[1]
                        ].to_numpy(dtype=float)
    expected_splits = set(sel["outer_split_key"].astype(str))
    observed_splits = set(out["outer_split_key"].astype(str))
    missing_splits = sorted(expected_splits - observed_splits)
    if missing_splits:
        raise ValueError(
            f"Selected MPMA-B outer predictions are missing for outer split(s): {missing_splits}"
        )
    if "sample_index" in out.columns:
        out = out.sort_values(["outer_split_key", "sample_index"], kind="mergesort")
    else:
        out = out.sort_values(["outer_split_key", "sample_id"], kind="mergesort")
    return out.reset_index(drop=True)


def mpma_b_fold_metrics(selected_predictions: pd.DataFrame) -> pd.DataFrame:
    if selected_predictions is None or selected_predictions.empty:
        return pd.DataFrame()
    pcols = [c for c in selected_predictions.columns if c.startswith("proba_")]
    rows: list[dict[str, Any]] = []
    for outer_split_key, group in selected_predictions.groupby(
        "outer_split_key", sort=True
    ):
        config_ids = group["config_id"].astype(str).unique()
        if len(config_ids) != 1:
            raise ValueError(
                "Each outer split must contain predictions from exactly one selected MPMA-B config."
            )
        if pcols:
            y_true = (
                pd.to_numeric(group["y_true"], errors="raise").astype(int).to_numpy()
            )
            y_pred = (
                pd.to_numeric(group["y_pred"], errors="raise").astype(int).to_numpy()
            )
            proba = (
                group[pcols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
            )
            classes = np.arange(len(pcols), dtype=int)
            metrics = compute_metrics(y_true, y_pred, proba, classes)
            task = "classification"
        else:
            y_true = pd.to_numeric(group["y_true"], errors="raise").to_numpy(
                dtype=float
            )
            y_pred = pd.to_numeric(group["y_pred"], errors="raise").to_numpy(
                dtype=float
            )
            metrics = compute_regression_metrics(y_true, y_pred)
            task = "regression"
        rows.append(
            {
                "outer_split_key": str(outer_split_key),
                "config_id": str(config_ids[0]),
                "task": task,
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def summarize_mpma_b_strategy(fold_metrics: pd.DataFrame) -> dict[str, Any]:
    if fold_metrics is None or fold_metrics.empty:
        return {}
    out: dict[str, Any] = {
        "Strategy": "MPMA-B",
        "selection_basis": "outer_fold_inner_validation",
        "n_outer_folds": len(fold_metrics),
    }
    metric_cols = [
        c
        for c in fold_metrics.columns
        if c not in {"outer_split_key", "config_id"}
        and pd.api.types.is_numeric_dtype(fold_metrics[c])
    ]
    for metric in metric_cols:
        vals = (
            pd.to_numeric(fold_metrics[metric], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        if vals.empty:
            continue
        out[f"outer_{metric}_mean"] = float(vals.mean())
        out[f"outer_{metric}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        out[f"outer_{metric}_count"] = len(vals)
    return out


def write_mpma_b_selection_outputs(
    root: Path | str,
    metric: str,
    plan: Any | None = None,
    base_selection: Any | None = None,
) -> dict[str, Path]:
    root = Path(root)
    metric = canonical_metric_name(metric)
    inner_path = root / "inner_results" / "inner_results.parquet"
    outer_pred_path = root / "predictions" / "outer_predictions.parquet"
    configs_path = root / "configs.parquet"
    if (
        not table_exists(inner_path)
        or not table_exists(outer_pred_path)
        or not table_exists(configs_path)
    ):
        return {}
    cooperative_store.report_phase("Loading inner-fold evaluation metrics")
    inner = read_table(inner_path)
    required_columns = {
        "split_key",
        "inner_key",
        "config_id",
        *(base_selection.metrics if base_selection is not None else (metric,)),
    }
    if base_selection is not None and base_selection.strategy in {
        "pareto_auroc_logloss_ideal",
        "pareto_best_inner_ideal",
    }:
        required_columns.add("log_loss")
    if base_selection is not None and base_selection.strategy in {
        "pareto_auroc_mcc_ideal",
        "pareto_best_inner_ideal",
    }:
        required_columns.add("MCC")
    if inner.empty or not required_columns.issubset(inner.columns):
        return {}
    use_oof = (
        getattr(plan, "mpma_b_selection", "legacy") == "consensus_medoid7"
        or getattr(plan, "mpma_b_softening", "none") == "discrimination_oof"
    )
    inner_predictions = (
        read_table(root / "inner_predictions" / "inner_predictions.parquet")
        if use_oof
        else None
    )
    cooperative_store.report_phase("Loading outer-fold predictions")
    outer_predictions = read_table(outer_pred_path)
    cooperative_store.report_phase("Loading configuration metadata")
    configs = read_table(configs_path)
    qualification_path = root / "tables" / "qualification_gate.parquet"
    qualification = (
        read_table(qualification_path) if table_exists(qualification_path) else None
    )
    cooperative_store.report_phase("Selecting MPMA-B across outer CV folds")
    selection = select_mpma_b_by_outer_fold(
        inner,
        configs,
        metric,
        plan=plan,
        qualification=qualification,
        inner_predictions=inner_predictions,
        base_selection=base_selection,
    )
    selected_predictions = selected_mpma_b_outer_predictions(
        selection, outer_predictions
    )
    fold_metrics = mpma_b_fold_metrics(selected_predictions)
    summary = summarize_mpma_b_strategy(fold_metrics)
    cooperative_store.report_phase("Selecting the final MPMA-B candidate")
    final_candidate = select_final_mpma_candidate(
        inner,
        configs,
        metric,
        plan=plan,
        qualification=qualification,
        inner_predictions=inner_predictions,
        base_selection=base_selection,
    )
    tables_dir = root / "tables"
    predictions_dir = root / "predictions"
    results_dir = root / "results"
    tables_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    selection_path = tables_dir / "mpma_b_outer_selection.parquet"
    prediction_path = predictions_dir / "mpma_b_outer_predictions.parquet"
    fold_metrics_path = results_dir / "mpma_b_outer_results.parquet"
    summary_path = tables_dir / "mpma_b_strategy_summary.json"
    final_path = tables_dir / "mpma_b_final_candidate.json"
    cooperative_store.report_phase("Publishing MPMA-B selection artifacts")
    write_table(selection_path, selection)
    write_table(prediction_path, selected_predictions)
    write_table(fold_metrics_path, fold_metrics)
    dump_json_standard(summary, summary_path)
    dump_json_standard(final_candidate, final_path)
    ranking_path = tables_dir / "mpma_b_base_selection_rankings.parquet"
    if base_selection is not None:
        rankings = _base_selection_scores(
            inner, configs, base_selection, by_outer=False
        )
        if not rankings.empty:
            rankings = _rank_base_selection(rankings, base_selection).reset_index(
                drop=True
            )
            rankings.insert(0, "rank", np.arange(1, len(rankings) + 1))
            write_table(ranking_path, rankings)
    return {
        "mpma_b_selection": selection_path,
        "mpma_b_predictions": prediction_path,
        "mpma_b_outer_results": fold_metrics_path,
        "mpma_b_summary": summary_path,
        "mpma_b_final_candidate": final_path,
        **(
            {"mpma_b_base_selection_rankings": ranking_path}
            if base_selection is not None and table_exists(ranking_path)
            else {}
        ),
    }
