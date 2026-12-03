from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from mllabiome import mll


DATA_DIR = Path("/Users/agata/released/mllabiome/examples/benchmark-multimodal-IBS/data/IBS_multimodal")
EXPERIMENT_DIR = Path("/Users/agata/released/mllabiome/examples/benchmark-multimodal-IBS/runs/IBS-multimodal-numeric-5repeats")


SAMPLES = mll.Samples(
    path=DATA_DIR / "IBS_metadata.tsv",
    sample_id_col="sampleId",
    target_col="group",
    task="classification",
    class_labels=("0", "1"),
    positive_class=1,
    subject_id_col="subject_id",
    group_col="subject_id",
)

MICROBIOTA = mll.Modality(
    "microbiota",
    path=DATA_DIR / "IBS_profiles_counts.tsv",
    format="matrix_tsv",
    primary=True,
)

BRAIN_PATH = DATA_DIR / "IBS_brain_features.tsv"
BRAIN_FEATURES = tuple(
    name for name in pd.read_csv(BRAIN_PATH, sep="\t", nrows=0).columns
    if name != "sampleId" and not name.endswith("__duplicate_2")
)
BRAIN = mll.Modality(
    "brain",
    path=BRAIN_PATH,
    format="table",
    sample_id_col="sampleId",
    feature_cols=BRAIN_FEATURES,
)

DEMOGRAPHICS_PHYSIOLOGY = mll.Modality(
    "demographics_physiology",
    path=DATA_DIR / "IBS_metadata.tsv",
    format="table",
    sample_id_col="sampleId",
    feature_cols=(
        "Age",
        "Sex",
        "OATTSum",
    ),
)

RESOLUTIONS = (
    ("species", ("species",)),
)

TRANSFORMATIONS = {
    "microbiota": (
        # mll.Transformation("identity"),
        # mll.Transformation("prev_weighted", composition_scope="rank-wise"),
        mll.Transformation("presence_absence"),
    ),
    "brain": (
        mll.Transformation("standardize"),
    ),
    # "demographics_physiology": (
    #     mll.Transformation("standardize"),
    # ),
}

MODELS = (
    (
        "Baseline_RF_balanced",
        RandomForestClassifier(
            n_estimators=1000,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=8,
        ),
    ),
)

INTEGRATIONS = (
    mll.Integration("unimodal"),
    mll.Integration("early_concat", max_modalities=2),
    mll.Integration("intermediate_modality_pca", n_components=(8, 16), max_modalities=2),
    mll.Integration("intermediate_joint_pca", n_components=(8, 16), max_modalities=2),
    mll.Integration("intermediate_mfa", n_components=(8, 16), max_modalities=2),
    mll.Integration("intermediate_mkl", n_components=(4, 8, 16, 32), max_modalities=2),
    mll.Integration("intermediate_mkl", n_components=(8, 16), kernels={"microbiota": "jaccard", "brain": "rbf"}, max_modalities=2),
    mll.Integration("intermediate_mkl", n_components=(8, 16), kernels={"microbiota": "jaccard", "brain": "rbf"}, kernel_interactions=True, max_modalities=2),
    mll.Integration("intermediate_mkl", n_components=(8, 16), mkl_backend="mklpy", kernels={"microbiota": "jaccard", "brain": "rbf"}, max_modalities=2),
    mll.Integration("intermediate_snf_inductive", n_components=(8, 16), max_modalities=2),
    # mll.Integration("intermediate_snf_inductive", n_components=(8, 16), distances={"microbiota": "jaccard", "brain": "euclidean"}, max_modalities=2),
    # mll.Integration("intermediate_mkl", n_components=(8, 16), min_modalities=1, max_modalities=1, modality_sets=(("microbiota",),), kernels={"microbiota": "jaccard"}),
    # mll.Integration("intermediate_snf_inductive", n_components=(8, 16), min_modalities=1, max_modalities=1, modality_sets=(("microbiota",),), distances={"microbiota": "jaccard"}),
    # mll.Integration("intermediate_block_pls", n_components=(2, 4, 8), max_modalities=2),
    # mll.Integration("intermediate_sparse_cross_covariance", n_components=(2, 4, 8), sparsity=0.25, max_modalities=2),
    # mll.Integration("intermediate_mofa", n_components=(4, 8), mofa_max_iter=500, max_modalities=2),
    # mll.Integration("intermediate_rcca", n_components=(2, 4, 8), regularization=0.1, max_modalities=2),
    # mll.Integration("intermediate_sparse_cca", n_components=(2, 4), cca_l1_bound=0.5, max_modalities=2),
    mll.Integration("intermediate_gcca", n_components=(2, 4), regularization=0.1, max_modalities=2),
    # mll.Integration("intermediate_mcca", n_components=(2, 4), regularization=0.1, max_modalities=2),
    # mll.Integration("intermediate_kernel_cca", n_components=(2, 4), regularization=0.1, max_modalities=2),
    # mll.Integration("intermediate_diablo", n_components=(2, 4), keep_features={"microbiota": 10, "brain": 10}, design_strength=0.5, max_modalities=2),
    # mll.Integration("intermediate_o2pls", n_components=(2, 4), orthogonal_components=1, component_scope="joint_and_individual", max_modalities=2),
    mll.Integration("intermediate_mkl", n_components=(8, 16), min_modalities=1, max_modalities=1, modality_sets=(("brain",),)),
    # mll.Integration("intermediate_snf_inductive", n_components=(8, 16), min_modalities=1, max_modalities=1, modality_sets=(("brain",),)),
    # mll.Integration("late_mean_proba", max_modalities=2),
    # mll.Integration("late_weighted_mean_proba", max_modalities=2),
    # mll.Integration("late_super_learner", max_modalities=2),
    # mll.Integration("late_logistic_stacking", max_modalities=2),
    # mll.Integration("late_logit_mean", max_modalities=2),
    mll.Integration("early_concat", min_modalities=3, max_modalities=3),
    # mll.Integration("intermediate_modality_pca", n_components=(4, 8, 16), min_modalities=3, max_modalities=3),
    # mll.Integration("intermediate_joint_pca", n_components=(8, 16), min_modalities=3, max_modalities=3),
    # mll.Integration("intermediate_mfa", n_components=(8, 16), min_modalities=3, max_modalities=3),
    # mll.Integration("intermediate_mkl", n_components=(4, 8, 16, 32), min_modalities=3, max_modalities=3),
    # mll.Integration("intermediate_mkl", n_components=(8, 16), kernels={"microbiota": "jaccard", "brain": "rbf", "demographics_physiology": "rbf"}, min_modalities=3, max_modalities=3),
    # mll.Integration("intermediate_mkl", n_components=(8, 16), kernels={"microbiota": "jaccard", "brain": "rbf", "demographics_physiology": "rbf"}, kernel_interactions=True, min_modalities=3, max_modalities=3),
    # mll.Integration("intermediate_mkl", n_components=(8, 16), mkl_backend="mklpy", kernels={"microbiota": "jaccard", "brain": "rbf", "demographics_physiology": "rbf"}, min_modalities=3, max_modalities=3),
    # mll.Integration("intermediate_snf_inductive", n_components=(8, 16), min_modalities=3, max_modalities=3),
    # mll.Integration("intermediate_snf_inductive", n_components=(8, 16), distances={"microbiota": "jaccard", "brain": "euclidean", "demographics_physiology": "euclidean"}, min_modalities=3, max_modalities=3),
    # mll.Integration("intermediate_block_pls", n_components=(2, 4, 8), min_modalities=3, max_modalities=3),
    # mll.Integration("intermediate_mofa", n_components=(4, 8), mofa_max_iter=500, min_modalities=3, max_modalities=3),
    # mll.Integration("intermediate_gcca", n_components=(2, 4), regularization=0.1, min_modalities=3, max_modalities=3),
    # mll.Integration("intermediate_mcca", n_components=(2, 4), regularization=0.1, min_modalities=3, max_modalities=3),
    # mll.Integration("intermediate_diablo", n_components=(2, 4), keep_features={"microbiota": 10, "brain": 10, "demographics_physiology": 3}, design_strength=0.5, min_modalities=3, max_modalities=3),
    # mll.Integration("intermediate_mkl", n_components=(8, 16), kernels={"microbiota": "jaccard", "demographics_physiology": "rbf"}, modality_sets=(("microbiota", "demographics_physiology"),), max_modalities=2),
    # mll.Integration("intermediate_mkl", n_components=(8, 16), kernels={"microbiota": "jaccard", "demographics_physiology": "rbf"}, kernel_interactions=True, modality_sets=(("microbiota", "demographics_physiology"),), max_modalities=2),
    # mll.Integration("intermediate_mkl", n_components=(8, 16), mkl_backend="mklpy", kernels={"microbiota": "jaccard", "demographics_physiology": "rbf"}, modality_sets=(("microbiota", "demographics_physiology"),), max_modalities=2),
    # mll.Integration("intermediate_snf_inductive", n_components=(8, 16), distances={"microbiota": "jaccard", "demographics_physiology": "euclidean"}, modality_sets=(("microbiota", "demographics_physiology"),), max_modalities=2),
    # mll.Integration("intermediate_diablo", n_components=(2, 4), keep_features={"microbiota": 10, "demographics_physiology": 3}, design_strength=0.5, modality_sets=(("microbiota", "demographics_physiology"),), max_modalities=2),
    # mll.Integration("intermediate_diablo", n_components=(2, 4), keep_features={"brain": 10, "demographics_physiology": 3}, design_strength=0.5, modality_sets=(("brain", "demographics_physiology"),), max_modalities=2),
    # mll.Integration("intermediate_mkl", n_components=(8, 16), min_modalities=1, max_modalities=1, modality_sets=(("demographics_physiology",),)),
    # mll.Integration("intermediate_snf_inductive", n_components=(8, 16), min_modalities=1, max_modalities=1, modality_sets=(("demographics_physiology",),)),
    # mll.Integration("late_mean_proba", min_modalities=3, max_modalities=3),
    # mll.Integration("late_weighted_mean_proba", min_modalities=3, max_modalities=3),
    # mll.Integration("late_super_learner", min_modalities=3, max_modalities=3),
    # mll.Integration("late_logistic_stacking", min_modalities=3, max_modalities=3),
    # mll.Integration("late_logit_mean", min_modalities=3, max_modalities=3),
)


BASE_SELECTION = mll.BaseSelection(
    metrics={"AUROC": 1.0},
    normalization="none",
)

EVALUATION = mll.Evaluation(
    protocol="repeated_nested_cv",
    outer_folds=5,
    inner_folds=3,
    repeats=5,
    optimize_metric="AUROC",
    random_state=42,
    n_jobs=1,
)

EXPLAINABILITY = mll.Explainability(
    targets=("mpma_b",),
    classes=(1,),
    profile="standard",
    top_k=30,
    methods=(
        mll.SHAP(),
        mll.Permutation(),
        mll.ALE(),
        mll.LIME(),
        mll.ALEInteractions(top_k=20, bins="auto"),
    ),
)

SWEEP = mll.Sweep(
    data=None,
    samples=SAMPLES,
    modalities=(MICROBIOTA, BRAIN, DEMOGRAPHICS_PHYSIOLOGY),
    experiment_dir=EXPERIMENT_DIR,
    title="IBS multimodal classification",
    representations={"microbiota": RESOLUTIONS},
    transformations=TRANSFORMATIONS,
    learners=MODELS,
    integrations=INTEGRATIONS,
    base_selection=BASE_SELECTION,
    evaluation=EVALUATION,
    ensemble=mll.Ensemble(include_model_ensembles=False, optimize_metric="AUROC"),
    explainability=EXPLAINABILITY,
)

if __name__ == "__main__":
    from mllabiome.pipeline import run_stage

    run_stage(SWEEP, "evaluate")
    run_stage(SWEEP, "ensemble")
