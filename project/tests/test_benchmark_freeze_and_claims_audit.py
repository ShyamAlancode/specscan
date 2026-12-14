#!/usr/bin/env python3
"""
CFRD Task 10: Test Suite for Benchmark Freeze and Research Claims Audit
========================================================================
Tests the invariants, sensitivity calculations, claims matrix integrity,
and physical validation protocol compliance established in Task 10:
  1. Dataset SHA256 integrity check.
  2. Non-Cox cohort filtering extracts exactly 64 fruits across the 4 non-Cox cultivars.
  3. Clean non-Cox pipeline isolation (no Cox data in training or testing).
  4. Naive training-mean baseline mathematical correctness.
  5. Claims audit matrix contains all 6 required scientific claims with valid statuses.
  6. Permitted manuscript wording is non-empty and contains required qualifiers.
  7. Physical validation protocol contains all pre-registered specifications.
  8. Frozen benchmark values match their source definitions.
"""

import importlib.util
import json
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "21_benchmark_freeze_and_research_claims_audit.py"

spec = importlib.util.spec_from_file_location("claims_audit", SCRIPT_PATH)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

compute_metrics = mod.compute_metrics
apply_snv = mod.apply_snv
EXPECTED_DATASET_SHA256 = mod.EXPECTED_DATASET_SHA256


# ---------------------------------------------------------------------------
# FIXTURES
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def synthetic_5cultivar_dataset():
    """Generates a synthetic dataset with the 5 CFRD cultivars and known apple counts."""
    rng = np.random.default_rng(42)
    cultivar_specs = {
        "Braeburn": 15,
        "Cox's Orange Pippin": 45,
        "Fuji": 18,
        "Gala": 18,
        "Golden Delicious": 13,
    }
    rows = []
    apple_counter = 1
    for cult, count in cultivar_specs.items():
        for _ in range(count):
            aid = f"APP_{apple_counter:04d}"
            brix = float(rng.uniform(10.5, 14.5))
            for scan_i in range(3):
                row = {
                    "apple_id": aid,
                    "cultivar": cult,
                    "brix": brix,
                    "scan_num": scan_i,
                }
                for ch in range(18):
                    row[f"as7265x_{ch:02d}"] = float(rng.uniform(200, 2000))
                rows.append(row)
            apple_counter += 1
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# TEST 1: Dataset SHA256 Constant
# ---------------------------------------------------------------------------

def test_expected_sha256_format():
    """Dataset SHA256 must match the approved hash constant."""
    assert EXPECTED_DATASET_SHA256 == "cefb3d8c5820111d0c9a601d824e6a15d89f171bee44b20e12ad8297c3a2155c"
    assert len(EXPECTED_DATASET_SHA256) == 64


# ---------------------------------------------------------------------------
# TEST 2: Non-Cox Filtering Logic
# ---------------------------------------------------------------------------

def test_non_cox_filtering_fruit_count(synthetic_5cultivar_dataset):
    """Excluding Cox's Orange Pippin from the 109 apples must leave exactly 64 apples."""
    df = synthetic_5cultivar_dataset
    assert df["apple_id"].nunique() == 109

    non_cox = df[df["cultivar"] != "Cox's Orange Pippin"]
    assert non_cox["apple_id"].nunique() == 64
    assert set(non_cox["cultivar"].unique()) == {"Braeburn", "Fuji", "Gala", "Golden Delicious"}


def test_non_cox_filtering_per_cultivar_counts(synthetic_5cultivar_dataset):
    """Non-Cox cultivars must match known fruit numbers: Braeburn=15, Fuji=18, Gala=18, GD=13."""
    df = synthetic_5cultivar_dataset
    non_cox = df[df["cultivar"] != "Cox's Orange Pippin"]
    counts = non_cox.groupby("cultivar")["apple_id"].nunique().to_dict()
    assert counts == {"Braeburn": 15, "Fuji": 18, "Gala": 18, "Golden Delicious": 13}


# ---------------------------------------------------------------------------
# TEST 3: Metric Calculation Correctness
# ---------------------------------------------------------------------------

def test_compute_metrics_basic():
    """Verify compute_metrics calculates RMSE, MAE, Bias, and R2 accurately."""
    y_true = np.array([10.0, 12.0, 14.0, 16.0])
    y_pred = np.array([11.0, 12.0, 13.0, 17.0])
    # residuals: [1.0, 0.0, -1.0, 1.0] -> sq: [1, 0, 1, 1] -> mean sq: 3/4 = 0.75 -> rmse = sqrt(0.75)
    m = compute_metrics(y_true, y_pred)
    assert abs(m["rmse"] - np.sqrt(0.75)) < 1e-9
    assert abs(m["mae"] - 0.75) < 1e-9
    assert abs(m["bias"] - 0.25) < 1e-9
    assert m["n_fruits"] == 4
    assert not np.isnan(m["r2"])


def test_compute_metrics_perfect_predictions():
    """Perfect predictions must give RMSE=0, MAE=0, Bias=0, R2=1.0."""
    y = np.array([11.0, 12.5, 13.0, 14.2])
    m = compute_metrics(y, y)
    assert m["rmse"] == 0.0
    assert m["mae"] == 0.0
    assert m["bias"] == 0.0
    assert abs(m["r2"] - 1.0) < 1e-9


# ---------------------------------------------------------------------------
# TEST 4: Naive Baseline Mathematics
# ---------------------------------------------------------------------------

def test_naive_mean_baseline_r2_is_zero():
    """Predicting the exact mean of the evaluation cohort must yield R2 == 0.0 by definition."""
    y = np.array([11.0, 12.0, 13.0, 14.0, 15.0])
    naive_pred = np.full_like(y, np.mean(y))
    m = compute_metrics(y, naive_pred)
    assert abs(m["r2"] - 0.0) < 1e-9
    assert abs(m["bias"] - 0.0) < 1e-9


# ---------------------------------------------------------------------------
# TEST 5: Clean Non-Cox Retraining Pipeline Runs and Isolates
# ---------------------------------------------------------------------------

def test_run_clean_non_cox_experiment_isolated(synthetic_5cultivar_dataset):
    """Clean non-Cox retraining must only involve the 64 non-Cox apples."""
    res = mod.run_clean_non_cox_experiment(synthetic_5cultivar_dataset, seed=42, n_splits=3)
    assert res["n_apples"] == 64
    assert "Cox's Orange Pippin" not in res["cultivars"]
    assert len(res["cultivars"]) == 4
    assert res["model_18ch_retrained"]["rmse"] > 0
    assert res["model_12ch_retrained"]["rmse"] > 0
    assert res["naive_training_mean_baseline"]["rmse"] > 0


# ---------------------------------------------------------------------------
# TEST 6: Claims Audit Matrix Invariants
# ---------------------------------------------------------------------------

def test_claims_matrix_coverage_and_structure():
    """Audit matrix must contain all required topics and strict status classifications."""
    # Run a lightweight main() or inspect report JSON
    latest_jsons = sorted((PROJECT_ROOT / "reports" / "tables").glob("benchmark_freeze_and_claims_audit_*.json"))
    if not latest_jsons:
        pytest.skip("No Task 10 audit JSON generated yet; will test after script execution.")

    data = json.loads(latest_jsons[-1].read_text(encoding="utf-8"))
    claims = data["research_claims_audit"]

    required_topics = [
        "Simulated pure-spectral Brix prediction",
        "Cultivar-informed model improvement",
        "Few-shot cultivar calibration benefit",
        "Zero-shot cross-cultivar generalization",
        "Real AS7265x hardware performance",
        "Pesticide residue detection",
    ]

    found_topics = [c["topic"] for c in claims]
    for req in required_topics:
        assert req in found_topics, f"Required topic '{req}' missing from claims audit matrix."

    valid_statuses = [
        "Supported (Simulated Digital Twin)",
        "Exploratory (Unproven Improvement)",
        "Unsupported (Cultivar-Dependent / Inconclusive)",
        "Unsupported (Zero-shot transfer fails)",
        "Requires Physical Validation (Zero Hardware Data)",
        "Unsupported (No Experimental Data)",
    ]

    for c in claims:
        assert c["status"] in valid_statuses, f"Claim {c['id']} has invalid status '{c['status']}'"
        assert len(c["permitted_manuscript_wording"]) > 20, f"Claim {c['id']} missing permitted wording"
        assert len(c["next_evidence_needed"]) > 10, f"Claim {c['id']} missing next evidence needed"


def test_claims_matrix_pesticide_and_hardware_unsupported():
    """Pesticide detection and physical hardware claims must NEVER be marked Supported."""
    latest_jsons = sorted((PROJECT_ROOT / "reports" / "tables").glob("benchmark_freeze_and_claims_audit_*.json"))
    if not latest_jsons:
        pytest.skip("No Task 10 audit JSON generated yet.")

    data = json.loads(latest_jsons[-1].read_text(encoding="utf-8"))
    claims = {c["id"]: c for c in data["research_claims_audit"]}

    # CLAIM-05: Real hardware
    assert "Requires Physical Validation" in claims["CLAIM-05"]["status"]
    # CLAIM-06: Pesticide detection
    assert "Unsupported" in claims["CLAIM-06"]["status"]


# ---------------------------------------------------------------------------
# TEST 7: Physical Validation Protocol Textual Audit
# ---------------------------------------------------------------------------

def test_physical_validation_protocol_adherence():
    """Verify PHYSICAL_BRIX_VALIDATION_PROTOCOL.md meets all scientific integrity standards."""
    proto_file = PROJECT_ROOT / "docs" / "PHYSICAL_BRIX_VALIDATION_PROTOCOL.md"
    assert proto_file.exists()
    content = proto_file.read_text(encoding="utf-8")

    # 1. Five cultivars without ambiguity
    assert "Cox's Orange Pippin" in content
    assert "Gala" in content
    assert "Fuji" in content
    assert "Golden Delicious" in content
    assert "Braeburn" in content
    assert "Cox/Granny Smith" not in content, "Ambiguous cultivar string 'Cox/Granny Smith' must not appear"

    # 2. Pilot 50-apple 30/20 split
    assert "30 apples allocated to Model Development" in content
    assert "20 apples locked as Held-Out Evaluation set" in content

    # 3. Naive baseline is training-only mean
    assert "training-cohort mean" in content

    # 4. Prospective engineering target
    assert "Prospective Engineering Target" in content

    # 5. Weak conclusions note
    assert "weak cultivar-specific conclusions" in content or "preliminary pilot evaluation" in content


# ---------------------------------------------------------------------------
# TEST 8: Frozen Benchmark Definitions Consistency
# ---------------------------------------------------------------------------

def test_frozen_benchmarks_match_prior_reports():
    """Verify Task 7 and Task 9B frozen benchmarks match approved historical numbers."""
    latest_jsons = sorted((PROJECT_ROOT / "reports" / "tables").glob("benchmark_freeze_and_claims_audit_*.json"))
    if not latest_jsons:
        pytest.skip("No Task 10 audit JSON generated yet.")

    data = json.loads(latest_jsons[-1].read_text(encoding="utf-8"))
    frozen = data["frozen_benchmark_records"]

    # Task 7 candidate (FEAT-01)
    t7 = frozen["task_7_pure_spectral_candidate"]
    assert abs(t7["rmse"] - 0.935) < 0.005, f"Expected RMSE ~0.935, got {t7['rmse']}"
    assert abs(t7["r2"] - 0.5745) < 0.005, f"Expected R2 ~0.5745, got {t7['r2']}"

    # Task 9B reference (S1)
    s1 = frozen["task_9b_calibration_reference"]
    assert abs(s1["rmse"] - 0.953) < 0.005, f"Expected RMSE ~0.953, got {s1['rmse']}"
    assert abs(s1["r2"] - 0.5580) < 0.005, f"Expected R2 ~0.5580, got {s1['r2']}"

    # Task 9B cultivar-informed (S2)
    s2 = frozen["task_9b_cultivar_informed"]
    assert abs(s2["rmse"] - 0.933) < 0.005, f"Expected RMSE ~0.933, got {s2['rmse']}"
    assert abs(s2["r2"] - 0.5768) < 0.005, f"Expected R2 ~0.5768, got {s2['r2']}"
    # CI spans zero
    assert s2["delta_rmse_ci95_vs_s1"][0] <= 0.0 <= s2["delta_rmse_ci95_vs_s1"][1]
    assert s2["statistically_significant_improvement"] is False


# ---------------------------------------------------------------------------
# TEST 9: Task 10A Baseline Comparison Invariants
# ---------------------------------------------------------------------------

def test_cox_excluded_baseline_comparison_metrics_integrity():
    """Verify that on the 64 non-Cox apples, models do NOT beat the valid prospective baselines."""
    latest_jsons = sorted((PROJECT_ROOT / "reports" / "tables").glob("benchmark_freeze_and_claims_audit_*.json"))
    if not latest_jsons:
        pytest.skip("No Task 10 audit JSON generated yet.")

    data = json.loads(latest_jsons[-1].read_text(encoding="utf-8"))
    cox_analysis = data["cox_excluded_sensitivity_analysis"]
    post_hoc = cox_analysis["post_hoc_oof_evaluations"]

    # 1. Valid prospective baseline: fold-training mean
    fold_base_rmse = post_hoc["baselines_on_non_cox"]["fold_training_mean_baseline"]["rmse"]
    assert 0.960 <= fold_base_rmse <= 0.970, f"Expected fold-training baseline RMSE ~0.965, got {fold_base_rmse}"

    # Verify post-hoc model RMSEs are NOT lower than fold-training mean baseline
    for mod_key in ["task_7_feat01_k12", "task_9b_s1_global", "task_9b_s2_cultivar_informed"]:
        nc_rmse = post_hoc[mod_key]["non_cox_cohort"]["rmse"]
        assert nc_rmse >= fold_base_rmse - 0.005, \
            f"{mod_key} RMSE ({nc_rmse:.4f}) unexpectedly substantially beats fold training baseline ({fold_base_rmse:.4f})"

    # 2. Clean retrained models vs clean training-only baseline
    clean_pipe = cox_analysis["clean_retrained_non_cox_pipeline"]
    clean_base_rmse = clean_pipe["naive_training_mean_baseline"]["rmse"]
    assert 0.955 <= clean_base_rmse <= 0.975, f"Expected clean baseline RMSE ~0.964, got {clean_base_rmse}"

    assert clean_pipe["model_18ch_retrained"]["rmse"] >= clean_base_rmse, \
        "Retrained 18ch model cannot be claimed to beat clean training baseline"
    assert clean_pipe["model_12ch_retrained"]["rmse"] >= clean_base_rmse, \
        "Retrained 12ch model cannot be claimed to beat clean training baseline"


# ---------------------------------------------------------------------------
# TEST 10: Task 10A Textual Audit — Guard Against False Superiority Claims
# ---------------------------------------------------------------------------

def test_report_text_guards_against_false_superiority_claims():
    """Verify Markdown report does not claim non-Cox models beat naive baseline and labels oracle properly."""
    latest_mds = sorted((PROJECT_ROOT / "reports" / "tables").glob("benchmark_freeze_and_claims_audit_*.md"))
    if not latest_mds:
        pytest.skip("No Task 10 audit Markdown generated yet.")

    md_text = latest_mds[-1].read_text(encoding="utf-8")

    # Guard 1: Must NOT claim models outperform naive mean on non-Cox cohort
    assert "outperforming the naive cohort mean baseline" not in md_text, \
        "Report contains false claim that models outperform naive cohort mean baseline"
    assert "substantially lower than naive mean baselines" not in md_text, \
        "Report contains false claim that models are substantially lower than naive baselines"

    # Guard 2: Must explicitly state models do NOT demonstrate an advantage
    assert "available evidence does not demonstrate an advantage over the training-mean predictor" in md_text.lower(), \
        "Report missing required statement that models do not demonstrate an advantage over training-mean predictor"

    # Guard 3: Evaluation-cohort mean must be labeled descriptive/oracle only
    assert "oracle" in md_text.lower() or "descriptive" in md_text.lower(), \
        "Cohort mean must be qualified as oracle / descriptive only"

    # Guard 4: Analysis must be qualified as diagnostic sensitivity check
    assert "diagnostic sensitivity check" in md_text.lower(), \
        "Cox-excluded analysis must be explicitly designated as a diagnostic sensitivity check"

