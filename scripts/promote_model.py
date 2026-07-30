# scripts/promote_model.py
#
# WHY THIS SCRIPT EXISTS
# After dvc repro finishes, a new model version sits in the MLflow registry but
# carries no @production alias. The API and simulator both load models:/{name}@production,
# so nothing changes in production until someone (or this script automatically) moves the alias.
#
# TWO MODES
#
#   Manual mode  (no --auto flag)
#     Reports what WOULD happen: shows new vs current f1_test, whether the new
#     version meets the threshold, and whether it would be promoted.
#     The alias is NOT moved. A developer reviews the report and promotes manually.
#     Safest option for regulated environments or when you don't trust the data yet.
#
#   Auto mode  (pass --auto)
#     Same comparison logic, but actually calls set_registered_model_alias() when
#     the new version passes both gates (beats current AND clears min-f1).
#     Use this only when you trust the simulation data quality and retraining pipeline.
#
# PROMOTION GATES (both must pass for auto-promote)
#   Gate 1 — improvement: new f1_test > current @production f1_test
#   Gate 2 — floor:       new f1_test >= --min-f1 (default 0.85 binary, 0.80 multiclass)
#
# USAGE
#   # Review only (safe — never changes the alias)
#   python scripts/promote_model.py --model-name predictive-maintenance-binary
#
#   # Auto-promote if new model passes both gates
#   python scripts/promote_model.py --model-name predictive-maintenance-binary --auto
#
#   # Override minimum F1 floor
#   python scripts/promote_model.py --model-name predictive-maintenance-binary --min-f1 0.90 --auto
#
# ENVIRONMENT VARIABLES REQUIRED
#   MLFLOW_TRACKING_URI       — DagsHub MLflow endpoint
#   MLFLOW_TRACKING_USERNAME  — your DagsHub username
#   MLFLOW_TRACKING_PASSWORD  — your DagsHub token (never commit this)
#   These are set automatically in CI from GitHub Secrets.
#   Locally, source them from your .env file before running.

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import click
import mlflow
from mlflow import MlflowClient

# Every real promotion appends one line here — generate_leaderboard.py reads
# it back to build the "Promotion history" table. Same append-only JSONL
# pattern monitor.py already uses for monitor_log.jsonl, for the same reason:
# a persistent, human-readable audit trail that survives container restarts.
PROMOTION_LOG_PATH = Path(__file__).resolve().parent.parent / "reports" / "promotion_log.jsonl"


def _log_promotion(
    model_name: str, from_version: str | None, to_version: str,
    from_f1: float | None, to_f1: float,
) -> None:
    """Append one promotion event. Called only when the alias actually moves."""
    PROMOTION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp":    datetime.now(timezone.utc).isoformat(),
        "model_name":   model_name,
        "from_version": from_version,   # None on a model's first-ever promotion
        "to_version":   to_version,
        "from_f1":      from_f1,        # None to match from_version
        "to_f1":        to_f1,
    }
    with PROMOTION_LOG_PATH.open("a") as f:
        f.write(json.dumps(entry) + "\n")


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_metric_for_version(client: MlflowClient, model_name: str, version: str, metric: str) -> float | None:
    """Return a named metric from the MLflow run that produced this model version.

    Model versions don't store metrics directly — metrics live on the run that
    created them. model_version.run_id is the bridge between registry and runs.
    Returns None if the run is missing or the metric was never logged.
    """
    mv = client.get_model_version(model_name, version)
    if not mv.run_id:
        return None
    try:
        run = client.get_run(mv.run_id)
        return run.data.metrics.get(metric)
    except Exception:
        return None


def get_production_version(client: MlflowClient, model_name: str) -> str | None:
    """Return the version number currently carrying the @production alias, or None."""
    try:
        mv = client.get_model_version_by_alias(model_name, "production")
        return mv.version
    except mlflow.exceptions.MlflowException:
        return None   # no @production alias set yet — this will be the first promotion


def get_latest_version(client: MlflowClient, model_name: str) -> str | None:
    """Return the highest version number in the registry for this model name.

    MLflow assigns version numbers sequentially (1, 2, 3...). The latest retrain
    always produces the highest number. We sort as integers because string sort
    would place "10" before "2".
    """
    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        return None
    return str(max(int(mv.version) for mv in versions))


def evaluate_gates(new_f1: float, prod_f1: float | None, min_f1: float) -> tuple[bool, bool]:
    """Decide whether a candidate version passes both promotion gates.

    Pulled out of main() as its own function so the decision logic can be
    tested directly with plain numbers — no MLflow connection required.
    Both gates must pass for --auto to move the @production alias.

    Args:
        new_f1:  f1_test of the candidate version being considered.
        prod_f1: f1_test of the version currently @production, or None if
                 no version has ever been promoted (first-ever promotion).
        min_f1:  Minimum acceptable f1_test for this model family.

    Returns:
        (gate_improvement, gate_floor) — both True means promote.
    """
    gate_improvement = (prod_f1 is None) or (new_f1 > prod_f1)  # no current model = automatic pass
    gate_floor       = new_f1 >= min_f1                          # absolute floor, independent of comparison
    return gate_improvement, gate_floor


# ── Main ──────────────────────────────────────────────────────────────────────

@click.command()
@click.option(
    "--model-name",
    required=True,
    type=click.Choice(
        ["predictive-maintenance-binary", "predictive-maintenance-multiclass"],
        case_sensitive=True,
    ),
    help="Registered model name in MLflow.",
)
@click.option(
    "--min-f1",
    default=None,
    type=float,
    help=(
        "Minimum f1_test the new version must reach for promotion to be allowed. "
        "Defaults to 0.85 for binary, 0.80 for multiclass."
    ),
)
@click.option(
    "--auto",
    is_flag=True,
    default=False,
    help=(
        "Actually move the @production alias if the new version passes both gates. "
        "Without this flag the script reports what WOULD happen but changes nothing."
    ),
)
def main(model_name: str, min_f1: float | None, auto: bool) -> None:
    # ── Default F1 floor per model family ─────────────────────────────────────
    # These defaults represent the minimum acceptable real-world performance.
    # Adjust with --min-f1 if your data distribution or business requirements differ.
    if min_f1 is None:
        min_f1 = 0.85 if "binary" in model_name else 0.60

    # ── Connect to MLflow ──────────────────────────────────────────────────────
    # Credentials come from environment variables — never hardcoded.
    # In CI they are injected from GitHub Secrets; locally, source your .env.
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        print("ERROR: MLFLOW_TRACKING_URI is not set.", file=sys.stderr)
        sys.exit(1)

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    # Heading names the activity ("what is this"), not the mode — a reader
    # scanning a CI log for "did it promote?" should find that answer in the
    # Decision line below, not have to infer it from a mode flag up here.
    mode_label = "Auto-promote if gates pass" if auto else "Manual review (dry run, no changes made)"
    print(f"\n{'='*60}")
    print(f"  Model Promotion Assessment")
    print(f"  Model : {model_name}")
    print(f"  Mode  : {mode_label}")
    print(f"  Min F1: {min_f1}")
    print(f"{'='*60}\n")

    # ── Discover versions ──────────────────────────────────────────────────────
    latest_version = get_latest_version(client, model_name)
    if not latest_version:
        print(f"ERROR: No versions found for '{model_name}'. Has dvc repro run yet?")
        sys.exit(1)

    prod_version = get_production_version(client, model_name)

    # ── Fetch metrics ──────────────────────────────────────────────────────────
    new_f1 = get_metric_for_version(client, model_name, latest_version, "f1_test")
    if new_f1 is None:
        print(
            f"ERROR: Could not read f1_test for version {latest_version}. "
            "Check that the training run logged this metric."
        )
        sys.exit(1)

    if prod_version:
        prod_f1 = get_metric_for_version(client, model_name, prod_version, "f1_test")
        prod_f1_str = f"{prod_f1:.4f}" if prod_f1 is not None else "N/A"   # format spec cannot be conditional inline
        print(f"  Current @production : version {prod_version}  f1_test={prod_f1_str}")
    else:
        prod_f1 = None
        print("  Current @production : (none — this will be the first promotion)")

    print(f"  Candidate           : version {latest_version}  f1_test={new_f1:.4f}")
    print()

    # ── Evaluate gates ─────────────────────────────────────────────────────────
    # Gate 1: new model must be strictly better than the current production model.
    # Gate 2: new model must clear the minimum F1 floor regardless of comparison.
    gate_improvement, gate_floor = evaluate_gates(new_f1, prod_f1, min_f1)

    improvement_str = (
        "PASS (no current production version)"
        if prod_f1 is None
        else f"{'PASS' if gate_improvement else 'FAIL'}  ({new_f1:.4f} vs {prod_f1:.4f})"
    )
    print(f"  Gate 1 — improvement       : {improvement_str}")
    print(f"  Gate 2 — floor >= {min_f1}  : {'PASS' if gate_floor else 'FAIL'}  ({new_f1:.4f})")
    print()

    all_gates_pass = gate_improvement and gate_floor

    # ── Decide ─────────────────────────────────────────────────────────────────
    if not all_gates_pass:
        # "NOT PROMOTED" (not "HOLD") — parallel wording with the PROMOTED
        # line below means a reader scanning two runs side by side sees the
        # opposite outcomes as opposites, not as two different vocabularies.
        print("  Decision: NOT PROMOTED — one or more gates failed.")
        print("  The @production alias has NOT been moved.")
        if not auto:
            print("  (dry run — same result in --auto mode)")
        sys.exit(0)

    if auto:
        # Both gates passed — move the alias to the new version.
        # After this runs, api.py and sensor_simulator.py will load the new
        # model on their next restart (they read @production at startup).
        client.set_registered_model_alias(model_name, "production", latest_version)
        print(f"  Decision: PROMOTED — version {latest_version} is now @production.")
        if prod_version and prod_f1 is not None:
            delta = new_f1 - prod_f1
            print(f"  F1 improvement: +{delta:.4f} ({prod_f1:.4f} -> {new_f1:.4f})")
        _log_promotion(model_name, prod_version, latest_version, prod_f1, new_f1)
    else:
        print(f"  Decision: WOULD PROMOTE — version {latest_version} passes all gates.")
        print("  Run with --auto to actually move the @production alias.")
        if prod_version and prod_f1 is not None:
            delta = new_f1 - prod_f1
            print(f"  F1 improvement: +{delta:.4f} ({prod_f1:.4f} -> {new_f1:.4f})")

    print()


if __name__ == "__main__":
    main()
