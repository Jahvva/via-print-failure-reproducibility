"""Read-only screening-workload analysis for the nominal via print-failure paper.

Inputs (never modified):
  Paper/source_data/endpoint_robustness/predictions.csv
  Paper/source_data/endpoint_robustness/seed_metrics.csv

Cross-check (never modified):
  Paper/source_data/original/via_20261102/source_locked_operating_points.csv

Outputs (new derived files only):
  Paper/analysis/screening_workload_per_model.csv
  Paper/analysis/screening_workload_summary.csv
  Paper/analysis/screening_workload_verification.json

Definition: at each model's calibrated 98%-recall threshold, a window is
flagged for review when margin64 >= threshold. review_rate = (TP+FP)/n,
miss_rate = FN/(TP+FN), screen_out_rate = TN/n. All quantities are descriptive
for the archived cohorts; no retraining, relabeling, or threshold recalibration.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "source_data"
OUT = ROOT / "analysis"
PRED = DATA / "endpoint_robustness" / "predictions.csv"
SEEDS = DATA / "endpoint_robustness" / "seed_metrics.csv"
LOCKED = DATA / "original" / "via_20261102" / "source_locked_operating_points.csv"

COHORTS = ["AES_spatial_review", "GCD_development_review"]
ARMS = ["SMALL", "LARGE"]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    predictions = read_csv(PRED)
    seed_rows = read_csv(SEEDS)

    thresholds = {
        (r["tolerance_nm"], r["arm"], r["seed"], r["cohort"]): float(
            r["calibrated_threshold98"]
        )
        for r in seed_rows
    }

    grouped: dict[tuple[str, str, str, str], list[tuple[int, float]]] = defaultdict(list)
    for r in predictions:
        key = (r["tolerance_nm"], r["arm"], r["seed"], r["cohort"])
        grouped[key].append((int(r["y"]), float(r["margin64"])))

    per_model: list[dict[str, object]] = []
    for key in sorted(grouped):
        tol, arm, seed, cohort = key
        if cohort not in COHORTS:
            continue
        threshold = thresholds.get(key)
        if threshold is None:
            raise SystemExit(f"Missing calibrated threshold for {key}")
        tp = fp = fn = tn = 0
        for y, margin in grouped[key]:
            flagged = margin >= threshold
            if y == 1 and flagged:
                tp += 1
            elif y == 1:
                fn += 1
            elif flagged:
                fp += 1
            else:
                tn += 1
        n = tp + fp + fn + tn
        if n != len(grouped[key]):
            raise SystemExit(f"Count mismatch for {key}")
        per_model.append(
            {
                "tolerance_nm": tol,
                "arm": arm,
                "seed": seed,
                "cohort": cohort,
                "n": n,
                "failures": tp + fn,
                "passing": fp + tn,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "threshold_margin": threshold,
                "review_rate_pct": 100.0 * (tp + fp) / n,
                "miss_rate_pct": 100.0 * fn / (tp + fn),
                "screen_out_rate_pct": 100.0 * tn / n,
                "recall_pct": 100.0 * tp / (tp + fn),
            }
        )

    per_model_path = OUT / "screening_workload_per_model.csv"
    with per_model_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_model[0]))
        writer.writeheader()
        writer.writerows(per_model)

    summary: list[dict[str, object]] = []
    for tol in sorted({r["tolerance_nm"] for r in per_model}, key=int):
        for cohort in COHORTS:
            for arm in ARMS:
                rows = [
                    r
                    for r in per_model
                    if r["tolerance_nm"] == tol
                    and r["cohort"] == cohort
                    and r["arm"] == arm
                ]
                if not rows:
                    continue
                review = [float(r["review_rate_pct"]) for r in rows]
                miss = [float(r["miss_rate_pct"]) for r in rows]
                screen = [float(r["screen_out_rate_pct"]) for r in rows]
                summary.append(
                    {
                        "tolerance_nm": tol,
                        "cohort": cohort,
                        "arm": arm,
                        "n_models": len(rows),
                        "review_rate_mean_pct": mean(review),
                        "review_rate_sd_pct": stdev(review) if len(review) > 1 else 0.0,
                        "miss_rate_mean_pct": mean(miss),
                        "miss_rate_sd_pct": stdev(miss) if len(miss) > 1 else 0.0,
                        "screen_out_rate_mean_pct": mean(screen),
                        "screen_out_rate_sd_pct": stdev(screen) if len(screen) > 1 else 0.0,
                        "n_windows": rows[0]["n"],
                        "n_failures": rows[0]["failures"],
                        "n_passing": rows[0]["passing"],
                    }
                )

    summary_path = OUT / "screening_workload_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    # Cross-check the 15 nm GCD counts against the archived locked operating points.
    locked = read_csv(LOCKED)
    checks: list[dict[str, object]] = []
    for row in locked:
        tol = "15"
        cohort = "GCD_development_review"
        arm = row["method"]
        seed = row["seed"]
        if not seed:
            continue
        match = next(
            (
                r
                for r in per_model
                if r["tolerance_nm"] == tol
                and r["cohort"] == cohort
                and r["arm"] == arm
                and r["seed"] == seed
            ),
            None,
        )
        if match is None:
            continue
        ok = all(
            int(row[k]) == int(match[k]) for k in ("tp", "fp", "fn", "tn")
        )
        checks.append(
            {
                "configuration": row["configuration"],
                "arm": arm,
                "seed": seed,
                "expected": {k: int(row[k]) for k in ("tp", "fp", "fn", "tn")},
                "computed": {k: int(match[k]) for k in ("tp", "fp", "fn", "tn")},
                "status": "PASS" if ok else "FAIL",
            }
        )
    if not checks or any(c["status"] != "PASS" for c in checks):
        raise SystemExit("Locked-operating-point cross-check failed")

    verification = {
        "source_files": {
            "predictions": str(PRED.relative_to(ROOT)),
            "seed_metrics": str(SEEDS.relative_to(ROOT)),
            "locked_operating_points": str(LOCKED.relative_to(ROOT)),
        },
        "rows": {
            "predictions": len(predictions),
            "per_model": len(per_model),
            "summary": len(summary),
        },
        "locked_operating_point_checks": checks,
        "status": "PASS",
        "note": "Read-only source data; derived outputs only. No retraining or relabeling.",
    }
    (OUT / "screening_workload_verification.json").write_text(
        json.dumps(verification, indent=2) + "\n", encoding="utf-8"
    )

    print("Per-model rows:", len(per_model))
    print("Summary rows:", len(summary))
    print("\n15 nm review / miss / screen-out (mean over seeds):")
    for row in summary:
        if row["tolerance_nm"] == "15":
            print(
                f"  {row['cohort']:22s} {row['arm']:5s} "
                f"review={row['review_rate_mean_pct']:5.2f}% "
                f"miss={row['miss_rate_mean_pct']:4.2f}% "
                f"screen-out={row['screen_out_rate_mean_pct']:4.2f}%"
            )
    print("\nLocked-operating-point cross-check:", len(checks), "rows, all PASS")
    print("Wrote:", per_model_path)
    print("Wrote:", summary_path)
    print("Wrote:", OUT / "screening_workload_verification.json")


if __name__ == "__main__":
    main()
