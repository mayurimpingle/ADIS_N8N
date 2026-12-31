import argparse, json
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-report", required=True)
    ap.add_argument("--classification-report", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()

    with open(args.target_report, "r", encoding="utf-8") as f:
        target = json.load(f)
    with open(args.classification_report, "r", encoding="utf-8") as f:
        model = json.load(f)

    outdir = Path(args.output_dir or Path("reports") / "model_validation" / args.run_id)
    outdir.mkdir(parents=True, exist_ok=True)

    checks = {
        "target_selected": bool(target.get("selected_target")),
        "target_governance": target.get("governance", {}).get("llm_may_select_target") is False,
        "model_complete": model.get("status") == "COMPLETE",
        "best_model_present": bool(model.get("best_model")),
        "multiple_models_compared": len(model.get("models", [])) >= 2,
        "cross_validation_used": model.get("governance", {}).get("cross_validation_used") is True,
        "stratified_split": model.get("governance", {}).get("stratified_split") is True,
        "llm_calculation_blocked": model.get("governance", {}).get("llm_may_calculate") is False,
    }

    passed = sum(checks.values())
    total = len(checks)
    verdict = "PRODUCTION_READY" if passed == total else "REVIEW"

    report = {
        "engine": "ADIS Model Validation Engine V1.0",
        "run_id": args.run_id,
        "verdict": verdict,
        "checks_passed": passed,
        "checks_total": total,
        "checks": checks,
        "target": target.get("selected_target"),
        "best_model": model.get("best_model"),
        "best_metrics": next(
            (m for m in model.get("models", []) if m.get("model") == model.get("best_model")),
            {}
        ),
        "governance": {
            "model_verdict_authority": "ADIS Python validation engine",
            "llm_may_override_verdict": False,
        }
    }

    with open(outdir / "model_validation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    pd.DataFrame([report["best_metrics"]]).to_csv(outdir / "best_model_metrics.csv", index=False)

    print("ADIS MODEL VALIDATION ENGINE V1.0")
    print("=" * 60)
    print(f"Run ID: {args.run_id}")
    print(f"Checks: {passed}/{total}")
    print(f"Verdict: {verdict}")
    print("ADIS MODEL VALIDATION COMPLETE")


if __name__ == "__main__":
    main()
