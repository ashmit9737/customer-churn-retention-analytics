from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

PIPELINE_STEPS = [
    ROOT / "scripts" / "01_generate_dataset.py",
    ROOT / "scripts" / "02_eda.py",
    ROOT / "scripts" / "03_train_models.py",
    ROOT / "scripts" / "04_segment_high_risk_customers.py",
]


def main() -> None:
    for script in PIPELINE_STEPS:
        print(f"\nRunning {script.relative_to(ROOT)}", flush=True)
        subprocess.run([sys.executable, str(script)], check=True)

    print("\nPipeline completed successfully.", flush=True)
    print("Review reports/ for metrics, charts, and retention recommendations.", flush=True)


if __name__ == "__main__":
    main()
