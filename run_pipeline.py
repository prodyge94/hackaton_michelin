"""
Orchestrateur — lance les 9 scripts dans l'ordre.
Usage : python run_pipeline.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable

STEPS = [
    ("Phase 1.1 - POIs clean",         "src/phase1_pois_clean.py"),
    ("Phase 1.2 - Financial long",      "src/phase1_financial_long.py"),
    ("Phase 1.3 - Hotel aggregation",   "src/phase1_hotel_agg.py"),
    ("Phase 1.4 - TheFork aggregation", "src/phase1_fork_agg.py"),
    ("Phase 1.5 - Web traffic",         "src/phase1_web_traffic.py"),
    ("Phase 2   - Master table",        "src/phase2_master_table.py"),
    ("Phase 3   - EDA",                 "src/phase3_eda.py"),
    ("Phase 4   - Modeles ML",          "src/phase4_model.py"),
    ("Phase 5   - Clustering",          "src/phase5_clustering.py"),
]

def run():
    for label, script in STEPS:
        print(f"\n{'='*55}")
        print(f"  {label}")
        print(f"{'='*55}")
        result = subprocess.run(
            [PYTHON, "-X", "utf8", str(ROOT / script)],
            cwd=str(ROOT),
        )
        if result.returncode != 0:
            print(f"\nERREUR dans {script} (code {result.returncode}). Pipeline interrompu.")
            sys.exit(result.returncode)

    print(f"\n{'='*55}")
    print("  Pipeline termine avec succes.")
    print(f"  Figures : outputs/figures/  ({len(list((ROOT/'outputs'/'figures').glob('*.png')))} fichiers)")
    print(f"  Modeles : models/")
    print(f"  Resultats : outputs/model_results.txt")
    print(f"{'='*55}")

if __name__ == "__main__":
    run()
