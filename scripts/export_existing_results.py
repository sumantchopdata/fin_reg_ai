import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# sys.path.insert(0, str(Path(__file__).resolve().parent))

from scripts.evaluate_generation import export_csv

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "generation_evaluation"

INPUT_JSONL = OUTPUT_DIR / "generation_results.jsonl"
OUTPUT_CSV = OUTPUT_DIR / "generation_results_cited.csv"

print("Reading:", INPUT_JSONL.resolve())
print("Writing:", OUTPUT_CSV.resolve())

export_csv(INPUT_JSONL, OUTPUT_CSV)

print("CSV export completed!")