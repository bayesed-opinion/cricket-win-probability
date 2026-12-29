from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DELIVERIES = ROOT / "data" / "deliveries.csv"
CHASES = ROOT / "data" / "chases.csv"
BOWLERS = ROOT / "data" / "bowlers.csv"
MODEL = ROOT / "models" / "win_model.joblib"
LSTM = ROOT / "models" / "lstm.pt"
RESULTS = ROOT / "models" / "results.json"
CALIBRATION = ROOT / "docs" / "calibration.png"
