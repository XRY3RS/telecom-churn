"""Score a CSV of subscribers with the saved model.

Example:
    python scripts/predict_batch.py examples/sample_customers.csv --out scored.csv
"""
import argparse
import re

import pandas as pd

from src import config, data
from src.api import _risk_signals, load_model, load_metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="CSV with the 13 raw feature columns")
    ap.add_argument("--out", default=str(config.PROCESSED_DIR / "scored.csv"))
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    df.columns = [re.sub(r"\s+", "_", c.strip()) for c in df.columns]
    raw = df.copy()
    X = data.add_features(df.rename(columns={c: c.replace("_", " ") for c in df.columns}))

    pipe = load_model()
    threshold = load_metrics().get("tuned_threshold", {}).get("threshold", 0.5)
    probs = pipe.predict_proba(X)[:, 1]

    out = raw.copy()
    out["churn_probability"] = probs.round(4)
    out["churn_prediction"] = (probs >= threshold).astype(int)
    out["risk_segment"] = ["high" if p >= 0.6 else "medium" if p >= 0.2 else "low" for p in probs]
    signals, actions = [], []
    for _, row in X.iterrows():
        s, a = _risk_signals(row)
        signals.append("; ".join(s))
        actions.append("; ".join(a))
    out["risk_signals"] = signals
    out["retention_actions"] = actions

    destination = config.ROOT / args.out if not str(args.out).startswith(str(config.ROOT)) else args.out
    destination.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(destination, index=False)
    print(f"scored {len(out)} customers -> {destination}  (high risk: {sum(out['risk_segment'] == 'high')})")


if __name__ == "__main__":
    main()
