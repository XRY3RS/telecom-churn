"""Download the UCI Iranian Churn dataset if data/raw/iranian_churn.csv is missing.

UCI dataset 563: https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset
"""
import io
import zipfile
from urllib.request import urlopen

from src import config


def main() -> None:
    if config.RAW_DATA.exists():
        print(f"already there: {config.RAW_DATA}")
        return

    config.RAW_DATA.parent.mkdir(parents=True, exist_ok=True)
    print("downloading", config.DATA_URL)
    with urlopen(config.DATA_URL, timeout=30) as resp:
        payload = resp.read()

    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        csv_name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        config.RAW_DATA.write_bytes(zf.read(csv_name))
    print(f"wrote {config.RAW_DATA}")


if __name__ == "__main__":
    main()
