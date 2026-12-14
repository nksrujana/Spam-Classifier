"""Dataset loading. Downloads the UCI SMS Spam Collection if it is not present."""
import io
import zipfile
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_FILE = DATA_DIR / "SMSSpamCollection"
UCI_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"


def download_dataset() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    print("Downloading SMS Spam Collection from UCI ...")
    raw = urllib.request.urlopen(UCI_URL, timeout=60).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        with z.open("SMSSpamCollection") as src, open(DATA_FILE, "wb") as dst:
            dst.write(src.read())


def load_data() -> pd.DataFrame:
    if not DATA_FILE.exists():
        download_dataset()
    df = pd.read_csv(DATA_FILE, sep="\t", header=None,
                     names=["label", "text"], encoding="latin-1")
    df = df.dropna().reset_index(drop=True)
    df["y"] = (df["label"] == "spam").astype(int)  # spam = positive class
    return df
