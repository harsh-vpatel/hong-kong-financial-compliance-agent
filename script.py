import pandas as pd, pymupdf, hashlib
from pathlib import Path

raw = Path("data/raw")
m = pd.read_csv("data/manifest.csv")
# m["filename"] = m["doc_id"] + ".pdf"          # name files after doc_id

def info(f):
    p = raw / f
    if not p.exists(): return pd.Series([None, None])
    return pd.Series([len(pymupdf.open(p)),
                      hashlib.sha256(p.read_bytes()).hexdigest()[:12]])

m[["pages", "sha"]] = m["filename"].apply(info)
m.to_csv("data/manifest.csv", index=False)