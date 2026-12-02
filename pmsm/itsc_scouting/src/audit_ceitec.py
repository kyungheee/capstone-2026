"""Inventory CEITEC .mat files: variables, length, Ts, and summary statistics.
Usage: python -I src/audit_ceitec.py <root_dir> <out_csv>
"""
import sys, glob, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matts import load_mat_ts

root, out = sys.argv[1], sys.argv[2]
rows = []
for f in sorted(glob.glob(os.path.join(root, "**", "*.mat"), recursive=True)):
    d = load_mat_ts(f)
    rel = os.path.relpath(f, root)
    for k, v in d.items():
        if isinstance(v, tuple):
            t, x = v
            for c in range(x.shape[1]):
                col = x[:, c].astype(float)
                rows.append(dict(file=rel, var=k, ch=c, n=len(t), Ts=float(t[1]-t[0]) if len(t) > 1 else np.nan,
                                 dur=float(t[-1]-t[0]), mean=np.nanmean(col), std=np.nanstd(col),
                                 rms=np.sqrt(np.nanmean(col**2)), p01=np.nanpercentile(col, 1), p99=np.nanpercentile(col, 99)))
        else:
            arr = np.asarray(v) if not hasattr(v, "classname") else None
            rows.append(dict(file=rel, var=k, ch=-1, n=(arr.size if arr is not None else -1),
                             mean=(float(np.nanmean(arr)) if arr is not None and arr.dtype.kind in 'fiu' and arr.size else np.nan)))
df = pd.DataFrame(rows)
df.to_csv(out, index=False)
pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 20)
print(df.round(4).to_string())
