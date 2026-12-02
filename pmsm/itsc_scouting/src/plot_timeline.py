"""Plot timeline of key signals for a list of CEITEC .mat files.
Usage: python -I src/plot_timeline.py out.png file1.mat [file2.mat ...]"""
import sys, os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matts import load_mat_ts

out, files = sys.argv[1], sys.argv[2:]
fig, axes = plt.subplots(len(files), 1, figsize=(12, 2.6 * len(files)), squeeze=False)
for ax, f in zip(axes[:, 0], files):
    d = load_mat_ts(f)
    ax2 = ax.twinx()
    for k, c in [("if_meas", "C3"), ("if_flt", "C3"), ("if_comp", "C1")]:
        if k in d:
            t, x = d[k]; ax.plot(t, x[:, 0], c, lw=0.3, alpha=0.6, label=k)
    for k in ["idq_meas", "idq_flt", "idq_comp"]:
        if k in d:
            t, x = d[k]; ax.plot(t, x[:, 0], "C0", lw=0.6, label=k + "_d"); ax.plot(t, x[:, 1], "C2", lw=0.6, label=k + "_q")
            break
    for k in ["we", "we_flt"]:
        if k in d:
            t, x = d[k]; ax2.plot(t, x[:, 0], "k", lw=0.8, label=k)
            break
    if "Rsc" in d and isinstance(d["Rsc"], tuple):
        t, x = d["Rsc"]; ax2.plot(t, x[:, 0] * 1000, "m", lw=0.8, label="Rsc mOhm")
    ax.set_title(os.path.basename(f), fontsize=9); ax.legend(fontsize=6, loc="upper left"); ax2.legend(fontsize=6, loc="upper right")
fig.tight_layout(); fig.savefig(out, dpi=90)
