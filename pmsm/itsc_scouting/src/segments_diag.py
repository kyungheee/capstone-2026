"""Extract fault-on steady segment summary from CEITEC diagnostics files (15631383).
Fault window = where 50 ms rolling RMS of if_meas > 30% of its max. Stats over the
window's middle 80% (steady_state files) -- transients are summarised the same way but flagged.
Usage: python -I src/segments_diag.py <OpenData_dir> <out_csv>"""
import sys, os, glob, re
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matts import load_mat_ts

def rolling_rms(x, n):
    c = np.convolve(x**2, np.ones(n) / n, mode="same"); return np.sqrt(c)

root, out = sys.argv[1], sys.argv[2]
rows = []
for f in sorted(glob.glob(os.path.join(root, "*", "*.mat"))):
    d = load_mat_ts(f)
    t, ifm = d["if_meas"]; ifm = ifm[:, 0]
    Ts = t[1] - t[0]; n = int(0.05 / Ts)
    r = rolling_rms(ifm - np.median(ifm), n)
    on = r > 0.3 * r.max()
    idx = np.where(on)[0]; i0, i1 = idx[0], idx[-1]
    a, b = i0 + int(0.1 * (i1 - i0)), i1 - int(0.1 * (i1 - i0))
    sl = slice(a, b)
    idq = d["idq_meas"][1][sl]; udq = d["udq"][1][sl]; we = d["we"][1][sl, 0]
    m = re.match(r"(\w+?)_(\d+)_(\d+)turns?", os.path.basename(f)[:-4])
    motor = os.path.basename(os.path.dirname(f))
    nturns_tot = 7 if motor.startswith("20kW") else 25
    rows.append(dict(motor=motor, file=os.path.basename(f), test=m.group(1), we_nom=int(m.group(2)),
                     shorted_turns=int(m.group(3)), sigma=int(m.group(3)) / nturns_tot,
                     t_fault_on=t[i0], t_fault_off=t[i1], we_mean=we.mean(), we_std=we.std(),
                     id_mean=idq[:, 0].mean(), iq_mean=idq[:, 1].mean(), iq_std=idq[:, 1].std(),
                     ud_mean=udq[:, 0].mean(), uq_mean=udq[:, 1].mean(),
                     u_amp=np.hypot(udq[:, 0], udq[:, 1]).mean(),
                     if_rms=np.sqrt(np.mean((ifm[sl] - ifm[sl].mean())**2)), if_dc=ifm[sl].mean()))
df = pd.DataFrame(rows); df.to_csv(out, index=False)
pd.set_option("display.width", 250); print(df.round(3).to_string())
