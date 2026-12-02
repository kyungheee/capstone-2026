"""Read MATLAB `timeseries` objects stored in v5 .mat files (CEITEC datasets) via mat-io."""
import numpy as np
import matio


def _scalar(x):
    a = np.asarray(x)
    return a.ravel()[0] if a.size else None


def ts_to_array(o):
    """Return (t, data[N, nch]) from a MatlabOpaque timeseries."""
    p = o.properties
    d = np.asarray(p["Data_"])
    if p["IsTimeFirst_"].ravel()[0]:
        data = d.reshape(d.shape[0], -1)
    else:
        data = d.reshape(-1, d.shape[-1]).T
    t = np.asarray(p["Time_"]).ravel()
    ti = p["TimeInfo"].properties
    if t.size == 0 and np.asarray(ti.get("Time_", [])).size:
        t = np.asarray(ti["Time_"]).ravel()
    if t.size == 0:
        start = _scalar(ti.get("Start_", ti.get("Start", 0.0))) or 0.0
        inc = _scalar(ti.get("Increment_", ti.get("Increment")))
        t = start + inc * np.arange(data.shape[0])
    return t, data


def load_mat_ts(path):
    raw = matio.load_from_mat(path)
    out = {}
    for k, v in raw.items():
        if k.startswith("__"):
            continue
        if getattr(v, "classname", None) == "timeseries":
            out[k] = ts_to_array(v)
        else:
            out[k] = v
    return out
