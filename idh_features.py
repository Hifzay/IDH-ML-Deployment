# idh_features.py  --  shared by H2 (anchors), H6 (missingness) and the model notebooks.
# Rule: a feature for an anchor may only use readings at or before its time t.
import numpy as np
import pandas as pd

HIST_MIN = 90         # minutes of history before the anchor (inclusive)
FUT_MIN = 60          # minutes after the anchor used for the label (inclusive)
SBP_THRESHOLD = 90    # hypotension = SBP < 90
HIST_COLS = ["sbp", "dbp", "map", "uf", "blood_flow", "temp", "conductivity"]


def make_pairs(obs, anchor_ids=None):
    # obs needs: obs_id, session_id, t and HIST_COLS.
    # Returns one row per (anchor, reading in the same session), with dt = t_reading - t_anchor.
    a = obs.loc[obs["sbp"] >= SBP_THRESHOLD, ["obs_id", "session_id", "t"]]
    if anchor_ids is not None:
        a = a[a["obs_id"].isin(anchor_ids)]
    a = a.rename(columns={"obs_id": "anchor_id", "t": "t_a"})
    b = obs[["obs_id", "session_id", "t"] + HIST_COLS].rename(columns={"obs_id": "b_id", "t": "t_b"})
    p = a.merge(b, on="session_id", how="inner")
    p["dt"] = (p["t_b"] - p["t_a"]).astype("float32")
    return p.drop(columns=["t_b"])


def history(p):
    # readings in [t-90, t], including the anchor's own reading
    return p[(p["dt"] >= -HIST_MIN) & (p["dt"] <= 0)]


def future_labels(p):
    # label = 1 if any SBP < 90 in (t, t+60]; anchors with no reading there are absent from the result
    f = p[(p["dt"] > 0) & (p["dt"] <= FUT_MIN)]
    g = f.groupby("anchor_id")["sbp"]
    out = pd.DataFrame({"n_future": g.size(), "min_future_sbp": g.min()})
    out["label"] = (out["min_future_sbp"] < SBP_THRESHOLD).astype("int8")
    return out


def build_features(hist):
    # hist: one row per (anchor, reading in its history window) from make_pairs()/history().
    # The anchor's own reading (b_id == anchor_id) must be present. Returns one row per anchor.
    h = hist.sort_values(["anchor_id", "dt", "b_id"], kind="mergesort")
    if (h["dt"] > 0).any():
        raise ValueError("future reading found in history window (leakage)")
    own = h["b_id"] == h["anchor_id"]
    cur = h[own].drop_duplicates("anchor_id").set_index("anchor_id")
    if len(cur) != h["anchor_id"].nunique():
        raise ValueError("anchor's own reading is missing from its history")
    h = h.assign(pp=h["sbp"] - h["dbp"])
    g = h.groupby("anchor_id")

    f = pd.DataFrame({"n_hist": g.size()})
    for c in HIST_COLS:
        f[c + "_0"] = cur[c]
    f["pp_0"] = cur["sbp"] - cur["dbp"]
    f["elapsed_min"] = cur["t_a"]
    f["sbp_mean"] = g["sbp"].mean()
    f["sbp_std"] = g["sbp"].std()
    f["sbp_min"] = g["sbp"].min()
    f["sbp_max"] = g["sbp"].max()
    f["dbp_mean"] = g["dbp"].mean()
    f["pp_mean"] = g["pp"].mean()
    f["uf_mean"] = g["uf"].mean()

    first = h.drop_duplicates("anchor_id", keep="first").set_index("anchor_id")
    f["hist_span"] = -first["dt"]
    f["sbp_change"] = (f["sbp_0"] - first["sbp"]).where(f["n_hist"] >= 2)

    prev = h[~own].drop_duplicates("anchor_id", keep="last").set_index("anchor_id")
    f["sbp_prev"] = prev["sbp"]
    f["gap_prev"] = -prev["dt"]
    f["sbp_delta_prev"] = f["sbp_0"] - f["sbp_prev"]

    x = h["dt"].to_numpy("float64")
    y = h["sbp"].to_numpy("float64")
    s = pd.DataFrame({"anchor_id": h["anchor_id"].to_numpy(), "x": x, "y": y, "xy": x * y, "xx": x * x})
    s = s.groupby("anchor_id").agg(n=("x", "size"), sx=("x", "sum"), sy=("y", "sum"), sxy=("xy", "sum"), sxx=("xx", "sum"))
    den = s["n"] * s["sxx"] - s["sx"] ** 2
    slope = (s["n"] * s["sxy"] - s["sx"] * s["sy"]) / den.where(den > 1e-9)
    f["sbp_slope10"] = slope * 10          # mmHg per 10 minutes

    return f.astype("float32").reset_index()
