"""IDH Prediction Studio (Streamlit, dark UI).
Inference only: nothing is trained or re-tuned here. Uses the frozen models, calibrators,
thresholds and conformal cut-offs of the project plus the saved test predictions.
Run:  streamlit run app.py
"""
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.metrics import average_precision_score, roc_auc_score

import calibration_conformal as cc
import conformal_mondrian as cm
import idh_features as F

warnings.filterwarnings("ignore")
W = Path(__file__).parent
st.set_page_config(page_title="IDH Prediction Studio", layout="wide", page_icon="🩺")

RED, AMBER, GREEN, ACCENT, BLUE, GREY = "#ff4d4d", "#f5a524", "#3ddc84", "#ff5a1f", "#5aa9ff", "#6b6e78"
MODEL_IDS = ["lr_no_pheno", "rf_no_pheno", "xgb_no_pheno", "gru_no_pheno",
             "lr_with_pheno", "rf_with_pheno", "xgb_with_pheno", "gru_with_pheno"]
TOKENS = {
    "dark": dict(bg="#07080a", panel="rgba(12,13,16,.88)", side="#0a0b0e", border="#1c1e24", text="#e8e8ea",
                 strong="#ffffff", body="#9a9ca6", sub="#c3c5cc", muted="#6b6e78", logbg="#060708", grid="#16181d",
                 line="#4b5470", gridpx="#ffffff0d", glow="#ff5a1f26", glow2="#ff5a1f16", spot="#ff5a1f2e",
                 pillbg="#0d1a13", pillbd="#1f3a2a", pillfg="#3ddc84", badgebg="#0a0b0e", badgebd="#23252c",
                 art="#ff5a1f", plotly="plotly_dark"),
    "light": dict(bg="#ffffff", panel="rgba(255,255,255,.94)", side="#f6f7f9", border="#e3e5ea", text="#14161a",
                  strong="#0b0c0e", body="#555a66", sub="#2b2f38", muted="#7a7f8c", logbg="#f6f7f9", grid="#eceef2",
                  line="#b8bdc9", gridpx="#0000000d", glow="#ff5a1f24", glow2="#ff5a1f14", spot="#ff5a1f26",
                  pillbg="#ecfaf1", pillbd="#bfe8cf", pillfg="#178a4c", badgebg="#ffffff", badgebd="#dfe2e8",
                  art="#ff5a1f", plotly="plotly_white"),
}
NICE = {"lr": "Logistic Regression", "rf": "Random Forest", "xgb": "XGBoost", "gru": "GRU"}

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
__VARS__
html {background:var(--bg);}
body {background:transparent !important;}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {background:transparent !important;}
html, body, .stApp, p, li, label, .stMarkdown {font-family:'Space Grotesk',system-ui,sans-serif;}
.block-container {padding-top:1rem; max-width:1280px;}
header[data-testid="stHeader"] {background:transparent;}
section[data-testid="stSidebar"] {background:var(--side); border-right:1px solid var(--border);}
.topbar {display:flex; align-items:center; justify-content:space-between; border:1px solid var(--border); background:var(--panel);
         padding:10px 18px; margin-bottom:14px; font-family:'JetBrains Mono',monospace; font-size:11px; letter-spacing:.1em;}
.brand {font-family:'Space Grotesk',sans-serif; font-size:18px; font-weight:700; letter-spacing:.02em; color:var(--strong);}
.brand span {color:var(--accent);}
.crumbs {color:var(--muted);} .crumbs b {color:var(--accent); font-weight:500;}
.pill {border:1px solid var(--pillbd); background:var(--pillbg); color:var(--pillfg); padding:4px 12px; border-radius:2px;}
.pill i {display:inline-block; width:6px; height:6px; border-radius:50%; background:var(--pillfg); margin-right:8px;}
.hero {position:relative; overflow:hidden; background:var(--panel); border:1px solid var(--border); padding:26px 30px; margin-bottom:16px;}
.hero .layer {position:absolute; inset:0; pointer-events:none; transition:transform .18s ease-out; will-change:transform;}
.hero .l1 {transform:translate(calc(var(--mx,0) * -26px), calc(var(--my,0) * -16px));}
.hero .l2 {transform:translate(calc(var(--mx,0) * -58px), calc(var(--my,0) * -34px));}
.hero .l3 {transform:translate(calc(var(--mx,0) * -100px), calc(var(--my,0) * -60px));}
.hero .txt {position:relative; z-index:2; transform:translate(calc(var(--mx,0) * 6px), calc(var(--my,0) * 4px)); transition:transform .18s ease-out;}
.hero .eyebrow {font-family:'JetBrains Mono',monospace; color:var(--accent); font-size:11px; letter-spacing:.18em;}
.hero h1 {margin:6px 0 8px 0; font-size:38px; font-weight:600; color:var(--strong); letter-spacing:-.01em;}
.hero p {margin:0; color:var(--body); font-size:15px; max-width:820px; line-height:1.55;}
.hero p b {color:var(--strong);}
.badge {display:inline-block; padding:4px 11px; border-radius:2px; font-family:'JetBrains Mono',monospace; font-size:10.5px;
        letter-spacing:.06em; margin:14px 8px 0 0; border:1px solid var(--badgebd); color:var(--body); background:var(--badgebg);}
.badge.p {background:var(--accent); border-color:var(--accent); color:#0a0b0e; font-weight:600;}
.kpi {background:var(--panel); border:1px solid var(--border); border-radius:2px; padding:12px 16px; height:100%; color:var(--strong);}
.kpi .l {font-family:'JetBrains Mono',monospace; font-size:10.5px; letter-spacing:.12em; text-transform:uppercase; color:var(--muted);}
.kpi .v {font-size:29px; font-weight:600; line-height:1.3; letter-spacing:-.01em;}
.kpi .s {font-family:'JetBrains Mono',monospace; font-size:11px; color:var(--muted);}
.step {display:flex; gap:16px; align-items:flex-start; background:var(--panel); border:1px solid var(--border); border-radius:2px;
       padding:12px 16px; margin-bottom:8px;}
.step .n {font-family:'JetBrains Mono',monospace; color:var(--accent); font-size:13px; min-width:26px; padding-top:2px;}
.step b {color:var(--strong); font-weight:600;} .step span {color:var(--body); font-size:14px; line-height:1.5;}
.note {background:var(--panel); border:1px solid var(--border); border-radius:2px; padding:11px 15px; font-size:14px; color:var(--sub); line-height:1.5;}
.tag {font-family:'JetBrains Mono',monospace; font-size:10.5px; letter-spacing:.12em;}
.logbox {background:var(--logbg); border:1px solid var(--border); border-radius:2px; padding:12px 16px; font-family:'JetBrains Mono',monospace;
         font-size:12px; line-height:1.9; color:var(--sub);}
.logbox .ts {color:var(--muted);} .logbox .info {color:__BLUE__;} .logbox .warn {color:__AMBER__;} .logbox .alert {color:__RED__;} .logbox .ok {color:__GREEN__;}
.stPlotlyChart text {fill:var(--sub) !important;}
.sect {font-family:'JetBrains Mono',monospace; font-size:11px; letter-spacing:.14em; color:var(--muted); text-transform:uppercase; margin:6px 0 10px 0;}
div[data-baseweb="tab-list"] {gap:0; background:transparent;}
div[data-baseweb="tab-border"] {background:var(--border) !important;}
div[data-baseweb="tab-highlight"] {background:var(--accent) !important; height:2px !important;}
button[data-baseweb="tab"] {height:46px; padding:0 24px; font-family:'JetBrains Mono',monospace; font-size:11.5px;
                             letter-spacing:.1em; text-transform:uppercase; background:transparent;}
button[data-baseweb="tab"] p {font-family:'JetBrains Mono',monospace !important; color:var(--muted);}
button[data-baseweb="tab"][aria-selected="true"] p {color:var(--strong);}
.stButton > button[kind="primary"] {background:var(--accent); border:none; color:#0a0b0e; font-weight:700; border-radius:2px; letter-spacing:.04em;}
</style>
"""
def _vars(t):
    return (f"--bg:{t['bg']}; --panel:{t['panel']}; --border:{t['border']}; --text:{t['text']}; --strong:{t['strong']}; "
            f"--body:{t['body']}; --sub:{t['sub']}; --muted:{t['muted']}; --side:{t['side']}; --logbg:{t['logbg']}; "
            f"--pillbg:{t['pillbg']}; --pillbd:{t['pillbd']}; --pillfg:{t['pillfg']}; --badgebg:{t['badgebg']}; "
            f"--badgebd:{t['badgebd']}; --accent:{ACCENT};")


_VARS = (":root {" + _vars(TOKENS["dark"]) + "}\n@media (prefers-color-scheme: light) {:root:not([data-idh]) {"
         + _vars(TOKENS["light"]) + "}}\nhtml[data-idh=\"light\"] {" + _vars(TOKENS["light"]) + "}\nhtml[data-idh=\"dark\"] {"
         + _vars(TOKENS["dark"]) + "}")
_rep = dict(ACCENT=ACCENT, BLUE=BLUE, AMBER=AMBER, RED=RED, GREEN=GREEN)
_CSS = _CSS.replace("__VARS__", _VARS)
for _k, _v in _rep.items():
    _CSS = _CSS.replace(f"__{_k}__", str(_v))
st.markdown(_CSS, unsafe_allow_html=True)


def nice(mid):
    a, _, rest = mid.partition("_")
    return f"{NICE[a]} ({'with phenotype' if 'with' in rest else 'no phenotype'})"


def dark(fig, h=360):
    """Theme-neutral chart: text colour comes from CSS (see .stPlotlyChart text), grid is a faint grey."""
    fig.update_layout(template="plotly", height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=34, b=10), legend=dict(orientation="h", y=-0.2),
                      font=dict(size=12, family="Space Grotesk, sans-serif", color="#8d93a3"))
    fig.update_xaxes(gridcolor="rgba(140,146,160,.18)", zerolinecolor="rgba(140,146,160,.25)")
    fig.update_yaxes(gridcolor="rgba(140,146,160,.18)", zerolinecolor="rgba(140,146,160,.25)")
    return fig


def kpi(label, value, sub="", color="var(--strong)"):
    st.markdown(f"<div class='kpi'><div class='l'>{label}</div><div class='v' style='color:{color}'>{value}</div>"
                f"<div class='s'>{sub}</div></div>", unsafe_allow_html=True)


# ----------------------------------------------------------------- loaders
@st.cache_data(show_spinner="Loading test predictions...")
def load_preds():
    cols = ["anchor_id", "model_id", "missing_pattern", "missing_rate", "seed", "prob", "prob_cal",
            "pred_thr", "label", "pid"]
    parts = sorted(W.glob("preds_part*.parquet"))          # split files (GitHub web upload limit is 25 MB)
    if parts:
        p = pd.concat([pd.read_parquet(f, columns=cols) for f in parts], ignore_index=True)
    else:
        p = pd.read_parquet(W / "preds.parquet", columns=cols)
    for c in ["model_id", "missing_pattern"]:
        p[c] = p[c].astype("category")
    p["missing_rate"] = p["missing_rate"].round(2).astype("float32")
    return p


@st.cache_data
def load_json(name):
    return json.loads((W / "results" / name).read_text())


@st.cache_data
def load_anchors():
    a = pd.read_parquet(W / "anchors.parquet")
    a["pid"] = a["pid"].astype(str)
    return a


@st.cache_data
def load_obs():
    o = pd.read_parquet(W / "obs_idx.parquet")
    o["pid"] = o["pid"].astype(str)
    return o


@st.cache_data
def load_removed():
    r = pd.read_parquet(W / "missing_removed.parquet")
    r["rate"] = r["rate"].round(2)
    return r


@st.cache_resource
def load_models():
    fr = load_json("k6_frozen_thresholds.json")
    cal = joblib.load(W / "models" / "k7_calibrators.joblib")["calibrators"]
    models = {m: joblib.load(W / "models" / fr[m]["model_file"])
              for m in ["lr_no_pheno", "rf_no_pheno", "xgb_no_pheno"]}
    return models, cal, fr


FEATURES = json.loads((W / "feature_cols.json").read_text())["features"]
STD_CUT = load_json("k8_conformal_cutoffs.json")["cutoffs"]
CC_CUT = load_json("k8b_classconditional_cutoffs.json")["cutoffs"]
FROZEN = load_json("k6_frozen_thresholds.json")


def decide(p_cal, mid, mode):
    p = np.asarray(p_cal, dtype=float)
    if mode == "standard":
        _, inc1, size = cc.prediction_sets(p, STD_CUT[mid])
    else:
        _, inc1, size = cm.class_sets(p, {0: CC_CUT[mid]["q0"], 1: CC_CUT[mid]["q1"]})
    return size, inc1


def verdict(size, inc1):
    if size == 1 and inc1:
        return "ALERT", RED
    if size == 1:
        return "OK (no alert)", GREEN
    return "UNSURE (abstain)", AMBER


preds = load_preds()
anchors = load_anchors()

# ----------------------------------------------------------------- sidebar
st.sidebar.markdown("### Controls")
model_id = st.sidebar.selectbox("Model", MODEL_IDS, index=2, format_func=nice)
mode = st.sidebar.radio("Abstention rule", ["standard", "class-conditional"],
                        help="Standard conformal never flags positives (only ~4% positives). "
                             "Class-conditional (Mondrian) is our fix from notebook 07b.")
st.sidebar.markdown("---")
st.sidebar.markdown("**Missing-readings scenario**")
pattern = st.sidebar.selectbox("Pattern", ["complete", "random", "block", "reduced_freq"])
if pattern == "complete":
    rate, seed = 0.0, -1
else:
    rate = st.sidebar.select_slider("Earlier readings removed", [0.1, 0.2, 0.3], value=0.3,
                                    format_func=lambda x: f"{int(x * 100)}%")
    seed = st.sidebar.selectbox("Random seed", [42, 43])
st.sidebar.caption("Models are NOT retrained. Readings are removed only at test time.")

_ART = f"""
<svg class='layer l1' viewBox='0 0 1200 300' preserveAspectRatio='none' xmlns='http://www.w3.org/2000/svg'>
 <g style='stroke:var(--muted);stroke-opacity:.25' stroke-width='1' fill='none'>
  <path d='M0 210 H1200'/><path d='M0 120 H1200' stroke-dasharray='6 8'/>
 </g></svg>
<svg class='layer l2' viewBox='0 0 1200 300' preserveAspectRatio='none' xmlns='http://www.w3.org/2000/svg'>
 <polyline fill='none' stroke='{ACCENT}' stroke-opacity='.55' stroke-width='2'
  points='560,70 610,84 650,76 700,102 740,96 790,128 830,120 880,158 925,148 975,196 1030,186 1085,232 1140,222'/>
 <circle cx='1140' cy='222' r='5' fill='{ACCENT}' fill-opacity='.8'/></svg>
<svg class='layer l3' viewBox='0 0 1200 300' preserveAspectRatio='none' xmlns='http://www.w3.org/2000/svg'>
 <g fill='{ACCENT}' fill-opacity='.35'><circle cx='640' cy='60' r='3'/><circle cx='820' cy='90' r='2.5'/>
 <circle cx='960' cy='50' r='3.5'/><circle cx='1060' cy='120' r='2.5'/><circle cx='700' cy='210' r='2'/></g></svg>
"""
st.markdown(f"""
<div class='topbar'><div class='brand'>IDH<span>/</span>STUDIO</div>
<div class='crumbs'>DASHBOARD / DIALYSIS / <b>HEMOBP</b></div>
<div class='pill'><i></i>FROZEN MODELS · TEST SET ONLY</div></div>
<div class='hero'>{_ART}<div class='txt'><div class='eyebrow'>MACHINE LEARNING PROJECT · HEMOBP DATASET</div>
<h1>Intradialytic Hypotension Prediction</h1>
<p>Will a dialysis patient's systolic blood pressure drop below 90 mmHg in the next 60 minutes? The system reads the
previous 90 minutes, groups sessions into BP patterns (phenotypes), calibrates its risk, and answers <b>"unsure"</b>
when it should not be trusted, even when readings are missing.</p>
<span class='badge p'>LIVE INFERENCE</span><span class='badge'>1,072-PATIENT PUBLIC DATASET · 300 SAMPLED</span>
<span class='badge'>SKLEARN · XGBOOST · GRU · CONFORMAL</span></div></div>
""", unsafe_allow_html=True)

import streamlit.components.v1 as components
_JS = """<script>
(function(){
 try{
  const P=window.parent, d=P.document, FX=__FX__;
  const COL={dark:{grid:'#ffffff0d',glow:'#ff5a1f26',glow2:'#ff5a1f16',spot:'#ff5a1f2e'},
             light:{grid:'#0000000d',glow:'#ff5a1f24',glow2:'#ff5a1f14',spot:'#ff5a1f26'}};
  const detect=()=>{const el=d.querySelector('.stApp')||d.body; const m=(P.getComputedStyle(el).color||'').match(/[0-9.]+/g);
    if(!m||m.length<3) return null; return (0.299*m[0]+0.587*m[1]+0.114*m[2])>140?'dark':'light';};
  let layers=null;
  const mk=(id)=>{let e=d.getElementById(id); if(!e){e=d.createElement('div'); e.id=id; d.body.prepend(e);} return e;};
  const base='position:fixed;z-index:-1;pointer-events:none;will-change:transform;';
  const paint=(th)=>{ if(!FX) return; const c=COL[th];
    layers.grid.style.cssText=base+'inset:-80px;background-image:linear-gradient('+c.grid+' 1px,transparent 1px),linear-gradient(90deg,'+c.grid+' 1px,transparent 1px);background-size:64px 64px;';
    layers.glow.style.cssText=base+'width:950px;height:950px;left:52%;top:-380px;background:radial-gradient(circle,'+c.glow+' 0%,transparent 62%);';
    layers.glow2.style.cssText=base+'width:700px;height:700px;left:-220px;bottom:-320px;background:radial-gradient(circle,'+c.glow2+' 0%,transparent 62%);';
    layers.spot.style.cssText=base+'width:520px;height:520px;left:0;top:0;margin:-260px 0 0 -260px;background:radial-gradient(circle,'+c.spot+' 0%,transparent 65%);';};
  if(FX){layers={grid:mk('px-grid'),glow:mk('px-glow'),glow2:mk('px-glow2'),spot:mk('px-spot')};}
  const apply=()=>{const th=detect(); if(th&&d.documentElement.getAttribute('data-idh')!==th){d.documentElement.setAttribute('data-idh',th); paint(th);} };
  apply();
  if(P.__idhPx){ if(FX&&layers){paint(d.documentElement.getAttribute('data-idh')||'dark');} return; }
  P.__idhPx=true;
  setInterval(apply,400);
  if(!FX) return;
  let sy=0,mx=0,my=0,cx=-999,cy=-999,tick=false;
  const upd=()=>{tick=false;
    layers.grid.style.transform='translate3d('+(mx*-30)+'px,'+(((-sy*0.12)%64)+my*-30)+'px,0)';
    layers.glow.style.transform='translate3d('+(mx*-120)+'px,'+(-sy*0.22+my*-90)+'px,0)';
    layers.glow2.style.transform='translate3d('+(mx*70)+'px,'+(-sy*0.10+my*50)+'px,0)';
    layers.spot.style.transform='translate3d('+cx+'px,'+cy+'px,0)';
    d.documentElement.style.setProperty('--mx',mx.toFixed(3)); d.documentElement.style.setProperty('--my',my.toFixed(3));};
  const req=()=>{if(!tick){tick=true;P.requestAnimationFrame(upd);}};
  d.addEventListener('scroll',(e)=>{const t=e.target; sy=(t&&t.scrollTop!==undefined)?t.scrollTop:P.scrollY; req();},{passive:true,capture:true});
  d.addEventListener('mousemove',(e)=>{mx=e.clientX/P.innerWidth-.5; my=e.clientY/P.innerHeight-.5; cx=e.clientX; cy=e.clientY; req();},{passive:true});
 }catch(err){}
})();
</script>"""
_JS = _JS.replace("__FX__", "false" if st.query_params.get("fx", "1") == "0" else "true")
components.html(_JS, height=0)

tabs = st.tabs(["How it works", "Phenotypes", "Session replay", "What-if (live model)", "Missingness lab", "Model report"])


def scen_slice(mid, pat, r, s):
    d = preds[(preds.model_id == mid) & (preds.missing_pattern == pat)]
    d = d[np.isclose(d.missing_rate, r)]
    return d[d.seed == s]


cur = scen_slice(model_id, pattern, rate, seed).copy()
sz, i1 = decide(cur["prob_cal"].to_numpy(), model_id, mode)
cur["set_size"], cur["inc1"] = sz, i1

# ================================================================= TAB 0: How it works
with tabs[0]:
    comp0 = scen_slice("xgb_no_pheno", "complete", 0.0, -1)
    L, R = st.columns([3, 2])
    with L:
        st.markdown("<div class='sect'>The whole system in 7 steps</div>", unsafe_allow_html=True)
        steps = [
            ("01","Data", "HEMOBP: BP readings (SBP, DBP, MAP) plus machine settings (UF, blood flow, temperature, "
                         "conductivity) from hemodialysis sessions. Readings come every 15 to 30 min, so data is <b>sparse</b>."),
            ("02","Anchors and label", "Every reading with SBP ≥ 90 is an <b>anchor</b> ('now'). Label = 1 if SBP < 90 "
                                      "appears in the next 60 min. Features use only the previous 90 min (no future leakage)."),
            ("03","Phenotypes (unsupervised)", "K-means (K = 3, compared with GMM) groups sessions into 3 recurring BP patterns. Each anchor gets "
                                              "'which pattern is this session like' plus the patient's earlier sessions."),
            ("04","Prediction (supervised)", "Logistic Regression, Random Forest, XGBoost and a small GRU predict the "
                                            "low-BP event, with and without phenotype features (ablation)."),
            ("05","Calibration", "Platt scaling makes probabilities honest: '20% risk' should mean about 20 of 100."),
            ("06","Abstention (conformal)", "Prediction sets with a 90% coverage target. If the set is empty or has both "
                                           "classes, the model answers <b>UNSURE</b>. Class-conditional version fixes rare-event behaviour."),
            ("07","Missingness test", "10 to 30% of earlier readings are removed (random, block, reduced frequency) to see "
                                     "how each model and the abstention rule cope."),
        ]
        for n_, t, d in steps:
            st.markdown(f"<div class='step'><div class='n'>{n_}</div><div><b>{t}</b><br><span>{d}</span></div></div>",
                        unsafe_allow_html=True)
    with R:
        st.markdown("<div class='sect'>Key numbers · test set</div>", unsafe_allow_html=True)
        k1, k2 = st.columns(2)
        with k1:
            kpi("Test anchors", f"{len(comp0):,}", f"{comp0.pid.nunique()} unseen patients")
        with k2:
            kpi("Event rate", f"{comp0.label.mean() * 100:.1f}%", "rare event")
        st.write("")
        k3, k4 = st.columns(2)
        with k3:
            kpi("AUROC (XGBoost)", f"{roc_auc_score(comp0.label, comp0.prob):.2f}", "ranking quality")
        with k4:
            kpi("AUPRC (XGBoost)", f"{average_precision_score(comp0.label, comp0.prob):.2f}",
                f"~{average_precision_score(comp0.label, comp0.prob) / comp0.label.mean():.0f}x the base rate")
        st.markdown("<div class='sect'>What we found</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='note'><span class='tag' style='color:{GREEN}'>● WORKS</span><br>Models rank risk well (AUROC ≈ 0.82); sbp_min (lowest SBP in the "
                    "window) is the strongest signal.</div>", unsafe_allow_html=True)
        st.write("")
        st.markdown(f"<div class='note'><span class='tag' style='color:{AMBER}'>● NOT PROVEN</span><br>Phenotype features did not give a statistically clear gain "
                    "(CIs include zero). GRU was not better than tree models.</div>", unsafe_allow_html=True)
        st.write("")
        st.markdown(f"<div class='note'><span class='tag' style='color:{RED}'>● SURPRISE</span><br>Removing 30% of readings lowered AUPRC only ~0.01 and "
                    "abstention did <i>not</i> rise. Standard conformal never flagged positives (recall 0); the "
                    "class-conditional version did (recall ≈ 0.68), but positive coverage on new patients was ~0.75 to 0.80, "
                    "below the 0.90 target.</div>", unsafe_allow_html=True)


# ================================================================= TAB 1: Phenotypes (clustering)
with tabs[1]:
    prof = pd.read_csv(W / "results" / "pheno_profiles_km.csv")
    smp = pd.read_csv(W / "results" / "pheno_sessions_sample.csv")
    stab = pd.read_csv(W / "results" / "cluster_stability_table.csv")
    ksel = pd.read_csv(W / "results" / "k_selection_table.csv")
    ci = pd.read_csv(W / "results" / "k10_patient_bootstrap_ci.csv")
    val = pd.read_csv(W / "results" / "k5_phenotype_ablation.csv")
    PC = [BLUE, ACCENT, "#8d93a7"]
    NAMES = ["P0 · Low BP", "P1 · Falling BP", "P2 · High and stable"]

    st.markdown("<div class='sect'>Unsupervised step: grouping dialysis sessions into BP patterns</div>", unsafe_allow_html=True)
    st.markdown("<div class='note'>Each session is described by 7 numbers (mean SBP, SBP spread, mean DBP, pulse pressure, "
                "SBP change first to last, SBP slope, mean UF). <b>K-means with K = 3</b> groups the sessions; every anchor then "
                "gets soft membership scores (<code>cur_p0..p2</code>) plus the patient's earlier-session mix (<code>prev_mix_p0..p2</code>). "
                "Scaling and clustering were fitted on <b>training sessions only</b> (52,808 sessions in total). "
                "The names below are our own description of what each group looks like.</div>", unsafe_allow_html=True)
    st.write("")
    c = st.columns(3)
    for i, r in prof.iterrows():
        with c[i]:
            kpi(NAMES[i], f"{r.share_pct:.1f}% of sessions", f"{int(r.n_sessions):,} sessions · mean SBP {r.sbp_mean:.0f} mmHg", PC[i])
    st.write("")
    L, R = st.columns([1.1, 1])
    with L:
        st.markdown("<div class='sect'>Phenotype profiles (real averages)</div>", unsafe_allow_html=True)
        show = prof.set_index("phenotype")[["sbp_mean", "sbp_std", "dbp_mean", "pp_mean", "sbp_change", "sbp_slope10",
                                            "uf_mean", "n_obs"]].round(2)
        show.columns = ["SBP mean", "SBP std", "DBP mean", "Pulse pressure", "SBP change", "SBP slope /10min", "UF mean", "Readings/session"]
        st.dataframe(show.T, width="stretch")
        st.caption("P1 is the 'dropping' pattern: SBP falls about 39 mmHg over the session. P0 sits low from the start. "
                   "P2 is high and stable.")
    with R:
        st.markdown("<div class='sect'>Sessions in 2D (PCA of the 7 features, 4,000 random sessions)</div>", unsafe_allow_html=True)
        f = go.Figure()
        for k in range(3):
            d_ = smp[smp.cluster == k]
            f.add_trace(go.Scatter(x=d_.pc1, y=d_.pc2, mode="markers", name=NAMES[k],
                                   marker=dict(size=4, color=PC[k], opacity=.6)))
        f.update_layout(xaxis_title="PC1", yaxis_title="PC2")
        st.plotly_chart(dark(f, 330), width="stretch")
    L, R = st.columns(2)
    with L:
        st.markdown("<div class='sect'>How often did SBP later fall below 90? (by phenotype)</div>", unsafe_allow_html=True)
        f = go.Figure(go.Bar(x=NAMES, y=prof.event_rate_pct, marker_color=PC,
                             text=[f"{v:.2f}%" for v in prof.event_rate_pct], textposition="outside"))
        f.update_layout(yaxis_title="anchors followed by SBP < 90 (%)", yaxis_range=[0, prof.event_rate_pct.max() * 1.25])
        st.plotly_chart(dark(f, 320), width="stretch")
        st.caption("Descriptive only: sessions are grouped using the complete session, while the model sees only readings up "
                   "to 'now'. The pattern is clear (P2 almost never drops), but it is already visible in sbp_min and sbp_0.")
    with R:
        st.markdown("<div class='sect'>Why K-means with K = 3? (stability check)</div>", unsafe_allow_html=True)
        k3 = stab[stab.k == 3].sort_values("mean_ARI", ascending=False)
        f = go.Figure(go.Bar(x=k3.method, y=k3.mean_ARI, marker_color=[ACCENT if m == "KMeans" else "#8d93a7" for m in k3.method],
                             text=[f"{v:.2f}" for v in k3.mean_ARI], textposition="outside"))
        f.update_layout(yaxis_title="mean ARI over resamples (higher = more stable)", yaxis_range=[0, 1])
        st.plotly_chart(dark(f, 320), width="stretch")
        sil = ksel[ksel.k == 3].iloc[0]
        st.caption(f"K-means (K = 3) was the most stable at K = 3 (ARI {k3.mean_ARI.iloc[0]:.2f}); full-covariance GMM found a tiny "
                   f"{sil['gmm_min_cluster_%']:.1f}% group but was unstable (ARI {k3[k3.method == 'GMM-full'].mean_ARI.iloc[0]:.2f}). "
                   f"K-means silhouette at K = 3: {sil.km_silhouette:.2f}.")

    st.markdown("<div class='sect'>Did the phenotype features help prediction? (ablation)</div>", unsafe_allow_html=True)
    rows = []
    for m_, nm in [("lr", "Logistic Regression"), ("rf", "Random Forest"), ("xgb", "XGBoost"), ("gru", "GRU")]:
        r_ = ci[ci.statistic == f"dAUPRC|{m_}|pheno_minus_no_pheno|complete"].iloc[0]
        vv = val[val.Model == nm].iloc[0]
        rows.append(dict(model=nm, test=r_.estimate, lo=r_.ci_low, hi=r_.ci_high, valid=vv.AUPRC_Change))
    ab = pd.DataFrame(rows)
    f = go.Figure()
    f.add_trace(go.Bar(x=ab.model, y=ab.test, name="Test: AUPRC change (95% CI)", marker_color=ACCENT,
                       error_y=dict(type="data", symmetric=False, array=ab.hi - ab.test, arrayminus=ab.test - ab.lo)))
    f.add_trace(go.Bar(x=ab.model, y=ab.valid, name="Validation: AUPRC change", marker_color="#8d93a7"))
    f.add_hline(y=0, line_color=GREY)
    f.update_layout(barmode="group", yaxis_title="AUPRC with phenotype minus without")
    st.plotly_chart(dark(f, 340), width="stretch")
    st.markdown(f"<div class='note'><span class='tag' style='color:{AMBER}'>● VERDICT</span><br>Phenotype features did <b>not</b> give a "
                "clear gain. On the test set every 95% confidence interval for the change includes zero, and the sign differs "
                "across models (it goes up for LR, RF, GRU and down for XGBoost). Validation shows the same mixed picture. "
                "The phenotype is real (see the event rates above) but it mostly repeats what features such as sbp_min "
                "already tell the model.</div>", unsafe_allow_html=True)

# ================================================================= TAB 1: Replay
with tabs[2]:
    test_pids = sorted(preds[preds.missing_pattern == "complete"].pid.unique())
    a_test = anchors[anchors.pid.isin(test_pids)]
    ss = a_test.groupby("session_id").agg(n_pos=("label", "sum"), n=("label", "size")).reset_index()
    ss = ss[ss.n >= 3].sort_values(["n_pos", "n"], ascending=False)
    labels = {r.session_id: f"{r.session_id}  ·  {int(r.n_pos)} low-BP events · {r.n} anchors" for r in ss.itertuples()}
    sid = st.selectbox("Choose a test session", list(labels), format_func=labels.get)
    obs = load_obs()
    so = obs[obs.session_id == sid].sort_values("t")
    sa = a_test[a_test.session_id == sid].sort_values("t")
    sp = cur[cur.anchor_id.isin(sa.anchor_id)].merge(sa[["anchor_id", "t"]], on="anchor_id").sort_values("t").reset_index(drop=True)
    if sp.empty:
        st.warning("No predictions for this session in the chosen scenario.")
    else:
        idx = st.slider("Move 'now' along the session", 0, len(sp) - 1, 0)
        r = sp.iloc[idx]
        t0 = float(r.t)
        removed_ids = set()
        if pattern != "complete":
            rem = load_removed()
            rem = rem[(rem.pattern == pattern) & np.isclose(rem.rate, rate) & (rem.seed == seed)
                      & (rem.anchor_id == int(r.anchor_id))]
            removed_ids = set(rem.b_id)
        so = so.assign(removed=so.obs_id.isin(removed_ids))
        keep, gone = so[~so.removed], so[so.removed]

        v, vcol = verdict(int(r.set_size), bool(r.inc1))
        thr = FROZEN[model_id]["threshold"]
        c = st.columns(5)
        with c[0]:
            kpi("Calibrated risk (next 60 min)", f"{r.prob_cal * 100:.1f}%", f"raw score {r.prob:.2f}")
        with c[1]:
            kpi("Threshold rule", "ALERT" if r.pred_thr else "no alert", f"cut-off {thr:.2f}", RED if r.pred_thr else GREEN)
        with c[2]:
            kpi(f"Conformal ({mode})", v, "set size " + str(int(r.set_size)), vcol)
        with c[3]:
            kpi("What really happened", "SBP fell < 90" if r.label == 1 else "no drop", "next 60 min",
                RED if r.label == 1 else GREEN)
        with c[4]:
            n_in = int(((keep.t >= t0 - 90) & (keep.t <= t0)).sum())
            n_all = int(((so.t >= t0 - 90) & (so.t <= t0)).sum())
            kpi("Readings in window", f"{n_in}", f"of {n_all} originally")
        st.write("")

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.06,
                            subplot_titles=["Systolic BP (what the model sees)", "Model risk at every anchor"])
        fig.add_vrect(x0=t0 - 90, x1=t0, fillcolor=BLUE, opacity=0.10, line_width=0, row=1, col=1)
        fig.add_vrect(x0=t0, x1=t0 + 60, fillcolor=AMBER, opacity=0.10, line_width=0, row=1, col=1)
        fig.add_hline(y=90, line_dash="dash", line_color=RED, row=1, col=1)
        fig.add_trace(go.Scatter(x=so.t, y=so.sbp, mode="lines", line=dict(color="rgba(140,146,160,.55)"), name="all readings"), row=1, col=1)
        fig.add_trace(go.Scatter(x=keep.t, y=keep.sbp, mode="markers", marker=dict(size=9, color="#8d93a3", line=dict(width=1, color="rgba(140,146,160,.9)")),
                                 name="readings used"), row=1, col=1)
        if len(gone):
            fig.add_trace(go.Scatter(x=gone.t, y=gone.sbp, mode="markers", marker=dict(size=11, color=RED, symbol="x"),
                                     name="removed (missing)"), row=1, col=1)
        nowy = so.loc[so.t == t0, "sbp"]
        if len(nowy):
            fig.add_trace(go.Scatter(x=[t0], y=[nowy.iloc[0]], mode="markers",
                                     marker=dict(size=16, color=ACCENT, line=dict(width=2, color="#ffffff")), name="now"),
                          row=1, col=1)
        colors = [RED if (s == 1 and i) else (GREEN if s == 1 else AMBER) for s, i in zip(sp.set_size, sp.inc1)]
        fig.add_trace(go.Bar(x=sp.t, y=sp.prob_cal * 100, marker_color=colors, name="risk %",
                             hovertemplate="t=%{x} min<br>risk=%{y:.1f}%<extra></extra>", width=8), row=2, col=1)
        ev = sp[sp.label == 1]
        if len(ev):
            fig.add_trace(go.Scatter(x=ev.t, y=[max(sp.prob_cal.max() * 100, 5) * 1.12] * len(ev), mode="markers",
                                     marker=dict(symbol="diamond", size=10, color=RED), name="event followed"), row=2, col=1)
        fig.add_vline(x=t0, line_color=ACCENT, line_width=2, row=2, col=1)
        fig.update_yaxes(title_text="SBP (mmHg)", row=1, col=1)
        fig.update_yaxes(title_text="risk (%)", row=2, col=1)
        fig.update_xaxes(title_text="minutes since session start", row=2, col=1)
        st.plotly_chart(dark(fig, 520), width="stretch")
        st.caption("Bars: red = ALERT, amber = UNSURE, green = confident 'no drop'. Diamonds mark anchors that were "
                   "really followed by SBP < 90.")
        st.markdown("<div class='sect'>Event log</div>", unsafe_allow_html=True)
        lines = []
        for rr in sp.iloc[max(0, idx - 5): idx + 1].itertuples():
            if rr.set_size == 1 and rr.inc1:
                lv, cl = "ALERT", "alert"
            elif rr.set_size != 1:
                lv, cl = "UNSURE", "warn"
            else:
                lv, cl = "OK", "ok"
            tail = "  <span class='alert'>-> SBP &lt; 90 followed</span>" if rr.label == 1 else ""
            lines.append(f"<span class='ts'>[t={int(rr.t):>3} min]</span> <span class='{cl}'>{lv:<6}</span> "
                         f"risk {rr.prob_cal * 100:5.1f}% · threshold {'ALERT' if rr.pred_thr else 'no alert'}{tail}")
        st.markdown("<div class='logbox'>" + "<br>".join(lines) + "</div>", unsafe_allow_html=True)

# ================================================================= TAB 2: What-if
with tabs[3]:
    st.markdown("#### Type your own readings and run the frozen model live")
    st.caption("Uses the frozen no-phenotype models, Platt calibrator and conformal cut-offs. Phenotype models need "
               "earlier-session history, so they are not available here. The LAST row is 'now' and needs SBP ≥ 90.")
    models, cal, fr = load_models()
    live_mid = st.selectbox("Live model", list(models), index=2, format_func=nice, key="live_model")
    default = pd.DataFrame({
        "t": [5, 35, 65, 95, 125], "sbp": [140, 132, 124, 116, 108], "dbp": [80, 76, 72, 70, 66],
        "uf": [0.2, 0.4, 0.6, 0.8, 1.0], "blood_flow": [250] * 5, "temp": [36.0] * 5, "conductivity": [14.0] * 5})
    df = st.data_editor(default, num_rows="dynamic", width="stretch", key="editor")
    if st.button("Predict", type="primary"):
        df = df.dropna().sort_values("t").reset_index(drop=True)
        if len(df) < 1 or df.sbp.iloc[-1] < 90:
            st.error("Need at least one reading and the last SBP must be ≥ 90.")
        else:
            o = df.copy()
            o["map"] = (o.sbp + 2 * o.dbp) / 3
            o["obs_id"] = np.arange(len(o))
            o["pid"], o["session_id"] = "live", "live_1"
            pr = F.make_pairs(o, anchor_ids=[int(o.obs_id.iloc[-1])])
            X = F.build_features(F.history(pr))
            raw = models[live_mid].predict_proba(X[FEATURES])[:, 1]
            pc = cc.apply_platt(cal[live_mid], raw)
            s_, i_ = decide(pc, live_mid, mode)
            v, vcol = verdict(int(s_[0]), bool(i_[0]))
            thr = fr[live_mid]["threshold"]
            c = st.columns(4)
            with c[0]:
                kpi("Calibrated risk", f"{pc[0] * 100:.1f}%", "next 60 min")
            with c[1]:
                kpi("Raw score", f"{raw[0]:.2f}", f"cut-off {thr:.2f}")
            with c[2]:
                kpi("Threshold rule", "ALERT" if raw[0] >= thr else "no alert", "", RED if raw[0] >= thr else GREEN)
            with c[3]:
                kpi(f"Conformal ({mode})", v, "", vcol)
            g = go.Figure(go.Scatter(x=df.t, y=df.sbp, mode="lines+markers", line=dict(color=BLUE), name="SBP"))
            g.add_hline(y=90, line_dash="dash", line_color=RED)
            g.update_layout(xaxis_title="minutes", yaxis_title="SBP (mmHg)")
            st.plotly_chart(dark(g, 280), width="stretch")
            with st.expander("Features computed from your readings"):
                st.dataframe(X[FEATURES].T.rename(columns={X.index[0]: "value"}))
            if int(X["n_hist"].iloc[0]) <= 2:
                st.info("Only a few readings in the 90-min window: this is exactly the sparse-data case the project studies.")

# ================================================================= TAB 3: Missingness
with tabs[4]:
    st.markdown("#### What happens when earlier readings go missing?")

    @st.cache_data(show_spinner="Computing metrics for every scenario...")
    def scenario_table(mode_):
        rows = []
        for (mid, pat, rt, sd), d in preds.groupby(["model_id", "missing_pattern", "missing_rate", "seed"], observed=True):
            if len(d) == 0:
                continue
            y = d.label.to_numpy()
            s_, i_ = decide(d.prob_cal.to_numpy(), mid, mode_)
            rows.append(dict(model_id=mid, pattern=pat, rate=float(rt), seed=int(sd),
                             AUPRC=average_precision_score(y, d.prob), AUROC=roc_auc_score(y, d.prob),
                             abstention=float((s_ != 1).mean()), alerts=float(((s_ == 1) & i_).mean())))
        return pd.DataFrame(rows)

    tbl = scenario_table(mode)
    sel = st.multiselect("Models to compare", MODEL_IDS,
                         default=["xgb_no_pheno", "xgb_with_pheno", "gru_no_pheno", "gru_with_pheno"], format_func=nice)
    metric = st.radio("Metric", ["AUPRC", "AUROC", "abstention"], horizontal=True)
    fig = make_subplots(rows=1, cols=3, subplot_titles=["random", "block", "reduced_freq"], shared_yaxes=True)
    comp = tbl[tbl.pattern == "complete"].set_index("model_id")[metric]
    pal = [ACCENT, "#8d93a3", BLUE, GREEN, AMBER, GREY, "#ffb08a", "#9aa0ad"]
    for j, pat in enumerate(["random", "block", "reduced_freq"], start=1):
        for k, mid in enumerate(sel):
            g = tbl[(tbl.model_id == mid) & (tbl.pattern == pat)].groupby("rate")[metric].mean()
            xs = [0.0] + list(g.index)
            ys = [comp[mid]] + list(g.values)
            fig.add_trace(go.Scatter(x=[x * 100 for x in xs], y=ys, mode="lines+markers", name=nice(mid),
                                     legendgroup=mid, showlegend=(j == 1),
                                     line=dict(color=pal[MODEL_IDS.index(mid) % len(pal)])), row=1, col=j)
        fig.update_xaxes(title_text="% readings removed", row=1, col=j)
    fig.update_yaxes(title_text=metric, row=1, col=1)
    st.plotly_chart(dark(fig, 400), width="stretch")
    st.caption("Test set only. Mean of seeds 42 and 43. Losing 30% of readings costs roughly 0.003 to 0.011 AUPRC: small, and in several cases its bootstrap CI excludes zero. Differences between models stay inside the CIs.")
    here = tbl[(tbl.model_id == model_id) & (tbl.pattern == pattern) & np.isclose(tbl.rate, rate) & (tbl.seed == seed)]
    if len(here):
        h = here.iloc[0]
        c = st.columns(4)
        with c[0]:
            kpi("AUPRC", f"{h.AUPRC:.3f}", f"{nice(model_id)}")
        with c[1]:
            kpi("AUROC", f"{h.AUROC:.3f}", f"{pattern} {int(rate * 100)}%")
        with c[2]:
            kpi("Abstention", f"{h.abstention * 100:.1f}%", f"{mode} conformal", AMBER)
        with c[3]:
            kpi("Alerts", f"{h.alerts * 100:.1f}%", "of anchors", RED)

# ================================================================= TAB 4: Report
with tabs[5]:
    comp = scen_slice(model_id, "complete", 0.0, -1)
    y = comp.label.to_numpy()
    base = y.mean()
    tp = int(((comp.pred_thr == 1) & (y == 1)).sum()); fp = int(((comp.pred_thr == 1) & (y == 0)).sum())
    fn = int(((comp.pred_thr == 0) & (y == 1)).sum()); tn = int(((comp.pred_thr == 0) & (y == 0)).sum())
    prec, rec, acc = tp / max(tp + fp, 1), tp / max(tp + fn, 1), (tp + tn) / len(y)
    st.markdown(f"#### Report card · {nice(model_id)} · test set, complete history")
    c = st.columns(6)
    items = [("AUROC", f"{roc_auc_score(y, comp.prob):.3f}", "ranking"), ("AUPRC", f"{average_precision_score(y, comp.prob):.3f}", f"base rate {base * 100:.1f}%"),
             ("Recall", f"{rec:.2f}", "events caught"), ("Precision", f"{prec:.2f}", f"lift {prec / base:.1f}x"),
             ("Accuracy", f"{acc:.3f}", f"'always no' = {1 - base:.3f}"), ("Events", f"{int(y.sum()):,}", f"of {len(y):,} anchors")]
    for col_, (k, v, s) in zip(c, items):
        with col_:
            kpi(k, v, s)
    st.caption("Accuracy is misleading for a rare event, so AUPRC and the alert budget are the headline metrics.")
    L, R = st.columns(2)
    with L:
        bins = pd.qcut(comp.prob_cal, 10, duplicates="drop")
        rel = comp.groupby(bins, observed=True).agg(pred=("prob_cal", "mean"), obs=("label", "mean"))
        f2 = go.Figure()
        f2.add_trace(go.Scatter(x=[0, rel.pred.max()], y=[0, rel.pred.max()], mode="lines", line=dict(dash="dash", color=GREY), name="perfect"))
        f2.add_trace(go.Scatter(x=rel.pred, y=rel.obs, mode="lines+markers", line=dict(color=ACCENT), name="model"))
        f2.update_layout(title="Reliability (calibrated)", xaxis_title="predicted risk", yaxis_title="observed rate")
        st.plotly_chart(dark(f2, 330), width="stretch")
    with R:
        order = comp.sort_values("prob_cal", ascending=False).label.to_numpy()
        ks = np.arange(1, 31); n = len(order)
        pk = [order[: max(int(n * k / 100), 1)].mean() for k in ks]
        rk = [order[: max(int(n * k / 100), 1)].sum() / order.sum() for k in ks]
        f3 = go.Figure()
        f3.add_trace(go.Scatter(x=ks, y=pk, name="precision", line=dict(color=AMBER)))
        f3.add_trace(go.Scatter(x=ks, y=rk, name="recall", line=dict(color=BLUE)))
        f3.add_hline(y=base, line_dash="dash", line_color=GREY, annotation_text="base rate")
        f3.update_layout(title="Alert budget: review only the top X% of risks", xaxis_title="% of anchors flagged", yaxis_title="value")
        st.plotly_chart(dark(f3, 330), width="stretch")
    th = st.slider("Try a threshold on calibrated risk", 0.01, 0.60, 0.10, 0.01)
    a_ = comp.prob_cal >= th
    tp2 = int((a_ & (y == 1)).sum()); fp2 = int((a_ & (y == 0)).sum()); fn2 = int((~a_ & (y == 1)).sum())
    st.markdown(f"<div class='note'>Alerts: <b>{int(a_.sum()):,}</b> ({a_.mean() * 100:.1f}% of anchors) · precision "
                f"<b>{tp2 / max(tp2 + fp2, 1):.2f}</b> · recall <b>{tp2 / max(tp2 + fn2, 1):.2f}</b></div>", unsafe_allow_html=True)
    st.markdown("##### All 8 models side by side (frozen threshold)")
    full = pd.read_csv(W / "results" / "k10_final_test_metrics.csv")
    full = full[full.missing_pattern == "complete"].copy()
    full["Accuracy"] = (full.TP + full.TN) / full.n
    st.dataframe(full[["model_id", "AUROC", "AUPRC", "Recall", "Precision", "F1", "Accuracy", "Brier_cal"]]
                 .round(3).set_index("model_id"), width="stretch")
