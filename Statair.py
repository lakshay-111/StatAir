"""
StatAir — Statistical Analysis & Prediction System for AQI in Indian Cities
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Live Source : WAQI API (aqicn.org) — token in .streamlit/secrets.toml
Fallback    : Kaggle city_day.csv  (kaggle.com/datasets/rohanrao/air-quality-data-in-india)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import norm
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import requests
import warnings
warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="StatAir | AQI Analytics",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────
#  CSS
# ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}

.main-header{
  background:linear-gradient(135deg,#0f2027,#203a43,#2c5364);
  padding:2rem 2.5rem;border-radius:16px;margin-bottom:1.5rem;color:white;
}
.main-header h1{font-size:2.8rem;font-weight:700;margin:0;letter-spacing:-1px;}
.main-header p{font-size:1rem;opacity:.8;margin:.3rem 0 0;}

.metric-card{
  background:white;border:1px solid #e5e7eb;border-radius:12px;
  padding:1.2rem 1.5rem;box-shadow:0 1px 6px rgba(0,0,0,.06);text-align:center;
}
.metric-card .label{font-size:.78rem;color:#6b7280;font-weight:600;
  text-transform:uppercase;letter-spacing:.5px;}
.metric-card .value{font-size:2rem;font-weight:700;color:#111827;line-height:1.1;}
.metric-card .sub{font-size:.8rem;color:#9ca3af;margin-top:2px;}

.section-header{
  font-size:1.3rem;font-weight:700;color:#111827;
  border-left:4px solid #2c5364;padding-left:.75rem;margin:1.5rem 0 1rem;
}
.result-box{
  background:#f0f9ff;border:1px solid #bae6fd;border-radius:10px;
  padding:1rem 1.5rem;margin-top:1rem;
}
.result-box h4{color:#0369a1;font-size:1rem;margin:0 0 .5rem;}
.result-box p{color:#1e3a5f;font-size:.92rem;margin:0;line-height:1.6;}

.verdict-pass{background:#f0fdf4;border:1px solid #86efac;
  border-radius:10px;padding:1rem 1.5rem;margin-top:1rem;}
.verdict-pass h4{color:#16a34a;}
.verdict-fail{background:#fff1f2;border:1px solid #fda4af;
  border-radius:10px;padding:1rem 1.5rem;margin-top:1rem;}
.verdict-fail h4{color:#dc2626;}

.agg-pill{
  display:inline-block;background:#f1f5f9;border:1px solid #cbd5e1;
  border-radius:20px;padding:.25rem .85rem;font-size:.78rem;
  color:#334155;font-weight:600;margin-left:.5rem;
}
.badge-live{background:#ecfdf5;border:1px solid #6ee7b7;border-radius:8px;
  padding:.4rem 1rem;font-size:.82rem;color:#065f46;font-weight:600;
  display:inline-block;margin-bottom:1rem;}
.badge-kaggle{background:#eff6ff;border:1px solid #93c5fd;border-radius:8px;
  padding:.4rem 1rem;font-size:.82rem;color:#1d4ed8;font-weight:600;
  display:inline-block;margin-bottom:1rem;}
.badge-warn{background:#fffbeb;border:1px solid #fcd34d;border-radius:8px;
  padding:.4rem 1rem;font-size:.82rem;color:#92400e;font-weight:600;
  display:inline-block;margin-bottom:1rem;}
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────
#  CONSTANTS
# ──────────────────────────────────────────────────────────────
INDIAN_CITIES = [
    "Delhi","Mumbai","Bengaluru","Kolkata","Chennai",
    "Hyderabad","Pune","Ahmedabad","Jaipur","Lucknow",
    "Kanpur","Nagpur","Surat","Patna","Agra",
    "Bhopal","Visakhapatnam","Indore","Vadodara","Coimbatore",
]

WAQI_POLL_MAP = {"pm25":"PM2_5","pm10":"PM10","no2":"NO2","so2":"SO2","co":"CO","o3":"O3"}
POLL_COLS_ALL = ["PM2_5","PM10","NO2","SO2","CO","O3"]
WAQI_BASE     = "https://api.waqi.info"

COLORS     = ["#2c5364","#e67e22","#27ae60","#e74c3c","#8e44ad","#2980b9",
              "#16a085","#d35400","#1abc9c","#2c3e50"]
AQI_CATS   = ["Good","Satisfactory","Moderate","Poor","Very Poor","Severe"]
AQI_COLORS = ["#27ae60","#2ecc71","#f39c12","#e67e22","#e74c3c","#8e44ad"]

AGG_OPTIONS = ["Average AQI", "Maximum AQI", "Median AQI"]
AGG_FUNC_MAP = {
    "Average AQI": "mean",
    "Maximum AQI": "max",
    "Median AQI" : "median",
}

# ──────────────────────────────────────────────────────────────
#  LOAD WAQI TOKEN
# ──────────────────────────────────────────────────────────────
try:
    WAQI_TOKEN = st.secrets["WAQI_TOKEN"]
except (KeyError, FileNotFoundError):
    WAQI_TOKEN = None

# ──────────────────────────────────────────────────────────────
#  HELPERS — AQI
# ──────────────────────────────────────────────────────────────
def aqi_cat(v: float) -> str:
    if   v <= 50:  return "Good"
    elif v <= 100: return "Satisfactory"
    elif v <= 200: return "Moderate"
    elif v <= 300: return "Poor"
    elif v <= 400: return "Very Poor"
    else:          return "Severe"


def add_meta(df: pd.DataFrame) -> pd.DataFrame:
    """Add AQI (if missing), AQI_Category, Pollution_Level columns."""
    poll_present = [c for c in POLL_COLS_ALL if c in df.columns]
    if "AQI" not in df.columns or df["AQI"].isna().all():
        w = dict(PM2_5=0.35,PM10=0.22,NO2=0.15,SO2=0.10,CO=0.10,O3=0.08)
        df["AQI"] = df.apply(
            lambda r: round(min(max(sum(
                r.get(c,0)*wt*(20 if c=="CO" else 1)
                for c,wt in w.items()
                if c in poll_present and not pd.isna(r.get(c,np.nan))
            ),0),500),2), axis=1,
        )
    df["AQI"]             = pd.to_numeric(df["AQI"], errors="coerce").round(2)
    df["AQI_Category"]    = df["AQI"].apply(aqi_cat)
    df["Pollution_Level"] = np.where(
        df["AQI"] > df["AQI"].median(), "High-Pollution", "Low-Pollution"
    )
    return df


# ══════════════════════════════════════════════════════════════
#  ★  CORE AGGREGATION FUNCTION
#
#  get_city_aqi(df, method)
#  ─────────────────────────────────────────────────────────────
#  • df     : raw station-level DataFrame with columns [City, AQI, PM2_5, …]
#  • method : one of "Average AQI" | "Maximum AQI" | "Median AQI"
#
#  Returns a city-level DataFrame (one row per city) with:
#    City, AQI, PM2_5, PM10, NO2, SO2, CO, O3,
#    AQI_Category, Pollution_Level
#  NaN values are ignored during aggregation.
# ══════════════════════════════════════════════════════════════
def get_city_aqi(df: pd.DataFrame, method: str) -> pd.DataFrame:
    func = AGG_FUNC_MAP.get(method, "mean")          # "mean" | "max" | "median"

    num_cols = [c for c in POLL_COLS_ALL + ["AQI"] if c in df.columns]

    # Aggregate all numeric columns per city using chosen function
    # skipna=True is the default for pandas agg, so NaNs are ignored
    city_df = (
        df.groupby("City")[num_cols]
        .agg(func)
        .reset_index()
    )

    city_df = city_df.round(2)
    city_df = add_meta(city_df)          # recompute AQI_Category & Pollution_Level
    return city_df


# ──────────────────────────────────────────────────────────────
#  WAQI — FETCH MULTIPLE STATIONS PER CITY
# ──────────────────────────────────────────────────────────────
def _fetch_city_stations(city: str, token: str, max_stations: int = 5) -> list:
    """Fetches detailed data for multiple individual stations within a city."""
    records = []
    try:
        # 1. Search for multiple stations matching the city keyword
        search_url = f"{WAQI_BASE}/search/?keyword={city}&token={token}"
        search_resp = requests.get(search_url, timeout=10).json()
        
        if search_resp.get("status") != "ok":
            return records
            
        # Limit to max_stations to avoid hitting API rate limits too heavily
        stations = search_resp.get("data", [])[:max_stations]
        
        # 2. Fetch full pollutant data for each station using its UID
        for st in stations:
            uid = st.get("uid")
            if not uid: 
                continue
            
            feed_url = f"{WAQI_BASE}/feed/@{uid}/?token={token}"
            feed_resp = requests.get(feed_url, timeout=10).json()
            
            if feed_resp.get("status") == "ok":
                d = feed_resp["data"]
                
                row = {
                    "City": city, 
                    "Station": d.get("city", {}).get("name", f"{city} Station {uid}")
                }
                
                # Parse AQI safely
                try:
                    row["AQI"] = float(d.get("aqi"))
                except (ValueError, TypeError):
                    row["AQI"] = np.nan
                
                # Parse specific pollutants
                iaqi = d.get("iaqi", {})
                for wkey, col in WAQI_POLL_MAP.items():
                    val = iaqi.get(wkey, {}).get("v", np.nan)
                    row[col] = float(val) if val not in (None, "") else np.nan
                    
                records.append(row)
    except Exception:
        pass
        
    return records


# ──────────────────────────────────────────────────────────────
#  WAQI — FETCH ALL CITIES  (returns station-level DataFrame)
# ──────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_waqi_raw(token: str) -> pd.DataFrame | None:
    """
    Returns a STATION-LEVEL DataFrame.
    Now collects multiple rows (stations) per city to allow for proper aggregation.
    """
    records  = []
    progress = st.progress(0, text="Connecting to WAQI API (Fetching multiple stations)…")

    for i, city in enumerate(INDIAN_CITIES):
        # Fetch up to 5 stations per city so the aggregator has data to work with
        city_records = _fetch_city_stations(city, token, max_stations=5)
        records.extend(city_records)
        
        progress.progress(
            (i + 1) / len(INDIAN_CITIES),
            text=f"Fetching {city} stations ({i+1}/{len(INDIAN_CITIES)})…"
        )
    progress.empty()

    if len(records) < 5:
        return None

    df = pd.DataFrame(records)

    # Ensure all pollutant columns exist; fill completely missing with NaN
    for c in POLL_COLS_ALL:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")

    return df.round(2)


# ──────────────────────────────────────────────────────────────
#  KAGGLE — LOAD city_day.csv  (already city-level averages)
# ──────────────────────────────────────────────────────────────
def load_kaggle_csv(file_obj) -> pd.DataFrame:
    raw = pd.read_csv(file_obj)
    raw.columns = raw.columns.str.strip()
    rename = {
        "PM2.5":"PM2_5","pm2.5":"PM2_5",
        "PM10":"PM10",  "pm10":"PM10",
        "NO2":"NO2",    "no2":"NO2",
        "SO2":"SO2",    "so2":"SO2",
        "CO":"CO",      "co":"CO",
        "O3":"O3",      "o3":"O3",
        "AQI_Bucket":"AQI_Category",
    }
    raw.rename(columns=rename, inplace=True)
    poll_present = [c for c in POLL_COLS_ALL if c in raw.columns]
    aqi_col      = ["AQI"] if "AQI" in raw.columns else []
    df = raw[["City"] + poll_present + aqi_col].copy()
    df["City"]       = df["City"].astype(str).str.strip()
    df[poll_present] = df[poll_present].apply(pd.to_numeric, errors="coerce")
    # Average across dates → one row per city (already city-level for Kaggle)
    df = df.groupby("City")[poll_present + aqi_col].mean().reset_index()
    df = add_meta(df)
    return df.round(2)


# ──────────────────────────────────────────────────────────────
#  AUTO-LOAD LIVE DATA
# ──────────────────────────────────────────────────────────────
raw_station_df  = None    # station-level (WAQI only)
df_city_default = None    # city-level, default aggregation
source_tag      = None

if WAQI_TOKEN:
    if "waqi_raw" not in st.session_state:
        with st.spinner("🌐 Loading live AQI data from WAQI API…"):
            result = fetch_waqi_raw(WAQI_TOKEN)
            st.session_state["waqi_raw"] = result

    raw_station_df = st.session_state.get("waqi_raw")
    if raw_station_df is not None:
        source_tag = "live"


# ──────────────────────────────────────────────────────────────
#  SIDEBAR
# ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌬️ StatAir")
    st.markdown("---")

    # Live status
    if WAQI_TOKEN:
        if source_tag == "live":
            st.success("🟢 Live WAQI data loaded")
            if st.button("🔄 Refresh Live Data", use_container_width=True):
                st.cache_data.clear()
                for k in ["waqi_raw","kaggle_df"]:
                    st.session_state.pop(k, None)
                st.rerun()
        else:
            st.error("❌ WAQI fetch failed — upload Kaggle CSV")
    else:
        st.warning("⚠️ WAQI token not set in secrets")

    # Kaggle fallback
    st.markdown("---")
    st.markdown("### 📂 Or Upload Kaggle Dataset")
    st.caption("[Download city_day.csv ↗](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india)")
    uploaded = st.file_uploader("📁 city_day.csv", type=["csv"])
    if uploaded:
        try:
            with st.spinner("Parsing Kaggle CSV…"):
                kaggle_df = load_kaggle_csv(uploaded)
                st.session_state["kaggle_df"] = kaggle_df
            st.success(f"✅ {kaggle_df['City'].nunique()} cities loaded")
        except Exception as e:
            st.error(f"❌ Error: {e}")

    # Use Kaggle if uploaded (overrides live)
    if "kaggle_df" in st.session_state:
        raw_station_df = st.session_state["kaggle_df"]
        source_tag     = "kaggle"

    st.markdown("---")

    # ── ★ AGGREGATION SELECTOR ──────────────────────────
    st.markdown("### 📊 AQI Aggregation Method")
    st.caption("How to combine multiple stations per city")
    agg_method = st.selectbox(
        "Select aggregation",
        options=AGG_OPTIONS,
        index=0,
        help=(
            "Average AQI  — mean of all station readings (balanced)\n"
            "Maximum AQI  — worst station in the city (conservative)\n"
            "Median AQI   — middle value, robust to outliers"
        ),
    )

    st.markdown("---")

    # City & significance filters (available only when data loaded)
    if raw_station_df is not None:
        all_cities = sorted(raw_station_df["City"].unique())
        sel_cities = st.multiselect("Filter Cities", all_cities, default=all_cities)
        alpha      = st.slider("Significance Level (α)", 0.01, 0.10, 0.05, 0.01)
        st.info(f"📦 Source cities: {raw_station_df['City'].nunique()}")
    else:
        sel_cities, alpha = [], 0.05

    st.caption("StatAir — QA + CC Combined Project")


# ──────────────────────────────────────────────────────────────
#  HEADER
# ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
  <h1>🌬️ StatAir</h1>
  <p>Statistical Analysis &amp; Prediction System for Air Quality Index in Indian Cities</p>
</div>
""", unsafe_allow_html=True)

badge_row, agg_row = st.columns([3,1])
with badge_row:
    if source_tag == "live":
        st.markdown('<span class="badge-live">🟢 LIVE — WAQI API (aqicn.org) | Auto-refreshes every hour</span>',
                    unsafe_allow_html=True)
    elif source_tag == "kaggle":
        st.markdown('<span class="badge-kaggle">📂 Kaggle Dataset — Air Quality India 2015–20 (CPCB)</span>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge-warn">⚠️ No data loaded — configure token or upload CSV</span>',
                    unsafe_allow_html=True)
with agg_row:
    st.markdown(
        f"**Active method:** <span class='agg-pill'>{agg_method}</span>",
        unsafe_allow_html=True,
    )

# ──────────────────────────────────────────────────────────────
#  GATE
# ──────────────────────────────────────────────────────────────
if raw_station_df is None:
    st.markdown("---")
    if not WAQI_TOKEN:
        st.error("""
### ⚙️ Token Not Configured
Add your WAQI token to `.streamlit/secrets.toml`:
```toml
WAQI_TOKEN = "your_waqi_token_here"
```
Or on Streamlit Cloud: **Settings → Secrets**.
""")
    else:
        st.warning("Live data could not be fetched. Upload Kaggle CSV from the sidebar.")
    st.stop()


# ──────────────────────────────────────────────────────────────
#  ★  APPLY AGGREGATION + CITY FILTER
#  Everything downstream uses `fdf` — one row per city
# ──────────────────────────────────────────────────────────────
# Step 1: city-level aggregation using chosen method
city_df = get_city_aqi(raw_station_df, agg_method)

# Step 2: apply city filter from sidebar
fdf = city_df[city_df["City"].isin(sel_cities)].copy() if sel_cities else city_df.copy()

POLL_COLS = [c for c in POLL_COLS_ALL if c in fdf.columns and fdf[c].notna().any()]


# ──────────────────────────────────────────────────────────────
#  KPI ROW  (driven by aggregated fdf)
# ──────────────────────────────────────────────────────────────
worst  = fdf.groupby("City")["AQI"].mean().idxmax() if len(fdf) else "—"
pm_avg = f"{fdf['PM2_5'].mean():.1f}" if "PM2_5" in fdf.columns else "—"

for col, lbl, val, sub in zip(
    st.columns(5),
    ["Cities","Avg AQI","Max AQI","Avg PM2.5","Most Polluted"],
    [fdf["City"].nunique(), f"{fdf['AQI'].mean():.1f}",
     f"{fdf['AQI'].max():.1f}", pm_avg, worst],
    ["selected", f"({agg_method})", "peak city AQI", "µg/m³", "by city AQI"],
):
    fs = "1.2rem" if lbl == "Most Polluted" else "2rem"
    col.markdown(
        f'<div class="metric-card"><div class="label">{lbl}</div>'
        f'<div class="value" style="font-size:{fs}">{val}</div>'
        f'<div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

plt.rcParams.update({
    "figure.facecolor":"white","axes.facecolor":"#f8fafc",
    "axes.grid":True,"grid.alpha":0.35,"font.family":"DejaVu Sans",
})

# ──────────────────────────────────────────────────────────────
#  TABS
# ──────────────────────────────────────────────────────────────
T = st.tabs([
    "📋 EXP 1 · Types of Data",
    "📊 EXP 2 · Visualization",
    "🔗 EXP 4 · Correlation & SLR",
    "🔗 EXP 5 · Multiple Correlation",
    "📈 EXP 6 · MLR",
    "🎯 EXP 7 · MLE",
    "🧪 EXP 8 · T-Test",
    "🔬 EXP 9 · Z-Test",
])

# helper so every tab can show which method is active
def agg_note():
    return f"*(City AQI = **{agg_method}** across stations)*"

# ══════════════════════════════════════════════════════════════
#  EXP 1 — TYPES OF DATA
# ══════════════════════════════════════════════════════════════
with T[0]:
    st.markdown(
        '<div class="section-header">EXP 1 — Types of Data, Collection & Summary Statistics</div>',
        unsafe_allow_html=True,
    )
    src_note = ("WAQI API (aqicn.org) — real-time ground station readings"
                if source_tag == "live"
                else "Kaggle: Air Quality Data in India 2015–20 (CPCB) by Rohan Rao")
    st.info(f"📡 Data Source: {src_note}  |  Aggregation: **{agg_method}**")

    st.markdown("#### City-Level Dataset " + agg_note())
    st.dataframe(fdf.head(25), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Variable Classification")
        st.dataframe(pd.DataFrame({
            "Variable":["City","PM2.5","PM10","NO2","SO2","CO","O3","AQI","AQI_Category"],
            "Type":    ["Nominal","Continuous","Continuous","Continuous","Continuous",
                        "Continuous","Continuous","Continuous","Ordinal"],
            "Scale":   ["Categorical","Ratio","Ratio","Ratio","Ratio",
                        "Ratio","Ratio","Ratio","Ordinal"],
            "Unit":    ["City name","µg/m³","µg/m³","µg/m³","µg/m³",
                        "mg/m³","µg/m³","0–500","Good→Severe"],
        }), use_container_width=True, hide_index=True)
    with c2:
        st.markdown("#### Descriptive Statistics")
        desc = fdf[POLL_COLS+["AQI"]].describe().T[["mean","std","min","50%","max"]]
        desc.columns = ["Mean","Std Dev","Min","Median","Max"]
        st.dataframe(desc.round(3), use_container_width=True)

    counts  = fdf["AQI_Category"].value_counts()
    ordered = [(c, counts.get(c,0)) for c in AQI_CATS if c in counts]
    if ordered:
        cats, cnts = zip(*ordered)
        c1, c2 = st.columns(2)
        with c1:
            fig,ax = plt.subplots(figsize=(6,3.5))
            ax.bar(cats, cnts, color=AQI_COLORS[:len(cats)], edgecolor="white")
            ax.set_title(f"AQI Category Distribution  [{agg_method}]", fontweight="bold")
            ax.tick_params(axis="x", rotation=20)
            plt.tight_layout(); st.pyplot(fig); plt.close()
        with c2:
            fig,ax = plt.subplots(figsize=(5,3.5))
            ax.pie(cnts, labels=cats, colors=AQI_COLORS[:len(cats)],
                   autopct="%1.1f%%", startangle=140,
                   wedgeprops=dict(edgecolor="white", linewidth=1.5))
            ax.set_title("AQI Category Share", fontweight="bold")
            plt.tight_layout(); st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════
#  EXP 2 — VISUALIZATION
# ══════════════════════════════════════════════════════════════
with T[1]:
    st.markdown('<div class="section-header">EXP 2 — Data Visualization</div>',
                unsafe_allow_html=True)
    st.caption(agg_note())

    c1, c2 = st.columns(2)
    with c1:
        fig,ax = plt.subplots(figsize=(6,4))
        ax.hist(fdf["AQI"], bins=max(5,fdf["City"].nunique()//2),
                color="#2c5364", edgecolor="white", alpha=0.85)
        ax.axvline(fdf["AQI"].mean(),   color="#e74c3c", ls="--", lw=2,
                   label=f"Mean = {fdf['AQI'].mean():.1f}")
        ax.axvline(fdf["AQI"].median(), color="#f39c12", ls="--", lw=2,
                   label=f"Median = {fdf['AQI'].median():.1f}")
        ax.set_title(f"AQI Histogram  [{agg_method}]", fontweight="bold")
        ax.set_xlabel("AQI"); ax.set_ylabel("Count"); ax.legend(fontsize=8)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with c2:
        # ★ Bar chart driven entirely by get_city_aqi output
        city_aqi_sorted = fdf.set_index("City")["AQI"].sort_values(ascending=False)
        fig,ax = plt.subplots(figsize=(6,4))
        bars = ax.bar(city_aqi_sorted.index, city_aqi_sorted.values,
                      color=COLORS[:len(city_aqi_sorted)], edgecolor="white")
        ax.set_title(f"{agg_method} by City", fontweight="bold")
        ax.tick_params(axis="x", rotation=35)
        for b,v in zip(bars, city_aqi_sorted.values):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.5,
                    f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="600")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    c3, c4 = st.columns(2)
    with c3:
        fig,ax = plt.subplots(figsize=(6,4))
        data_bp = [fdf[p].dropna().values for p in POLL_COLS]
        bp = ax.boxplot(data_bp, patch_artist=True, labels=POLL_COLS,
                        medianprops=dict(color="#e74c3c", linewidth=2))
        for patch, color in zip(bp["boxes"], COLORS):
            patch.set_facecolor(color); patch.set_alpha(0.75)
        ax.set_title("Pollutant Distribution — Box Plot", fontweight="bold")
        ax.tick_params(axis="x", rotation=20)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with c4:
        if "PM2_5" in fdf.columns:
            fig,ax = plt.subplots(figsize=(6,4))
            sc = ax.scatter(fdf["PM2_5"], fdf["AQI"], c=fdf["AQI"],
                            cmap="RdYlGn_r", alpha=0.75, s=80, edgecolor="white", lw=0.5)
            plt.colorbar(sc, ax=ax, label="AQI")
            # annotate each city
            for _, row in fdf.iterrows():
                ax.annotate(row["City"], (row["PM2_5"], row["AQI"]),
                            textcoords="offset points", xytext=(4,3),
                            fontsize=6.5, color="#374151")
            ax.set_xlabel("PM2.5 (µg/m³)"); ax.set_ylabel("AQI")
            ax.set_title(f"PM2.5 vs AQI  [{agg_method}]", fontweight="bold")
            plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown(f"##### City × Pollutant Heatmap  {agg_note()}")
    heat = fdf.set_index("City")[POLL_COLS]
    fig,ax = plt.subplots(figsize=(13, max(3, len(heat)*0.55)))
    sns.heatmap(heat.T, annot=True, fmt=".1f", cmap="YlOrRd",
                ax=ax, linewidths=0.5, annot_kws={"size":8})
    ax.set_title(f"Pollutant Concentration by City — {agg_method} (µg/m³)", fontweight="bold")
    plt.tight_layout(); st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════
#  EXP 4 — CORRELATION & SLR
# ══════════════════════════════════════════════════════════════
with T[2]:
    st.markdown(
        '<div class="section-header">EXP 4 — Correlation Types & Simple Linear Regression</div>',
        unsafe_allow_html=True,
    )
    st.caption(agg_note())

    num_df = fdf[POLL_COLS+["AQI"]].dropna()
    c1, c2 = st.columns(2)
    with c1:
        fig,ax = plt.subplots(figsize=(7,5.5))
        mask = np.triu(np.ones_like(num_df.corr(), dtype=bool))
        sns.heatmap(num_df.corr(method="pearson"), annot=True, fmt=".2f",
                    cmap="coolwarm", center=0, ax=ax, mask=mask,
                    annot_kws={"size":8}, linewidths=0.5)
        ax.set_title("Pearson Correlation Matrix", fontweight="bold")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with c2:
        fig,ax = plt.subplots(figsize=(7,5.5))
        sns.heatmap(num_df.corr(method="spearman"), annot=True, fmt=".2f",
                    cmap="PuOr", center=0, ax=ax,
                    annot_kws={"size":8}, linewidths=0.5)
        ax.set_title("Spearman Rank Correlation", fontweight="bold")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---"); st.markdown("#### Simple Linear Regression")
    slr_x = st.selectbox("Predictor (X)", POLL_COLS, index=0)
    sub   = fdf[[slr_x,"AQI"]].dropna()

    if len(sub) >= 3:
        mdl  = LinearRegression().fit(sub[[slr_x]].values, sub["AQI"].values)
        yhat = mdl.predict(sub[[slr_x]].values)
        r2   = r2_score(sub["AQI"].values, yhat)
        rmse = np.sqrt(mean_squared_error(sub["AQI"].values, yhat))
        pr,pv= stats.pearsonr(sub[slr_x], sub["AQI"])

        c3, c4 = st.columns([2,1])
        with c3:
            fig,ax = plt.subplots(figsize=(7,4))
            ax.scatter(sub[slr_x], sub["AQI"], alpha=0.7, color="#2c5364", s=70,
                       zorder=3, label="Cities")
            for _,row in sub.iterrows():
                ax.annotate(row.name if "City" not in row else "",
                            (row[slr_x], row["AQI"]),
                            textcoords="offset points", xytext=(4,3), fontsize=6.5)
            xl = np.linspace(sub[slr_x].min(), sub[slr_x].max(), 200)
            ax.plot(xl, mdl.predict(xl.reshape(-1,1)), color="#e74c3c", lw=2.2,
                    label=f"Ŷ = {mdl.coef_[0]:.3f}×{slr_x} + {mdl.intercept_:.2f}")
            ax.set_xlabel(slr_x); ax.set_ylabel("AQI")
            ax.set_title(f"SLR: {slr_x} → AQI  [{agg_method}]", fontweight="bold")
            ax.legend(fontsize=8); plt.tight_layout(); st.pyplot(fig); plt.close()

        with c4:
            st.markdown(
                f'<div class="result-box"><h4>📐 Results</h4>'
                f"<p>AQI = {mdl.coef_[0]:.4f}×{slr_x} + {mdl.intercept_:.4f}<br><br>"
                f"R² = {r2:.4f}<br>RMSE = {rmse:.4f}<br>"
                f"Pearson r = {pr:.4f}<br>p-value = {pv:.4e}</p></div>",
                unsafe_allow_html=True,
            )

            if pv < alpha:
                st.success(f"✅ Significant at α={alpha}") 
            else: 
                st.warning(f"⚠️ Not significant at α={alpha}")
    else:
        st.warning("Select more cities to run regression.")

# ══════════════════════════════════════════════════════════════
#  EXP 5 — MULTIPLE / PARTIAL CORRELATION
# ══════════════════════════════════════════════════════════════
with T[3]:
    st.markdown('<div class="section-header">EXP 5 — Partial & Multiple Correlation</div>',
                unsafe_allow_html=True)
    st.caption(agg_note())

    c1, c2 = st.columns(2)
    with c1:
        ca  = fdf[POLL_COLS].corrwith(fdf["AQI"]).dropna().sort_values(ascending=False)
        fig,ax = plt.subplots(figsize=(6,4))
        brs = ax.barh(ca.index, ca.values,
                      color=["#27ae60" if v>=0 else "#e74c3c" for v in ca],
                      edgecolor="white")
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title("Pollutant Correlation with AQI", fontweight="bold")
        ax.set_xlabel("Pearson r")
        for b,v in zip(brs, ca.values):
            ax.text(v+(0.005 if v>=0 else -0.005), b.get_y()+b.get_height()/2,
                    f"{v:.3f}", va="center", ha="left" if v>=0 else "right", fontsize=8)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with c2:
        ctrl = POLL_COLS[0]; pc = {}
        for p in [x for x in POLL_COLS if x != ctrl]:
            s2 = fdf[[p, ctrl, "AQI"]].dropna()
            if len(s2) < 4: continue
            r_ab,_ = stats.pearsonr(s2[p],   s2["AQI"])
            r_ac,_ = stats.pearsonr(s2[p],   s2[ctrl])
            r_bc,_ = stats.pearsonr(s2[ctrl], s2["AQI"])
            denom  = np.sqrt(max(1-r_ac**2,1e-10)) * np.sqrt(max(1-r_bc**2,1e-10))
            pc[p]  = (r_ab - r_ac*r_bc) / denom

        if pc:
            pc_df = pd.DataFrame({"Pollutant":list(pc),"Partial r":list(pc.values())}).sort_values("Partial r",ascending=False)
            fig,ax = plt.subplots(figsize=(6,4))
            ax.bar(pc_df["Pollutant"], pc_df["Partial r"],
                   color=["#2980b9" if v>=0 else "#e74c3c" for v in pc_df["Partial r"]],
                   edgecolor="white")
            ax.axhline(0, color="black", lw=0.8)
            ax.set_title(f"Partial Correlation (controlling {ctrl})", fontweight="bold")
            ax.set_ylabel("Partial r with AQI"); ax.tick_params(axis="x", rotation=15)
            plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("#### Full Correlation Table")
    st.dataframe(fdf[POLL_COLS+["AQI"]].corr().round(4), use_container_width=True)
    st.markdown(
        f'<div class="result-box"><h4>📝 Interpretation</h4>'
        f"<p>Partial correlation removes the confounding influence of <b>{ctrl}</b>. "
        "A high partial r indicates a pollutant is an <b>independent</b> predictor of AQI.</p></div>",
        unsafe_allow_html=True,
    )

# ══════════════════════════════════════════════════════════════
#  EXP 6 — MLR
# ══════════════════════════════════════════════════════════════
with T[4]:
    st.markdown('<div class="section-header">EXP 6 — Multiple Linear Regression (MLR)</div>',
                unsafe_allow_html=True)
    st.caption(agg_note())

    preds = st.multiselect("Select Predictors", POLL_COLS, default=POLL_COLS)
    if len(preds) >= 2:
        sub_m  = fdf[preds+["AQI"]].dropna()
        if len(sub_m) >= 3:
            mlr    = LinearRegression().fit(sub_m[preds].values, sub_m["AQI"].values)
            yh     = mlr.predict(sub_m[preds].values)
            r2_m   = r2_score(sub_m["AQI"].values, yh)
            rmse_m = np.sqrt(mean_squared_error(sub_m["AQI"].values, yh))
            resid  = sub_m["AQI"].values - yh

            c1, c2 = st.columns(2)
            with c1:
                fig,ax = plt.subplots(figsize=(6,4))
                ax.scatter(sub_m["AQI"], yh, alpha=0.7, color="#2c5364", s=55)
                lims = [min(sub_m["AQI"].min(),yh.min()), max(sub_m["AQI"].max(),yh.max())]
                ax.plot(lims, lims, "r--", lw=1.8, label="Perfect fit")
                ax.set_xlabel("Actual AQI"); ax.set_ylabel("Predicted AQI")
                ax.set_title(f"Actual vs Predicted  [{agg_method}]", fontweight="bold")
                ax.legend(fontsize=8); plt.tight_layout(); st.pyplot(fig); plt.close()

            with c2:
                fig,ax = plt.subplots(figsize=(6,4))
                ax.scatter(yh, resid, alpha=0.7, color="#e67e22", s=55)
                ax.axhline(0, color="#e74c3c", ls="--", lw=1.8)
                ax.set_xlabel("Fitted Values"); ax.set_ylabel("Residuals")
                ax.set_title("Residual Plot", fontweight="bold")
                plt.tight_layout(); st.pyplot(fig); plt.close()

            coef_df = pd.DataFrame({
                "Predictor":   ["Intercept"]+preds,
                "Coefficient": [round(mlr.intercept_,4)]+[round(c,4) for c in mlr.coef_],
            })
            st.dataframe(coef_df, use_container_width=True, hide_index=True)
            eq = f"AQI = {mlr.intercept_:.3f} "+" ".join(f"+ {c:.3f}×{p}" for c,p in zip(mlr.coef_,preds))
            st.markdown(
                f'<div class="result-box"><h4>📐 MLR Summary</h4>'
                f"<p><b>Equation:</b> {eq}<br><br>"
                f"R² = {r2_m:.4f} → explains <b>{r2_m*100:.1f}%</b> of AQI variance<br>"
                f"RMSE = {rmse_m:.4f}</p></div>", unsafe_allow_html=True,
            )
        else:
            st.warning("Select more cities for MLR.")
    else:
        st.warning("Select at least 2 predictors.")

# ══════════════════════════════════════════════════════════════
#  EXP 7 — MLE
# ══════════════════════════════════════════════════════════════
with T[5]:
    st.markdown('<div class="section-header">EXP 7 — Maximum Likelihood Estimation (MLE)</div>',
                unsafe_allow_html=True)
    st.caption(agg_note())

    mle_var = st.selectbox("Variable for MLE", POLL_COLS+["AQI"], index=len(POLL_COLS))
    d = fdf[mle_var].dropna().values

    if len(d) >= 5:
        mu, sg = d.mean(), d.std(ddof=0)
        ll     = np.sum(norm.logpdf(d, mu, sg))

        c1, c2 = st.columns(2)
        with c1:
            fig,ax = plt.subplots(figsize=(6,4))
            ax.hist(d, bins=max(5,len(d)//3), density=True, color="#2c5364",
                    alpha=0.7, edgecolor="white", label="City data")
            xr = np.linspace(d.min(), d.max(), 300)
            ax.plot(xr, norm.pdf(xr,mu,sg), color="#e74c3c", lw=2.5,
                    label=f"MLE fit: μ={mu:.2f}, σ={sg:.2f}")
            ax.set_title(f"MLE Normal Fit — {mle_var}  [{agg_method}]", fontweight="bold")
            ax.set_xlabel(mle_var); ax.set_ylabel("Density"); ax.legend(fontsize=8)
            plt.tight_layout(); st.pyplot(fig); plt.close()

        with c2:
            sr   = np.linspace(max(0.5,sg*0.2), sg*3, 300)
            ll_v = [np.sum(norm.logpdf(d,mu,s)) for s in sr]
            fig,ax = plt.subplots(figsize=(6,4))
            ax.plot(sr, ll_v, color="#8e44ad", lw=2.2)
            ax.axvline(sg, color="#e74c3c", ls="--", lw=2, label=f"MLE σ̂ = {sg:.2f}")
            ax.set_xlabel("σ"); ax.set_ylabel("Log-Likelihood")
            ax.set_title("Log-Likelihood Surface vs σ", fontweight="bold")
            ax.legend(fontsize=8); plt.tight_layout(); st.pyplot(fig); plt.close()

        st.markdown(
            f'<div class="result-box"><h4>📐 MLE Results — Normal Distribution</h4>'
            f"<p>μ̂ (MLE mean)       = <b>{mu:.4f}</b><br>"
            f"σ̂ (MLE, biased)     = <b>{sg:.4f}</b><br>"
            f"σ̂ (unbiased ddof=1) = {d.std(ddof=1):.4f}<br>"
            f"Log-Likelihood      = {ll:.4f}<br>"
            f"n (cities)          = {len(d)}</p></div>",
            unsafe_allow_html=True,
        )
    else:
        st.warning("Select more cities for MLE.")

# ══════════════════════════════════════════════════════════════
#  EXP 8 — T-TEST
# ══════════════════════════════════════════════════════════════
with T[6]:
    st.markdown('<div class="section-header">EXP 8 — T-Test (Two Types)</div>',
                unsafe_allow_html=True)
    st.caption(agg_note())

    tt_type = st.radio("T-Test Type",
                        ["One-Sample T-Test","Two-Sample (Independent) T-Test"],
                        horizontal=True)
    tt_var  = st.selectbox("Variable", POLL_COLS+["AQI"], key="ttv", index=len(POLL_COLS))
    st.markdown("---")

    if tt_type == "One-Sample T-Test":
        s   = fdf[tt_var].dropna().values
        mu0 = st.number_input("Hypothesized μ₀ (CPCB / WHO safe limit)",
                               value=round(float(s.mean()*1.05),2))
        if len(s) >= 3:
            ts,pv  = stats.ttest_1samp(s, mu0)
            df_t   = len(s)-1
            tc     = stats.t.ppf(1-alpha/2, df_t)
            se_val = s.std(ddof=1)/np.sqrt(len(s))

            c1, c2 = st.columns(2)
            with c1:
                fig,ax = plt.subplots(figsize=(6,4))
                xr = np.linspace(-5,5,400)
                ax.plot(xr, stats.t.pdf(xr,df_t), color="#2c5364", lw=2)
                ax.fill_between(xr, stats.t.pdf(xr,df_t), where=(np.abs(xr)>tc),
                                alpha=0.35, color="#e74c3c", label="Rejection Region")
                ax.axvline(ts, color="#e67e22", ls="--", lw=2, label=f"t = {ts:.3f}")
                ax.axvline(-tc, color="#e74c3c", ls=":", lw=1.2)
                ax.axvline( tc, color="#e74c3c", ls=":", lw=1.2)
                ax.set_title(f"One-Sample T-Test — {tt_var}", fontweight="bold")
                ax.set_xlabel("t"); ax.legend(fontsize=8)
                plt.tight_layout(); st.pyplot(fig); plt.close()

            with c2:
                vc = "verdict-pass" if pv>=alpha else "verdict-fail"
                vi = "✅ Fail to Reject H₀" if pv>=alpha else "❌ Reject H₀"
                st.markdown(
                    f'<div class="{vc}"><h4>{vi}</h4>'
                    f"<p>H₀: μ = {mu0} | H₁: μ ≠ {mu0}<br>"
                    f"x̄ = {s.mean():.4f}<br>t = {ts:.4f} | df = {df_t}<br>"
                    f"p = {pv:.4e}<br>t_crit = ±{tc:.4f}<br>SE = {se_val:.4f}</p></div>",
                    unsafe_allow_html=True,
                )
        else:
            st.warning("Select more cities.")

    else:  # Two-Sample
        g1 = fdf[fdf["Pollution_Level"]=="High-Pollution"][tt_var].dropna().values
        g2 = fdf[fdf["Pollution_Level"]=="Low-Pollution"][tt_var].dropna().values
        if len(g1) >= 3 and len(g2) >= 3:
            ts,pv = stats.ttest_ind(g1, g2, equal_var=False)
            c1, c2 = st.columns(2)
            with c1:
                fig,ax = plt.subplots(figsize=(6,4))
                ax.hist(g1,bins=max(3,len(g1)//2),density=True,alpha=0.65,
                        color="#e74c3c",edgecolor="white",label="High-Pollution")
                ax.hist(g2,bins=max(3,len(g2)//2),density=True,alpha=0.65,
                        color="#2980b9",edgecolor="white",label="Low-Pollution")
                ax.axvline(g1.mean(),color="#e74c3c",ls="--",lw=2,
                           label=f"High μ={g1.mean():.1f}")
                ax.axvline(g2.mean(),color="#2980b9",ls="--",lw=2,
                           label=f"Low μ={g2.mean():.1f}")
                ax.set_title(f"Two-Sample T-Test — {tt_var}  [{agg_method}]",fontweight="bold")
                ax.legend(fontsize=7); plt.tight_layout(); st.pyplot(fig); plt.close()
            with c2:
                vc="verdict-pass" if pv>=alpha else "verdict-fail"
                vi="✅ Fail to Reject H₀" if pv>=alpha else "❌ Reject H₀"
                st.markdown(
                    f'<div class="{vc}"><h4>{vi}</h4>'
                    f"<p>H₀: μ_high = μ_low | H₁: μ_high ≠ μ_low<br>"
                    f"High: x̄={g1.mean():.4f} (n={len(g1)})<br>"
                    f"Low:  x̄={g2.mean():.4f} (n={len(g2)})<br>"
                    f"t={ts:.4f} | p={pv:.4e} | α={alpha}</p></div>",
                    unsafe_allow_html=True,
                )
        else:
            st.warning("Not enough cities in both groups. Select more cities.")

# ══════════════════════════════════════════════════════════════
#  EXP 9 — Z-TEST
# ══════════════════════════════════════════════════════════════
with T[7]:
    st.markdown('<div class="section-header">EXP 9 — Z-Test (Two Types)</div>',
                unsafe_allow_html=True)
    st.caption(agg_note())

    zt_type = st.radio("Z-Test Type",
                        ["One-Sample Z-Test","Two-Proportion Z-Test"], horizontal=True)
    zt_var  = st.selectbox("Variable", POLL_COLS+["AQI"], key="ztv", index=len(POLL_COLS))
    ref     = st.number_input("Reference / Safe Limit (μ₀)", value=100.0,
                               help="CPCB: AQI ≤ 100 = Satisfactory")
    st.markdown("---")

    zc = norm.ppf(1-alpha/2)
    s  = fdf[zt_var].dropna().values

    if len(s) < 3:
        st.warning("Select more cities.")
    else:
        zs = (s.mean()-ref) / (s.std(ddof=1)/np.sqrt(len(s)))
        pz = 2*(1-norm.cdf(abs(zs)))

        if zt_type == "One-Sample Z-Test":
            c1, c2 = st.columns(2)
            with c1:
                fig,ax = plt.subplots(figsize=(6,4))
                xz = np.linspace(-4.5,4.5,400)
                ax.plot(xz, norm.pdf(xz), color="#2c5364", lw=2)
                ax.fill_between(xz, norm.pdf(xz), where=(np.abs(xz)>zc),
                                alpha=0.35, color="#e74c3c", label="Rejection Region")
                ax.axvline(zs,  color="#e67e22", ls="--", lw=2, label=f"Z = {zs:.3f}")
                ax.axvline(-zc, color="#e74c3c", ls=":", lw=1.2)
                ax.axvline( zc, color="#e74c3c", ls=":", lw=1.2, label=f"Z_crit=±{zc:.3f}")
                ax.set_title(f"One-Sample Z-Test — {zt_var}  [{agg_method}]", fontweight="bold")
                ax.set_xlabel("Z"); ax.legend(fontsize=8)
                plt.tight_layout(); st.pyplot(fig); plt.close()

            with c2:
                vc = "verdict-pass" if pz>=alpha else "verdict-fail"
                vi = "✅ Fail to Reject H₀" if pz>=alpha else "❌ Reject H₀"
                verdict = ("significantly exceeds" if zs>zc
                           else "significantly below" if zs<-zc else "within range of")
                st.markdown(
                    f'<div class="{vc}"><h4>{vi}</h4>'
                    f"<p>H₀: μ={ref} | H₁: μ≠{ref}<br>"
                    f"x̄={s.mean():.4f} | σ={s.std(ddof=1):.4f} | n={len(s)}<br>"
                    f"SE={s.std(ddof=1)/np.sqrt(len(s)):.4f}<br>"
                    f"Z={zs:.4f} | p={pz:.4e} | Z_crit=±{zc:.4f}</p></div>",
                    unsafe_allow_html=True,
                )
            st.markdown(
                f'<div class="result-box"><h4>📝 Interpretation</h4>'
                f"<p>Measured <b>{agg_method}</b> of <b>{zt_var}</b> in Indian cities "
                f"<b>{verdict}</b> the reference limit of {ref}. "
                f"{'Statistically significant.' if pz<alpha else 'Not statistically significant.'}"
                f"</p></div>", unsafe_allow_html=True,
            )

        else:  # Two-Proportion
            thr = st.number_input("AQI threshold for 'Poor or worse'", value=200.0)
            g1  = fdf[fdf["Pollution_Level"]=="High-Pollution"][zt_var].dropna().values
            g2  = fdf[fdf["Pollution_Level"]=="Low-Pollution"][zt_var].dropna().values

            if len(g1) >= 3 and len(g2) >= 3:
                p1,p2 = (g1>thr).mean(), (g2>thr).mean()
                n1,n2 = len(g1), len(g2)
                pp    = (p1*n1+p2*n2)/(n1+n2)
                se_p  = np.sqrt(pp*(1-pp)*(1/n1+1/n2)+1e-10)
                zp    = (p1-p2)/se_p
                pvp   = 2*(1-norm.cdf(abs(zp)))

                c1, c2 = st.columns(2)
                with c1:
                    fig,ax = plt.subplots(figsize=(6,4))
                    xz = np.linspace(-4.5,4.5,400)
                    ax.plot(xz, norm.pdf(xz), color="#2c5364", lw=2)
                    ax.fill_between(xz, norm.pdf(xz), where=(np.abs(xz)>zc),
                                    alpha=0.35, color="#e74c3c", label="Rejection")
                    ax.axvline(zp, color="#e67e22", ls="--", lw=2, label=f"Z={zp:.3f}")
                    ax.set_title("Two-Proportion Z-Test", fontweight="bold")
                    ax.legend(fontsize=8); plt.tight_layout(); st.pyplot(fig); plt.close()

                with c2:
                    vc="verdict-pass" if pvp>=alpha else "verdict-fail"
                    vi="✅ Fail to Reject H₀" if pvp>=alpha else "❌ Reject H₀"
                    st.markdown(
                        f'<div class="{vc}"><h4>{vi}</h4>'
                        f"<p>p_high={p1:.4f} (n={n1})<br>"
                        f"p_low={p2:.4f} (n={n2})<br>"
                        f"Pooled p̂={pp:.4f}<br>"
                        f"Z={zp:.4f} | p={pvp:.4e}</p></div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.warning("Not enough cities in both groups.")

# ──────────────────────────────────────────────────────────────
#  FOOTER
# ──────────────────────────────────────────────────────────────
st.markdown("---")
src_label = {
    "live":   "WAQI API (aqicn.org) — real-time monitoring stations",
    "kaggle": "Kaggle: Air Quality Data in India 2015–20 (CPCB)",
}.get(source_tag,"—")
st.markdown(
    f"<div style='text-align:center;color:#9ca3af;font-size:.82rem;'>"
    f"🌬️ <b>StatAir</b> — Statistical Analysis & Prediction System for AQI in Indian Cities<br>"
    f"Data: {src_label} · Aggregation: {agg_method} · "
    f"Built with Python · Streamlit · SciPy · scikit-learn"
    f"</div>", unsafe_allow_html=True,
)