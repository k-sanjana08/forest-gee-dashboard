"""
REAL-TIME FOREST VEGETATION ANALYSIS DASHBOARD
Powered by Google Earth Engine · Sentinel-2 · Hansen GFC · MODIS

Authentication: Upload a GEE Service Account JSON key in the sidebar,
or set the GEE_SERVICE_ACCOUNT_KEY environment variable before launch.

Run:
    streamlit run app.py
"""

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import date, timedelta
import json, os

# ─────────────────────────────────────────────
#  PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Forest Analysis Dashboard · GEE Live",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;600;800&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
  .main  { background: #0d1117; }
  .stApp { background: linear-gradient(135deg, #0d1117 0%, #0f1e12 100%); }

  .metric-card {
    background: linear-gradient(135deg, #1a2e1a 0%, #0f1e12 100%);
    border: 1px solid #2d5a27; border-radius: 12px;
    padding: 20px; text-align: center; margin: 6px 0;
  }
  .metric-card h3 { color: #5dba4f; font-size: 2rem; font-weight: 800; margin: 0; }
  .metric-card p  { color: #8fa88b; font-size: 0.85rem; margin: 4px 0 0 0;
                    letter-spacing: 0.05em; text-transform: uppercase; }

  .section-header {
    color: #5dba4f; font-size: 1.3rem; font-weight: 700;
    border-left: 4px solid #5dba4f; padding-left: 12px;
    margin: 24px 0 16px 0;
  }

  .info-box  { background:#1a2e1a; border:1px solid #2d5a27; border-radius:8px;
               padding:16px; margin:10px 0; color:#c8d8c4; }
  .alert-box { background:#2e1a1a; border:1px solid #5a2727; border-radius:8px;
               padding:16px; margin:10px 0; color:#d8c4c4; }
  .live-badge {
    display:inline-block; background:#1a3a1a; border:1px solid #5dba4f;
    border-radius:20px; padding:4px 14px; font-size:0.78rem; color:#5dba4f;
    font-weight:700; letter-spacing:0.1em; text-transform:uppercase;
    animation: pulse 2s infinite;
  }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.6} }

  div[data-testid="stTabs"] button {
    font-family:'Space Mono',monospace !important; font-size:0.8rem !important;
    font-weight:700 !important; letter-spacing:0.08em !important; color:#8fa88b !important;
  }
  div[data-testid="stTabs"] button[aria-selected="true"] {
    color:#5dba4f !important; border-bottom-color:#5dba4f !important;
  }

  .stSidebar { background:#0f1e12 !important; }
  .stSidebar .stMarkdown { color:#c8d8c4; }
  [data-testid="stMetric"] label { color:#8fa88b !important; }
  [data-testid="stMetric"] [data-testid="stMetricValue"] { color:#5dba4f !important; font-weight:800 !important; }
  h1 { color:#5dba4f !important; font-weight:800 !important; }
  h2 { color:#4aa33d !important; font-weight:700 !important; }
  h3 { color:#c8d8c4 !important; font-weight:600 !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  COLOUR MAPS & CONSTANTS
# ─────────────────────────────────────────────
NDVI_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "ndvi", ["#3d1c02","#a0522d","#d4a017","#78c850","#228b22","#004d00"]
)
CLASS_COLORS = {
    "Dense Forest":    "#004d00",
    "Moderate Forest": "#228b22",
    "Sparse Veg":      "#78c850",
    "Bare Soil":       "#d4a017",
    "Water / Urban":   "#1a56db",
    "Non-Veg":         "#888888",
}
PLOTLY_TEMPLATE = dict(
    paper_bgcolor="#0d1117", plot_bgcolor="#0f1e12",
    font=dict(color="#c8d8c4", family="Inter"),
    xaxis=dict(gridcolor="#1e3a1e", linecolor="#2d5a27"),
    yaxis=dict(gridcolor="#1e3a1e", linecolor="#2d5a27"),
)
INDEX_COLORS = {"NDVI":"#5dba4f","EVI":"#4fc3f7","SAVI":"#ffb74d","NDWI":"#7986cb","NBR":"#ef5350"}


# ─────────────────────────────────────────────
#  LOCAL ANALYSIS HELPERS  (pure NumPy — no GEE)
# ─────────────────────────────────────────────
def classify_ndvi(arr):
    classes = np.full(arr.shape, "Non-Veg", dtype=object)
    classes[arr > 0.6]                          = "Dense Forest"
    classes[(arr > 0.4) & (arr <= 0.6)]         = "Moderate Forest"
    classes[(arr > 0.2) & (arr <= 0.4)]         = "Sparse Veg"
    classes[(arr > 0.0) & (arr <= 0.2)]         = "Bare Soil"
    classes[arr <= 0.0]                         = "Water / Urban"
    return classes

def compute_forest_cover_ha(ndvi_arr, area_km2):
    dense    = (ndvi_arr > 0.6).sum()
    moderate = ((ndvi_arr > 0.4) & (ndvi_arr <= 0.6)).sum()
    total    = ndvi_arr.size
    forest_pct = (dense + moderate * 0.6) / total
    return forest_pct * area_km2 * 100

def mann_kendall_trend(series):
    n = len(series)
    s = sum(
        (1 if series[j] > series[i] else (-1 if series[j] < series[i] else 0))
        for i in range(n - 1) for j in range(i + 1, n)
    )
    variance = n * (n - 1) * (2 * n + 5) / 18
    z = (s - 1) / np.sqrt(variance) if s > 0 else ((s + 1) / np.sqrt(variance) if s < 0 else 0.0)
    p = 2 * (1 - min(0.9999, abs(z) / 3))
    trend = "Increasing ↑" if z > 1.96 else ("Decreasing ↓" if z < -1.96 else "No Significant Trend →")
    return {"S": s, "Z": round(z, 3), "p_value": round(p, 4), "trend": trend}

def poly_forecast(series, dates, n_future=6):
    t      = np.arange(len(series))
    coeffs = np.polyfit(t, series, 2)
    p      = np.poly1d(coeffs)
    fitted = p(t)
    future_t = np.arange(len(series), len(series) + n_future)
    forecast = p(future_t)
    future_dates = pd.date_range(
        pd.Timestamp(dates[-1]) + pd.DateOffset(months=1), periods=n_future, freq="MS"
    )
    residuals = series - fitted
    rmse = np.sqrt(np.mean(residuals**2))
    r2   = 1 - np.sum(residuals**2) / (np.sum((series - np.mean(series))**2) + 1e-9)
    return fitted, forecast, future_dates, r2, rmse


# ─────────────────────────────────────────────
#  GEE AUTH
# ─────────────────────────────────────────────
from gee_auth import authenticate_gee

gee_ok = authenticate_gee()


# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛰️ Forest Analysis · GEE")
    if gee_ok:
        st.markdown('<span class="live-badge">🟢 LIVE GEE</span>', unsafe_allow_html=True)
    else:
        st.warning("⚠️ GEE not authenticated — upload key above.")
    st.markdown("---")

    st.markdown("### 📍 Study Area")
    lat      = st.number_input("Latitude",  value=12.9716, step=0.001, format="%.4f")
    lon      = st.number_input("Longitude", value=77.5946, step=0.001, format="%.4f")
    area_km2 = st.number_input("Area (km²)", value=100.0, min_value=1.0, max_value=5000.0, step=10.0)

    st.markdown("### 📅 Analysis Periods")
    before_start = st.date_input("Before — Start", value=date(2022, 1, 1))
    before_end   = st.date_input("Before — End",   value=date(2022, 6, 30))
    after_start  = st.date_input("After — Start",  value=date(2024, 1, 1))
    after_end    = st.date_input("After — End",    value=date(2024, 6, 30))

    if after_start <= before_end:
        st.error("After period must start after the Before period ends.")
        st.stop()

    st.markdown("### ☁️ Data Quality")
    cloud_pct   = st.slider("Max cloud cover (%)", 5, 80, 30)
    raster_size = st.select_slider("Raster resolution (px)", [32, 48, 64, 96, 128], value=64)

    st.markdown("### 📊 Forecast")
    n_forecast = st.slider("Months to forecast", 3, 24, 12)

    st.markdown("---")
    st.markdown("""
    <div style='color:#8fa88b;font-size:0.78rem;line-height:1.6;'>
    <b>Data sources</b><br>
    🛰 Sentinel-2 SR Harmonised (10 m)<br>
    🌳 Hansen GFC 2023 (30 m)<br>
    🌊 MODIS MOD13Q1 (250 m, fallback)<br>
    📡 Google Earth Engine API<br><br>
    Cache: rasters 1 h · GFC 24 h
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────
col_title, col_badge = st.columns([4, 1])
with col_title:
    st.markdown("# 🛰️ Real-Time Forest Vegetation Analysis")
    st.markdown(
        f"**Study Area:** `{lat:.4f}°N, {lon:.4f}°E`  ·  "
        f"**Before:** `{before_start}` → `{before_end}`  ·  "
        f"**After:** `{after_start}` → `{after_end}`  ·  "
        f"**Area:** `{area_km2:.0f} km²`"
    )
with col_badge:
    st.markdown('<br>', unsafe_allow_html=True)
    if gee_ok:
        st.markdown('<div class="live-badge">🛰 LIVE DATA</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div style="color:#ef5350;font-weight:700;">⚠️ DEMO MODE</div>', unsafe_allow_html=True)

st.markdown("---")


# ─────────────────────────────────────────────
#  DATA FETCHING
# ─────────────────────────────────────────────
if gee_ok:
    from gee_data import (
        fetch_ndvi_composite,
        fetch_monthly_time_series,
        fetch_forest_cover_gfc,
        fetch_burn_severity,
        get_latest_acquisition_date,
    )

    # Latest acquisition badge
    with st.spinner("🛰️ Checking latest satellite acquisition…"):
        try:
            latest_acq = get_latest_acquisition_date(lat, lon)
        except Exception:
            latest_acq = "N/A"

    with st.spinner("🛰️ Fetching Before-period composite from Sentinel-2…"):
        try:
            before_data = fetch_ndvi_composite(
                lat, lon, area_km2,
                str(before_start), str(before_end),
                cloud_pct, raster_size
            )
            ndvi_before = before_data["NDVI"]
            fetch_error_before = None
        except Exception as e:
            fetch_error_before = str(e)
            ndvi_before = None

    with st.spinner("🛰️ Fetching After-period composite from Sentinel-2…"):
        try:
            after_data = fetch_ndvi_composite(
                lat, lon, area_km2,
                str(after_start), str(after_end),
                cloud_pct, raster_size
            )
            ndvi_after = after_data["NDVI"]
            fetch_error_after = None
        except Exception as e:
            fetch_error_after = str(e)
            ndvi_after = None

    with st.spinner("📈 Building monthly vegetation index time-series…"):
        try:
            ts = fetch_monthly_time_series(
                lat, lon, area_km2,
                str(before_start), str(after_end)
            )
            ts_error = None
        except Exception as e:
            ts_error = str(e)
            ts = None

    with st.spinner("🌳 Fetching Hansen Global Forest Change data…"):
        try:
            gfc_data = fetch_forest_cover_gfc(lat, lon, area_km2)
            gfc_error = None
        except Exception as e:
            gfc_error = str(e)
            gfc_data = None

    # dNBR burn severity
    with st.spinner("🔥 Computing burn severity (dNBR)…"):
        try:
            dnbr = fetch_burn_severity(
                lat, lon, area_km2,
                str(before_start), str(before_end),
                str(after_start), str(after_end),
            )
            dnbr_error = None
        except Exception as e:
            dnbr_error = str(e)
            dnbr = np.zeros((raster_size, raster_size))

    GEE_LIVE = True

else:
    # ── DEMO MODE (synthetic data, identical to original) ──────────────────
    st.info(
        "⚠️ **Demo mode** — showing synthetic data. "
        "Upload a GEE Service Account JSON key in the sidebar to enable real-time data.",
        icon="🛰️",
    )
    GEE_LIVE      = False
    latest_acq    = "N/A"
    fetch_error_before = fetch_error_after = ts_error = gfc_error = dnbr_error = None

    rng = np.random.default_rng(42)
    def _synth_ndvi(deforest=0.0, season=1.0):
        x = np.linspace(-1,1,raster_size); y = np.linspace(-1,1,raster_size)
        xx,yy = np.meshgrid(x,y)
        base = (0.55*np.exp(-(xx**2+yy**2)/0.6)
               +0.25*np.exp(-((xx-0.3)**2+(yy+0.4)**2)/0.2)
               +0.20*np.exp(-((xx+0.5)**2+(yy-0.3)**2)/0.3))
        noise = rng.normal(0,0.06,(raster_size,raster_size))
        river = np.exp(-((xx*np.cos(0.5)+yy*np.sin(0.5)-0.1)**2)/0.005)
        base  = base*season + noise - 0.35*river
        if deforest>0:
            n = int(raster_size**2*deforest)
            idx = rng.choice(raster_size**2,n,replace=False)
            r,c = np.unravel_index(idx,(raster_size,raster_size))
            base[r,c] -= rng.uniform(0.4,0.7,n)
        return np.clip(base,-1,1)

    ndvi_before = _synth_ndvi(0.0, 1.0)
    ndvi_after  = _synth_ndvi(0.15, 1.0)
    dnbr        = ndvi_before*0.88 - ndvi_after*0.88

    months = pd.date_range(before_start, after_end, freq="MS")
    t      = np.arange(len(months))
    seas   = 0.15*np.sin(2*np.pi*t/12-1.5)
    trend  = -0.002*t
    ts = pd.DataFrame({
        "Date": months,
        "NDVI": np.clip(0.55+seas+trend+rng.normal(0,0.03,len(t)),-1,1),
        "EVI":  np.clip(0.45+0.85*seas+trend+rng.normal(0,0.025,len(t)),-1,1),
        "SAVI": np.clip(0.50+0.90*seas+trend+rng.normal(0,0.028,len(t)),-1,1),
        "NDWI": np.clip(0.05+0.50*seas+rng.normal(0,0.04,len(t)),-1,1),
        "NBR":  np.clip(0.40+0.80*seas+trend+rng.normal(0,0.03,len(t)),-1,1),
    })
    before_data = {
        "NDVI": ndvi_before,
        "EVI":  np.clip(ndvi_before*0.85-0.05, -1, 1),
        "SAVI": np.clip(ndvi_before*0.90+0.02, -1, 1),
        "NDWI": np.clip(ndvi_before*0.40-0.10, -1, 1),
        "NBR":  np.clip(ndvi_before*0.88-0.02, -1, 1),
    }
    after_data = {
        "NDVI": ndvi_after,
        "EVI":  np.clip(ndvi_after*0.85-0.05, -1, 1),
        "SAVI": np.clip(ndvi_after*0.90+0.02, -1, 1),
        "NDWI": np.clip(ndvi_after*0.40-0.10, -1, 1),
        "NBR":  np.clip(ndvi_after*0.88-0.02, -1, 1),
    }
    gfc_data = {
        "cover_pct": 42.5, "loss_pct": 1.2, "gain_pct": 0.3,
        "annual_loss": pd.DataFrame({
            "Year": range(2001, 2024),
            "Loss_pct": np.abs(rng.normal(0.05, 0.03, 23)),
        }),
    }


# ─────────────────────────────────────────────
#  GUARD: show fetch errors prominently
# ─────────────────────────────────────────────
for label, err in [
    ("Before-period composite", fetch_error_before),
    ("After-period composite",  fetch_error_after),
    ("Time series",             ts_error),
]:
    if err:
        st.error(f"**{label} fetch failed:** {err}")

# Derived arrays (safe even if one composite failed)
if ndvi_before is not None and ndvi_after is not None:
    # Resize to same shape if needed
    if ndvi_before.shape != ndvi_after.shape:
        from PIL import Image as PILImage
        import io
        def resize_arr(arr, shape):
            return np.array(
                PILImage.fromarray((arr * 255).astype(np.uint8)).resize(shape[::-1]),
                dtype=np.float32
            ) / 255.0
        ndvi_after = resize_arr(ndvi_after, ndvi_before.shape)
    diff = ndvi_after - ndvi_before
else:
    diff = None

# ─────────────────────────────────────────────
#  KPI ROW
# ─────────────────────────────────────────────
cover_before = compute_forest_cover_ha(ndvi_before, area_km2) if ndvi_before is not None else 0
cover_after  = compute_forest_cover_ha(ndvi_after,  area_km2) if ndvi_after  is not None else 0
delta_cover  = cover_after - cover_before

if ts is not None and len(ts) > 1:
    avg_ndvi   = float(ts["NDVI"].mean())
    delta_ndvi = float(ts["NDVI"].iloc[-1] - ts["NDVI"].iloc[0])
    mk         = mann_kendall_trend(ts["NDVI"].values)
else:
    avg_ndvi   = float(ndvi_before.mean()) if ndvi_before is not None else 0.0
    delta_ndvi = 0.0
    mk         = {"S": 0, "Z": 0.0, "p_value": 1.0, "trend": "No Significant Trend →"}

gfc_cover = gfc_data["cover_pct"] if gfc_data else 0.0
gfc_loss  = gfc_data["loss_pct"]  if gfc_data else 0.0

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Mean NDVI",        f"{avg_ndvi:.3f}")
c2.metric("Forest Cover Before", f"{cover_before:.0f} ha")
c3.metric("Forest Cover After",  f"{cover_after:.0f} ha")
c4.metric("Cover Change",     f"{delta_cover:+.0f} ha",  delta=f"{delta_cover:.0f}")
c5.metric("GFC Tree Cover",   f"{gfc_cover:.1f}%")
c6.metric("NDVI Trend",       mk["trend"].split()[0],    delta=f"Z={mk['Z']}")

if GEE_LIVE:
    st.caption(f"🛰️ Latest Sentinel-2 acquisition over this area: **{latest_acq}** · "
               f"Before scenes: **{before_data.get('scene_count','?')}** · "
               f"After scenes: **{after_data.get('scene_count','?')}**")

st.markdown("---")


# ─────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🗺️  Overview & Map",
    "🛰️  Change Detection",
    "📈  Time Series & Forecast",
    "🧪  Multi-Index",
    "🌳  Hansen GFC",
    "📋  Statistical Report",
])


# ══════════════════════════════════════════════
#  TAB 1 — OVERVIEW & MAP
# ══════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">Study Area Overview</div>', unsafe_allow_html=True)

    col_map, col_info = st.columns([2, 1])

    with col_map:
        import plotly.graph_objects as go
        fig_map = go.Figure(go.Scattermapbox(
            lat=[lat], lon=[lon], mode="markers+text",
            marker=dict(size=18, color="#5dba4f", opacity=0.9),
            text=["Study Area"], textposition="top center",
            textfont=dict(color="#5dba4f", size=13), name="Centre",
        ))
        d = (area_km2 ** 0.5) / 2 / 111.0
        box_lats = [lat-d, lat+d, lat+d, lat-d, lat-d]
        box_lons = [lon-d, lon-d, lon+d, lon+d, lon-d]
        fig_map.add_trace(go.Scattermapbox(
            lat=box_lats, lon=box_lons, mode="lines",
            line=dict(color="#5dba4f", width=2), name="Bounding Box",
        ))
        fig_map.update_layout(
            mapbox=dict(style="open-street-map", center=dict(lat=lat, lon=lon), zoom=9),
            margin=dict(l=0,r=0,t=0,b=0), height=420,
            paper_bgcolor="#0d1117",
            legend=dict(font=dict(color="#c8d8c4"), bgcolor="#0f1e12"),
        )
        st.plotly_chart(fig_map, use_container_width=True)

    with col_info:
        data_source = "Sentinel-2 SR · GEE (Live)" if GEE_LIVE else "Synthetic (Demo)"
        st.markdown(f"""
        <div class="info-box">
        <b>📍 Coordinates</b><br>
        Latitude: {lat:.4f}°  Longitude: {lon:.4f}°<br><br>
        <b>📐 Area</b><br>{area_km2:.1f} km² ({area_km2*100:.0f} ha)<br><br>
        <b>📅 Before Period</b><br>{before_start} → {before_end}<br><br>
        <b>📅 After Period</b><br>{after_start} → {after_end}<br><br>
        <b>🛰 Data Source</b><br>{data_source}<br><br>
        <b>📡 Latest Acquisition</b><br>{latest_acq}
        </div>
        """, unsafe_allow_html=True)

        if ndvi_before is not None and ndvi_after is not None:
            fig_dist = go.Figure()
            fig_dist.add_trace(go.Histogram(
                x=ndvi_before.flatten(), name="Before",
                marker_color="#4aa33d", opacity=0.7, nbinsx=40))
            fig_dist.add_trace(go.Histogram(
                x=ndvi_after.flatten(), name="After",
                marker_color="#d4a017", opacity=0.7, nbinsx=40))
            fig_dist.update_layout(
                **PLOTLY_TEMPLATE, barmode="overlay", height=200,
                title=dict(text="NDVI Distribution", font=dict(color="#5dba4f",size=13)),
                showlegend=True, legend=dict(font=dict(color="#c8d8c4")),
                margin=dict(l=0,r=0,t=30,b=0),
            )
            st.plotly_chart(fig_dist, use_container_width=True)

    # NDVI spatial preview
    if ndvi_before is not None and ndvi_after is not None:
        st.markdown('<div class="section-header">NDVI Spatial Overview (Real Sentinel-2)</div>', unsafe_allow_html=True)
        fig_heat, axes = plt.subplots(1, 2, figsize=(14,4), facecolor="#0d1117")
        for ax, data, label in [(axes[0],ndvi_before,f"Before — {before_start}"),
                                  (axes[1],ndvi_after, f"After  — {after_start}")]:
            im = ax.imshow(data, cmap=NDVI_CMAP, vmin=-0.1, vmax=0.8, interpolation="bilinear")
            ax.set_title(label, color="#5dba4f", fontsize=11, fontweight="bold")
            ax.axis("off")
            cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cb.ax.yaxis.set_tick_params(color="#c8d8c4")
            cb.ax.tick_params(colors="#c8d8c4")
        plt.tight_layout(pad=0.5)
        st.pyplot(fig_heat, use_container_width=True)
        plt.close(fig_heat)


# ══════════════════════════════════════════════
#  TAB 2 — CHANGE DETECTION
# ══════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">NDVI Change Detection (Sentinel-2)</div>', unsafe_allow_html=True)

    if ndvi_before is None or ndvi_after is None or diff is None:
        st.warning("One or both composite periods could not be fetched. Check sidebar errors.")
    else:
        fig_cd, axes = plt.subplots(1, 3, figsize=(16,5), facecolor="#0d1117")
        diff_cmap = mcolors.LinearSegmentedColormap.from_list("diff",["#c0392b","#ecf0f1","#27ae60"])

        for ax, arr, label, cmap, vmin, vmax in [
            (axes[0], ndvi_before, f"NDVI Before\n{before_start}",  NDVI_CMAP, -0.1, 0.8),
            (axes[1], ndvi_after,  f"NDVI After\n{after_start}",    NDVI_CMAP, -0.1, 0.8),
            (axes[2], diff,        "NDVI Difference\n(After−Before)", diff_cmap, -0.6, 0.6),
        ]:
            im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="bilinear")
            ax.set_title(label, color="#5dba4f", fontweight="bold")
            ax.axis("off"); ax.set_facecolor("#0d1117")
            plt.colorbar(im, ax=ax, fraction=0.046)
        plt.tight_layout(pad=0.5)
        st.pyplot(fig_cd, use_container_width=True)
        plt.close(fig_cd)

        # Classification maps
        st.markdown('<div class="section-header">Land Cover Classification</div>', unsafe_allow_html=True)
        class_labels = list(CLASS_COLORS.keys())
        class_to_int = {c:i for i,c in enumerate(class_labels)}
        cmap_cls     = mcolors.ListedColormap(list(CLASS_COLORS.values()))
        cls_before   = classify_ndvi(ndvi_before)
        cls_after    = classify_ndvi(ndvi_after)
        legend_patches = [Patch(color=v, label=k) for k,v in CLASS_COLORS.items()]

        fig_cls, ax2 = plt.subplots(1,2, figsize=(14,5), facecolor="#0d1117")
        for ax, cm, lab in [(ax2[0], cls_before, f"Before — {before_start}"),
                             (ax2[1], cls_after,  f"After  — {after_start}")]:
            arr_int = np.vectorize(class_to_int.get)(cm)
            ax.imshow(arr_int, cmap=cmap_cls, vmin=0, vmax=len(class_labels)-1, interpolation="nearest")
            ax.set_title(lab, color="#5dba4f", fontweight="bold")
            ax.axis("off"); ax.set_facecolor("#0d1117")
        ax2[1].legend(handles=legend_patches, loc="lower right", fontsize=8,
                      framealpha=0.7, facecolor="#0f1e12", labelcolor="#c8d8c4")
        plt.tight_layout(pad=0.5)
        st.pyplot(fig_cls, use_container_width=True)
        plt.close(fig_cls)

        # Summary table
        def class_counts(cls_map):
            total = cls_map.size
            return {c: (cls_map==c).sum()/total*area_km2*100 for c in class_labels}

        cnt_b = class_counts(cls_before); cnt_a = class_counts(cls_after)
        summary_rows = [{"Land Class": c,
                         "Before (ha)": round(cnt_b[c],1),
                         "After (ha)":  round(cnt_a[c],1),
                         "Change (ha)": round(cnt_a[c]-cnt_b[c],1),
                         "Change (%)":  round((cnt_a[c]-cnt_b[c])/cnt_b[c]*100 if cnt_b[c]>0 else 0,1)}
                        for c in class_labels]
        df_summary = pd.DataFrame(summary_rows)
        st.dataframe(df_summary, use_container_width=True, hide_index=True)

        # Donut charts
        col_b, col_a = st.columns(2)
        def donut(counts, title):
            labels = list(counts.keys()); values = list(counts.values())
            colors = [CLASS_COLORS[l] for l in labels]
            fig = go.Figure(go.Pie(
                labels=labels, values=[round(v,1) for v in values],
                hole=0.55, marker=dict(colors=colors, line=dict(color="#0d1117",width=2)),
                textfont=dict(color="#ffffff", size=11),
            ))
            fig.update_layout(**PLOTLY_TEMPLATE, height=300,
                title=dict(text=title, font=dict(color="#5dba4f",size=13)),
                showlegend=True, legend=dict(font=dict(color="#c8d8c4"),x=1.0),
                margin=dict(l=0,r=80,t=40,b=0))
            return fig
        with col_b: st.plotly_chart(donut(cnt_b, f"Before {before_start}"), use_container_width=True)
        with col_a: st.plotly_chart(donut(cnt_a, f"After {after_start}"),  use_container_width=True)


# ══════════════════════════════════════════════
#  TAB 3 — TIME SERIES & FORECAST
# ══════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">Vegetation Index Time Series (Sentinel-2 / MODIS)</div>', unsafe_allow_html=True)

    if ts is None or len(ts) < 2:
        st.warning("Time-series data unavailable. Check authentication and date range.")
    else:
        idx_choice = st.multiselect("Select Indices", ["NDVI","EVI","SAVI","NDWI","NBR"],
                                    default=["NDVI","EVI"], key="ts_idx")
        if idx_choice:
            fig_ts = go.Figure()
            for idx in idx_choice:
                if idx in ts.columns:
                    fig_ts.add_trace(go.Scatter(
                        x=ts["Date"], y=ts[idx], mode="lines+markers", name=idx,
                        line=dict(color=INDEX_COLORS[idx], width=2), marker=dict(size=5),
                    ))
            fig_ts.update_layout(
                **PLOTLY_TEMPLATE, height=380,
                title=dict(text="Monthly Vegetation Indices · Real GEE Data" if GEE_LIVE else "Monthly Indices · Demo",
                           font=dict(color="#5dba4f",size=15)),
                xaxis_title="Date", yaxis_title="Index Value",
                legend=dict(font=dict(color="#c8d8c4")),
                margin=dict(l=0,r=0,t=50,b=0),
            )
            st.plotly_chart(fig_ts, use_container_width=True)

        # Forecast
        st.markdown('<div class="section-header">Polynomial Regression Forecast (NDVI)</div>', unsafe_allow_html=True)
        fitted, forecast_vals, future_dates, r2, rmse = poly_forecast(
            ts["NDVI"].values, ts["Date"].values, n_forecast
        )

        fig_fc = go.Figure()
        fig_fc.add_trace(go.Scatter(x=ts["Date"], y=ts["NDVI"],
            mode="lines+markers", name="Observed (GEE)",
            line=dict(color="#5dba4f",width=2), marker=dict(size=5)))
        fig_fc.add_trace(go.Scatter(x=ts["Date"], y=fitted,
            mode="lines", name="Fitted",
            line=dict(color="#ffb74d",width=2,dash="dot")))
        fig_fc.add_trace(go.Scatter(x=future_dates, y=forecast_vals,
            mode="lines+markers", name="Forecast",
            line=dict(color="#ef5350",width=2,dash="dash"),
            marker=dict(size=6,symbol="diamond")))
        upper = forecast_vals + rmse; lower = forecast_vals - rmse
        fig_fc.add_trace(go.Scatter(
            x=list(future_dates)+list(future_dates[::-1]),
            y=list(upper)+list(lower[::-1]),
            fill="toself", fillcolor="rgba(239,83,80,0.15)",
            line=dict(color="rgba(0,0,0,0)"), name="±1 RMSE Band",
        ))
        fig_fc.update_layout(
            **PLOTLY_TEMPLATE, height=400,
            title=dict(text=f"NDVI Forecast  |  R²={r2:.3f}  RMSE={rmse:.4f}",
                       font=dict(color="#5dba4f",size=14)),
            xaxis_title="Date", yaxis_title="NDVI",
            legend=dict(font=dict(color="#c8d8c4")),
            margin=dict(l=0,r=0,t=50,b=0),
        )
        st.plotly_chart(fig_fc, use_container_width=True)

        # Mann-Kendall
        st.markdown('<div class="section-header">Mann-Kendall Trend Test (NDVI)</div>', unsafe_allow_html=True)
        m1,m2,m3,m4 = st.columns(4)
        m1.metric("Trend",       mk["trend"].split()[0])
        m2.metric("S statistic", mk["S"])
        m3.metric("Z score",     mk["Z"])
        m4.metric("p-value",     mk["p_value"])

        interp = ("🟢 Statistically significant **increasing** trend — vegetation recovering."
                  if mk["Z"]>1.96 else
                  "🔴 Statistically significant **decreasing** trend — possible deforestation."
                  if mk["Z"]<-1.96 else
                  "🟡 No statistically significant trend in the observed period.")
        st.markdown(f'<div class="info-box">{interp}</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════
#  TAB 4 — MULTI-INDEX
# ══════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">Multi-Index Spatial Analysis (After Period)</div>', unsafe_allow_html=True)

    if ndvi_after is None:
        st.warning("After-period data unavailable.")
    else:
        indices_to_show = {
            "NDVI": (after_data["NDVI"], NDVI_CMAP,   (-0.1,0.8), "Vegetation Density"),
            "EVI":  (after_data["EVI"],  "YlGn",      (-0.1,0.7), "Enhanced Vegetation"),
            "SAVI": (after_data["SAVI"], "RdYlGn",    (-0.1,0.7), "Soil-Adjusted Veg"),
            "NDWI": (after_data["NDWI"], "Blues",     (-0.3,0.5), "Water Content"),
            "NBR":  (after_data["NBR"],  "RdYlBu",    (-0.1,0.7), "Burn Ratio"),
        }

        fig_mi, axes_mi = plt.subplots(1,5, figsize=(20,4), facecolor="#0d1117")
        for ax,(name,(arr,cmap,vrange,desc)) in zip(axes_mi, indices_to_show.items()):
            im = ax.imshow(arr, cmap=cmap, vmin=vrange[0], vmax=vrange[1], interpolation="bilinear")
            ax.set_title(f"{name}\n{desc}", color="#5dba4f", fontsize=9, fontweight="bold")
            ax.axis("off"); ax.set_facecolor("#0d1117")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout(pad=0.3)
        st.pyplot(fig_mi, use_container_width=True)
        plt.close(fig_mi)

        # dNBR
        st.markdown('<div class="section-header">dNBR Burn / Disturbance Severity</div>', unsafe_allow_html=True)
        if dnbr_error:
            st.warning(f"dNBR unavailable: {dnbr_error}")
        else:
            fig_dnbr, ax_dnbr = plt.subplots(1,1, figsize=(8,4), facecolor="#0d1117")
            dnbr_cmap = mcolors.LinearSegmentedColormap.from_list(
                "dnbr",["#27ae60","#f9e79f","#e67e22","#c0392b","#7b241c"])
            im = ax_dnbr.imshow(dnbr, cmap=dnbr_cmap, vmin=-0.5, vmax=0.5, interpolation="bilinear")
            ax_dnbr.set_title("dNBR — Burn/Disturbance Severity", color="#5dba4f", fontweight="bold")
            ax_dnbr.axis("off")
            plt.colorbar(im, ax=ax_dnbr, fraction=0.02, pad=0.02, label="dNBR")
            plt.tight_layout()
            st.pyplot(fig_dnbr, use_container_width=True)
            plt.close(fig_dnbr)

        # Correlation matrix
        st.markdown('<div class="section-header">Index Correlation Matrix</div>', unsafe_allow_html=True)
        idx_flat = pd.DataFrame({
            k: v[0].flatten() for k,v in indices_to_show.items()
        })
        corr = idx_flat.corr()
        fig_corr = go.Figure(go.Heatmap(
            z=corr.values, x=corr.columns, y=corr.index,
            colorscale="RdYlGn", zmin=-1, zmax=1,
            text=np.round(corr.values,2), texttemplate="%{text}",
            textfont=dict(color="#ffffff",size=12),
            colorbar=dict(tickfont=dict(color="#c8d8c4")),
        ))
        fig_corr.update_layout(**PLOTLY_TEMPLATE, height=320,
            title=dict(text="Index Correlation Matrix", font=dict(color="#5dba4f",size=13)),
            margin=dict(l=0,r=0,t=40,b=0))
        st.plotly_chart(fig_corr, use_container_width=True)


# ══════════════════════════════════════════════
#  TAB 5 — HANSEN GFC
# ══════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-header">Hansen Global Forest Change 2023</div>', unsafe_allow_html=True)

    if gfc_error:
        st.error(f"GFC fetch failed: {gfc_error}")
    elif gfc_data:
        g1, g2, g3 = st.columns(3)
        g1.metric("Tree Cover 2000", f"{gfc_data['cover_pct']:.1f}%",
                  help="% pixels with >30% tree canopy in 2000")
        g2.metric("Cumulative Loss", f"{gfc_data['loss_pct']:.2f}%",
                  delta=f"-{gfc_data['loss_pct']:.2f}%", delta_color="inverse")
        g3.metric("Forest Gain",    f"{gfc_data['gain_pct']:.2f}%",
                  delta=f"+{gfc_data['gain_pct']:.2f}%")

        # Annual loss chart
        st.markdown('<div class="section-header">Annual Forest Loss (Hansen GFC 2001–2023)</div>', unsafe_allow_html=True)
        df_loss = gfc_data["annual_loss"]
        fig_al  = go.Figure(go.Bar(
            x=df_loss["Year"], y=df_loss["Loss_pct"].round(4),
            marker_color="#c0392b", text=df_loss["Loss_pct"].round(3),
            textposition="outside", textfont=dict(color="#c8d8c4"),
        ))
        fig_al.update_layout(
            **PLOTLY_TEMPLATE, height=360,
            title=dict(text="Annual Forest Loss (% of ROI pixels)", font=dict(color="#5dba4f",size=14)),
            xaxis_title="Year", yaxis_title="Loss (%)",
            margin=dict(l=0,r=0,t=50,b=0),
        )
        st.plotly_chart(fig_al, use_container_width=True)

        st.markdown(f"""
        <div class="info-box">
        <b>Source:</b> Hansen/UMD/Google/USGS/NASA Global Forest Change v1.11 (2023)<br>
        <b>Resolution:</b> 30 m Landsat-based<br>
        <b>Threshold:</b> ≥30% canopy cover<br>
        Data fetched live from Google Earth Engine.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("GFC data not available.")


# ══════════════════════════════════════════════
#  TAB 6 — STATISTICAL REPORT
# ══════════════════════════════════════════════
with tab6:
    st.markdown('<div class="section-header">Full Statistical Report</div>', unsafe_allow_html=True)

    stats_rows = []
    for period, arr in [("Before",ndvi_before),("After",ndvi_after),("Difference",diff)]:
        if arr is not None:
            stats_rows.append({
                "Period": period, "Mean":  round(float(arr.mean()),4),
                "Std Dev": round(float(arr.std()),4), "Min": round(float(arr.min()),4),
                "Max": round(float(arr.max()),4),    "Median": round(float(np.median(arr)),4),
                "P25": round(float(np.percentile(arr,25)),4),
                "P75": round(float(np.percentile(arr,75)),4),
            })
    if stats_rows:
        st.dataframe(pd.DataFrame(stats_rows), use_container_width=True, hide_index=True)

    if ts is not None:
        st.markdown('<div class="section-header">Time Series Statistics</div>', unsafe_allow_html=True)
        st.dataframe(ts.drop(columns="Date").describe().T.round(4), use_container_width=True)

    # Auto interpretation
    st.markdown('<div class="section-header">Auto-Interpretation</div>', unsafe_allow_html=True)
    if ndvi_before is not None and ndvi_after is not None:
        nb_mean = float(ndvi_before.mean())
        na_mean = float(ndvi_after.mean())
        chg_pct = (na_mean - nb_mean) / abs(nb_mean) * 100 if nb_mean != 0 else 0
        parts = [
            f"**Study area:** {lat:.4f}°N, {lon:.4f}°E — {area_km2:.0f} km².",
            f"**Data source:** {'Real-time Sentinel-2 via GEE' if GEE_LIVE else 'Synthetic demo data'}.",
            f"**NDVI change:** {nb_mean:.3f} → {na_mean:.3f} ({chg_pct:+.1f}%).",
            f"**Forest cover:** {cover_before:.0f} ha → {cover_after:.0f} ha ({delta_cover:+.0f} ha).",
            f"**Trend:** {mk['trend']} (Z={mk['Z']}, p={mk['p_value']}).",
        ]
        if gfc_data:
            parts.append(f"**Hansen GFC:** {gfc_data['cover_pct']:.1f}% tree cover in 2000; "
                         f"cumulative loss {gfc_data['loss_pct']:.2f}%.")
        if chg_pct < -5:
            parts.append("⚠️ **Alert:** Significant vegetation loss — possible deforestation or drought stress.")
        elif chg_pct > 5:
            parts.append("✅ **Positive signal:** Vegetation density improved — possible reforestation or good rainfall.")
        else:
            parts.append("ℹ️ **Stable:** Vegetation cover is relatively stable.")
        box_cls = "alert-box" if chg_pct < -5 else "info-box"
        st.markdown(f'<div class="{box_cls}">'+"<br>".join(parts)+"</div>", unsafe_allow_html=True)

    # Export
    st.markdown('<div class="section-header">Export Data</div>', unsafe_allow_html=True)
    dl1, dl2, dl3 = st.columns(3)
    if ts is not None:
        dl1.download_button("⬇ Time Series CSV", ts.to_csv(index=False).encode(),
                            "time_series_gee.csv","text/csv")
    if stats_rows:
        dl2.download_button("⬇ NDVI Stats CSV",
                            pd.DataFrame(stats_rows).to_csv(index=False).encode(),
                            "ndvi_stats_gee.csv","text/csv")
    if gfc_data:
        dl3.download_button("⬇ Annual Loss CSV",
                            gfc_data["annual_loss"].to_csv(index=False).encode(),
                            "annual_loss_gee.csv","text/csv")


# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#4a6a44;font-size:0.8rem;'>"
    "🛰️ Real-Time Forest Analysis Dashboard · "
    "Sentinel-2 SR + Hansen GFC + MODIS · "
    "Powered by Google Earth Engine & Streamlit"
    "</div>",
    unsafe_allow_html=True,
)
