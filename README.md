# 🛰️ Real-Time Forest Analysis Dashboard

Powered by **Google Earth Engine · Sentinel-2 SR · Hansen GFC · MODIS**

---

## What changed from the original

| Original (`forest_app`) | This version (`forest_app_gee`) |
|---|---|
| 100% synthetic/random NumPy data | **Real Sentinel-2 imagery via GEE API** |
| Static seeded random number generator | **Live cloud-free composites per your date range** |
| Fake NDVI, EVI, SAVI, NDWI, NBR | **Real spectral indices from band math** |
| No forest cover baseline | **Hansen GFC 2023 tree cover + annual loss 2001–2023** |
| Sidebar note: "replace with GEE calls" | **All GEE calls implemented** |
| No authentication | **Service-account or persistent credential auth** |
| 5 tabs | **6 tabs + Hansen GFC tab** |

---

## Quick Start

### 1. Install dependencies

```bash
cd forest_app_gee
pip install -r requirements.txt
```

### 2. Authenticate with Google Earth Engine

**Option A — Service Account (recommended for production / Cloud Run)**

1. Go to [Google Cloud Console](https://console.cloud.google.com/iam-admin/serviceaccounts)
2. Create a service account, download the JSON key
3. Register the service account email at https://code.earthengine.google.com/register
4. Either:
   - Set env var: `export GEE_SERVICE_ACCOUNT_KEY=$(cat your-key.json)`
   - Or upload the JSON file via the sidebar when the app starts

**Option B — Personal credentials (local dev only)**

```bash
earthengine authenticate
# Follow the browser prompt — saves credentials to ~/.config/earthengine/
```

### 3. Run

```bash
streamlit run app.py
```

---

## Architecture

```
forest_app_gee/
├── app.py              # Main Streamlit dashboard
├── gee_auth.py         # GEE authentication (service account / persistent)
├── gee_data.py         # GEE data fetchers (Sentinel-2, Hansen GFC, MODIS)
├── requirements.txt    # Python dependencies
└── .streamlit/
    └── config.toml     # Theme + server config
```

### `gee_data.py` — Data Sources

| Function | Collection | Resolution | Use |
|---|---|---|---|
| `fetch_ndvi_composite` | `COPERNICUS/S2_SR_HARMONIZED` | 10 m | NDVI/EVI/SAVI/NDWI/NBR rasters |
| `fetch_monthly_time_series` | S2 → MODIS fallback | 10–250 m | Monthly index time-series |
| `fetch_forest_cover_gfc` | `UMD/hansen/global_forest_change_2023_v1_11` | 30 m | Tree cover + annual loss |
| `fetch_burn_severity` | `COPERNICUS/S2_SR_HARMONIZED` | 10 m | dNBR burn severity |
| `get_latest_acquisition_date` | `COPERNICUS/S2_SR_HARMONIZED` | — | Latest scene date |

### Caching

- Rasters (composites, burn severity): **1-hour TTL** via `@st.cache_data(ttl=3600)`
- Hansen GFC: **24-hour TTL** (changes only once per year)
- Refreshes automatically when you change coordinates or dates

---

## Demo Mode

If GEE is not authenticated, the app runs in **Demo Mode** with synthetic data
(identical to the original dashboard) so you can explore the UI without credentials.
A banner clearly marks when you are in demo vs. live mode.

---

## Performance Tips

- Keep **Area** ≤ 500 km² for fast composites (GEE timeout at ~60 s)
- Use **raster resolution 64 px** (default) for quick loads; 96–128 px for publications
- The **cloud cover threshold** slider trades data availability vs. quality
- For large areas / long time ranges, use the **MODIS fallback** (250 m) — it returns faster

---

## Deployment

### Docker / Cloud Run

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
ENV GEE_SERVICE_ACCOUNT_KEY='{"type":"service_account",...}'
CMD ["streamlit", "run", "app.py", "--server.port=8080"]
```

### Streamlit Cloud

1. Push to GitHub
2. Add `GEE_SERVICE_ACCOUNT_KEY` as a **Secret** in Streamlit Cloud settings
3. Deploy — the app will auto-authenticate on startup
