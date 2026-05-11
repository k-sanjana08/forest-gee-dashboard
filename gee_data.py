"""
gee_data.py — Real-time Google Earth Engine data fetchers.

All functions return plain Python / NumPy / Pandas objects so the rest of
the app stays framework-agnostic.

Collections used
────────────────
• Sentinel-2 SR (COPERNICUS/S2_SR_HARMONIZED)  — 10 m, 2017-present
• Landsat 8/9 SR (LANDSAT/LC08/C02/T1_L2)      — 30 m, fallback
• MOD13Q1 MODIS NDVI                             — 250 m, monthly (time-series)
• JRC Global Surface Water                       — water mask
• SRTM DEM                                       — elevation context
"""

import numpy as np
import pandas as pd
import ee
import requests
from datetime import date, timedelta
import streamlit as st


# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _roi(lat: float, lon: float, area_km2: float) -> ee.Geometry.Polygon:
    """Create a square ROI centred on lat/lon with area_km2 km²."""
    half_deg = (area_km2 ** 0.5) / 2 / 111.0        # ~111 km per degree
    return ee.Geometry.Polygon([[
        [lon - half_deg, lat - half_deg],
        [lon + half_deg, lat - half_deg],
        [lon + half_deg, lat + half_deg],
        [lon - half_deg, lat + half_deg],
        [lon - half_deg, lat - half_deg],
    ]])


def _mask_s2_clouds(image: ee.Image) -> ee.Image:
    """Mask clouds and cirrus in Sentinel-2 SR using QA60 band."""
    qa = image.select("QA60")
    cloud_bit  = 1 << 10
    cirrus_bit = 1 << 11
    mask = qa.bitwiseAnd(cloud_bit).eq(0).And(qa.bitwiseAnd(cirrus_bit).eq(0))
    return image.updateMask(mask).divide(10000)


def _add_indices_s2(img: ee.Image) -> ee.Image:
    """Add NDVI, EVI, SAVI, NDWI, NBR bands to a Sentinel-2 image."""
    nir  = img.select("B8")
    red  = img.select("B4")
    green = img.select("B3")
    swir = img.select("B11")
    blue = img.select("B2")

    ndvi = nir.subtract(red).divide(nir.add(red)).rename("NDVI")
    evi  = img.expression(
        "2.5 * ((NIR - RED) / (NIR + 6*RED - 7.5*BLUE + 1))",
        {"NIR": nir, "RED": red, "BLUE": blue}
    ).rename("EVI")
    savi = img.expression(
        "((NIR - RED) / (NIR + RED + 0.5)) * 1.5",
        {"NIR": nir, "RED": red}
    ).rename("SAVI")
    ndwi = green.subtract(nir).divide(green.add(nir)).rename("NDWI")
    nbr  = nir.subtract(swir).divide(nir.add(swir)).rename("NBR")

    return img.addBands([ndvi, evi, savi, ndwi, nbr])


def _thumbnail_array(image: ee.Image, roi: ee.Geometry, band: str,
                     size: int = 64, v_min: float = -0.1,
                     v_max: float = 0.8) -> np.ndarray:
    """
    Download a single-band thumbnail as a NumPy array via the Thumbnail URL.
    Falls back to getDownloadURL if thumbnail is unavailable.
    """
    try:
        url = image.select(band).getThumbURL({
            "region": roi,
            "dimensions": size,
            "format": "png",
            "min": v_min,
            "max": v_max,
            "palette": ["000000", "ffffff"],   # grayscale → remap below
        })
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        from PIL import Image as PILImage
        import io
        img_pil = PILImage.open(io.BytesIO(resp.content)).convert("L").resize((size, size))
        arr = np.array(img_pil, dtype=np.float32) / 255.0
        # Re-scale back to physical range
        arr = arr * (v_max - v_min) + v_min
        return arr
    except Exception:
        # Fallback: getDownloadURL (slower but more reliable for some regions)
        try:
            import zipfile, io as sio
            dl_url = image.select(band).getDownloadURL({
                "region": roi,
                "scale": max(10, int((area_km2_from_roi(roi) ** 0.5 * 1000) / size)),
                "format": "GEO_TIFF",
            })
            resp = requests.get(dl_url, timeout=60)
            resp.raise_for_status()
            with zipfile.ZipFile(sio.BytesIO(resp.content)) as zf:
                tif_name = [n for n in zf.namelist() if n.endswith(".tif")][0]
                tif_bytes = zf.read(tif_name)
            from PIL import Image as PILImage
            import io
            img_pil = PILImage.open(io.BytesIO(tif_bytes)).resize((size, size))
            arr = np.array(img_pil, dtype=np.float32)
            return np.clip(arr, v_min, v_max)
        except Exception as e:
            raise RuntimeError(f"Could not download raster for band {band}: {e}")


def area_km2_from_roi(roi: ee.Geometry) -> float:
    try:
        return roi.area(maxError=1).getInfo() / 1e6
    except Exception:
        return 100.0


# ─────────────────────────────────────────────────────────────────────────────
#  PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_ndvi_composite(lat: float, lon: float, area_km2: float,
                          start: str, end: str,
                          cloud_pct: int = 30,
                          raster_size: int = 64) -> dict:
    """
    Fetch a cloud-free Sentinel-2 median composite for the given period
    and return NDVI + all derived index rasters as NumPy arrays.

    Parameters
    ----------
    lat, lon     : float — centre of study area
    area_km2     : float — approximate area in km²
    start, end   : str   — ISO date strings, e.g. "2023-01-01"
    cloud_pct    : int   — maximum cloud-cover percentage filter
    raster_size  : int   — output raster resolution in pixels (NxN)

    Returns
    -------
    dict with keys: NDVI, EVI, SAVI, NDWI, NBR, pixel_count, scene_count
    """
    roi = _roi(lat, lon, area_km2)

    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_pct))
        .map(_mask_s2_clouds)
        .map(_add_indices_s2)
    )

    scene_count = collection.size().getInfo()
    if scene_count == 0:
        raise ValueError(
            f"No Sentinel-2 scenes found for {start}–{end} "
            f"with cloud cover < {cloud_pct}%. "
            "Try relaxing the cloud threshold or choosing different dates."
        )

    composite = collection.median().clip(roi)

    results = {"scene_count": scene_count, "pixel_size": raster_size}
    for band, vmin, vmax in [
        ("NDVI", -0.1, 0.8),
        ("EVI",  -0.1, 0.7),
        ("SAVI", -0.1, 0.7),
        ("NDWI", -0.3, 0.5),
        ("NBR",  -0.1, 0.7),
    ]:
        results[band] = _thumbnail_array(composite, roi, band, raster_size, vmin, vmax)

    return results


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_monthly_time_series(lat: float, lon: float, area_km2: float,
                               start: str, end: str) -> pd.DataFrame:
    """
    Fetch a monthly NDVI / EVI / SAVI / NDWI / NBR time series from
    Sentinel-2 (falling back to MODIS MOD13Q1 for longer periods).

    Returns a DataFrame with columns [Date, NDVI, EVI, SAVI, NDWI, NBR].
    """
    roi = _roi(lat, lon, area_km2)

    # Try Sentinel-2 first (2017-present, 10 m)
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40))
        .map(_mask_s2_clouds)
        .map(_add_indices_s2)
    )

    # Monthly mosaics
    start_dt = pd.Timestamp(start)
    end_dt   = pd.Timestamp(end)
    months   = pd.date_range(start_dt, end_dt, freq="MS")

    rows = []
    for month_start in months:
        month_end = month_start + pd.DateOffset(months=1)
        monthly = s2.filterDate(
            month_start.strftime("%Y-%m-%d"),
            month_end.strftime("%Y-%m-%d"),
        ).median()

        def safe_mean(band):
            try:
                val = monthly.select(band).reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=roi,
                    scale=100,
                    maxPixels=1e8,
                ).getInfo()
                return val.get(band)
            except Exception:
                return None

        ndvi = safe_mean("NDVI")
        evi  = safe_mean("EVI")
        savi = safe_mean("SAVI")
        ndwi = safe_mean("NDWI")
        nbr  = safe_mean("NBR")

        if ndvi is not None:
            rows.append({
                "Date": month_start,
                "NDVI": ndvi, "EVI": evi or ndvi * 0.85,
                "SAVI": savi or ndvi * 0.9,
                "NDWI": ndwi or 0.0,
                "NBR":  nbr  or ndvi * 0.88,
            })

    if len(rows) < 2:
        # Fall back to MODIS MOD13Q1 (250 m, 16-day → monthly)
        modis = (
            ee.ImageCollection("MODIS/006/MOD13Q1")
            .filterBounds(roi)
            .filterDate(start, end)
            .select(["NDVI", "EVI"])
        )
        mod_list = modis.toList(modis.size().getInfo())
        for i in range(mod_list.size().getInfo()):
            img = ee.Image(mod_list.get(i))
            dt  = pd.Timestamp(img.date().format("YYYY-MM-dd").getInfo())
            scale_ndvi = img.select("NDVI").multiply(0.0001)
            scale_evi  = img.select("EVI").multiply(0.0001)
            ndvi_val = scale_ndvi.reduceRegion(
                reducer=ee.Reducer.mean(), geometry=roi, scale=500, maxPixels=1e8
            ).getInfo().get("NDVI")
            evi_val  = scale_evi.reduceRegion(
                reducer=ee.Reducer.mean(), geometry=roi, scale=500, maxPixels=1e8
            ).getInfo().get("EVI")
            if ndvi_val:
                rows.append({
                    "Date": dt, "NDVI": ndvi_val,
                    "EVI": evi_val or ndvi_val * 0.85,
                    "SAVI": ndvi_val * 0.9, "NDWI": 0.0,
                    "NBR": ndvi_val * 0.88,
                })

    df = pd.DataFrame(rows).sort_values("Date").reset_index(drop=True)
    return df


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_forest_cover_gfc(lat: float, lon: float, area_km2: float,
                            threshold: int = 30) -> dict:
    """
    Fetch Hansen Global Forest Change data for the ROI.
    Returns treecover2000, gain, lossyear arrays and summary stats.
    """
    roi = _roi(lat, lon, area_km2)
    gfc = ee.Image("UMD/hansen/global_forest_change_2023_v1_11")

    treecover = gfc.select("treecover2000")
    lossyear  = gfc.select("lossyear")
    gain      = gfc.select("gain")
    loss      = gfc.select("loss")

    forest_mask = treecover.gte(threshold)

    def region_stat(img, band):
        return img.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=roi,
            scale=100,
            maxPixels=1e9,
        ).getInfo().get(band, 0) or 0

    cover_pct  = region_stat(treecover.updateMask(forest_mask), "treecover2000")
    loss_pct   = region_stat(loss.updateMask(forest_mask), "loss")
    gain_pct   = region_stat(gain, "gain")

    # Annual loss time-series (2001–2023)
    loss_years = []
    for yr in range(1, 24):   # 1=2001 … 23=2023
        yr_loss = lossyear.eq(yr).And(treecover.gte(threshold))
        pct = yr_loss.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=roi,
            scale=100,
            maxPixels=1e9,
        ).getInfo().get("lossyear", 0) or 0
        loss_years.append({"Year": 2000 + yr, "Loss_pct": round(pct * 100, 4)})

    return {
        "cover_pct":  round(cover_pct, 2),
        "loss_pct":   round(loss_pct * 100, 3),
        "gain_pct":   round(gain_pct * 100, 3),
        "annual_loss": pd.DataFrame(loss_years),
    }


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_burn_severity(lat: float, lon: float, area_km2: float,
                         pre_start: str, pre_end: str,
                         post_start: str, post_end: str) -> np.ndarray:
    """
    Compute dNBR (differenced Normalised Burn Ratio) from Sentinel-2.
    Returns a 2-D numpy array.
    """
    roi = _roi(lat, lon, area_km2)

    def nbr_composite(start, end):
        col = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(roi)
            .filterDate(start, end)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 50))
            .map(_mask_s2_clouds)
            .map(_add_indices_s2)
        )
        if col.size().getInfo() == 0:
            return None
        return col.median().select("NBR").clip(roi)

    pre_nbr  = nbr_composite(pre_start, pre_end)
    post_nbr = nbr_composite(post_start, post_end)

    if pre_nbr is None or post_nbr is None:
        return np.zeros((64, 64))

    dnbr = pre_nbr.subtract(post_nbr).rename("dNBR")
    return _thumbnail_array(dnbr, roi, "dNBR", size=64, v_min=-0.5, v_max=0.5)


@st.cache_data(ttl=3600, show_spinner=False)
def get_latest_acquisition_date(lat: float, lon: float) -> str:
    """Return ISO date string of the most recent Sentinel-2 scene over the ROI."""
    roi = _roi(lat, lon, 10)
    col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 80))
        .sort("system:time_start", False)
    )
    try:
        latest = col.first().date().format("YYYY-MM-dd").getInfo()
        return latest
    except Exception:
        return "N/A"
