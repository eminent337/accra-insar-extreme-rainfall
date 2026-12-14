#!/usr/bin/env python3
"""
Fetch real open-access Earth observation and climate datasets for Greater Accra:
1. Open-Meteo ERA5 Archive daily precipitation & mean temperature (1990-2024)
2. Copernicus GLO-30 30m DEM (Cloud-Optimized GeoTIFF windowed read)
3. Microsoft Planetary Computer STAC Sentinel-1 RTC scene catalog
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

ACCRA_LAT = 5.6037
ACCRA_LON = -0.1870
ACCRA_BBOX = (-0.35, 5.50, -0.05, 5.70)  # west, south, east, north


def fetch_era5_rainfall() -> Path:
    chunks = []
    for y0 in range(1990, 2025, 5):
        y1 = min(y0 + 4, 2024)
        url = (
            "https://archive-api.open-meteo.com/v1/archive"
            f"?latitude={ACCRA_LAT}&longitude={ACCRA_LON}"
            f"&start_date={y0}-01-01&end_date={y1}-12-31"
            "&daily=precipitation_sum,temperature_2m_mean"
            "&timezone=UTC"
        )
        with urllib.request.urlopen(url, timeout=30) as resp:
            payload = json.loads(resp.read())
        daily = payload["daily"]
        chunks.append(
            pd.DataFrame(
                {
                    "date": daily["time"],
                    "precipitation_mm": daily["precipitation_sum"],
                    "temperature_c": daily["temperature_2m_mean"],
                    "source": "Open-Meteo_ERA5_Archive",
                }
            )
        )

    df = pd.concat(chunks, ignore_index=True)
    df["precipitation_mm"] = pd.to_numeric(df["precipitation_mm"], errors="coerce").fillna(0.0)
    df["temperature_c"] = pd.to_numeric(df["temperature_c"], errors="coerce").ffill().bfill()

    out_path = DATA_DIR / "accra_rainfall_era5_1990_2024.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved real ERA5 rainfall: {len(df)} rows -> {out_path}")
    return out_path


def fetch_copernicus_dem() -> Path:
    import rasterio
    from rasterio.windows import from_bounds

    cog_href = (
        "https://copernicus-dem-30m.s3.amazonaws.com/"
        "Copernicus_DSM_COG_10_N05_00_W001_00_DEM/"
        "Copernicus_DSM_COG_10_N05_00_W001_00_DEM.tif"
    )

    out_tif = DATA_DIR / "accra_dem_copernicus_glo30.tif"
    with rasterio.open(cog_href) as src:
        win = from_bounds(*ACCRA_BBOX, transform=src.transform)
        win = win.round_offsets().round_lengths()
        dem = src.read(1, window=win)
        transform = src.window_transform(win)
        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            height=dem.shape[0],
            width=dem.shape[1],
            transform=transform,
            compress="deflate",
        )
        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(dem, 1)

    print(
        f"Saved real Copernicus GLO-30 DEM: shape={dem.shape}, "
        f"min={float(np.nanmin(dem)):.1f}m, max={float(np.nanmax(dem)):.1f}m -> {out_tif}"
    )
    return out_tif


def fetch_sentinel1_catalog() -> Path:
    stac_url = (
        "https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-1-rtc/items"
        f"?bbox={ACCRA_BBOX[0]},{ACCRA_BBOX[1]},{ACCRA_BBOX[2]},{ACCRA_BBOX[3]}&limit=25"
    )
    with urllib.request.urlopen(stac_url, timeout=30) as resp:
        stac = json.loads(resp.read())

    rows = []
    for feat in stac.get("features", []):
        props = feat.get("properties", {})
        rows.append(
            {
                "stac_id": feat.get("id"),
                "datetime": props.get("datetime"),
                "platform": props.get("platform"),
                "orbit_state": props.get("sat:orbit_state"),
                "relative_orbit": props.get("sat:relative_orbit"),
                "instrument_mode": props.get("sar:instrument_mode"),
                "polarizations": ",".join(props.get("sar:polarizations", [])),
            }
        )

    df = pd.DataFrame(rows)
    out_csv = DATA_DIR / "accra_sentinel1_stac_catalog.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved real Sentinel-1 STAC catalog: {len(df)} scenes -> {out_csv}")
    return out_csv


if __name__ == "__main__":
    fetch_era5_rainfall()
    fetch_copernicus_dem()
    fetch_sentinel1_catalog()
