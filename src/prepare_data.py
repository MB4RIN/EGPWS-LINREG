"""Build the regression dataset from ADS-B approach flights and a terrain model.

Steps
1. Load 24 low-level calibration flights (OpenSky ADS-B, 5 s sampling) around 24 airports.
2. Download the Copernicus DEM GLO-90 tiles under each flight (AWS Open Data, no login).
3. For every point compute terrain elevation, height above terrain (AGL) and the
   terrain under the straight-line position 60 s ahead (classic TAWS look-ahead).
4. Target: real AGL 60 s later. Save one row per point to data/approach_dataset.csv.

Run:  python src/prepare_data.py
"""
from pathlib import Path
import math
import urllib.request

import numpy as np
import pandas as pd
import rasterio

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DEM_DIR = ROOT / "data" / "dem"
OUT = ROOT / "data" / "approach_dataset.csv"

HORIZON_S = 60          # look-ahead time, seconds
STEP_S = 5              # ADS-B sampling of the sample flights
FT_PER_M = 3.28084
KT_TO_MS = 0.514444

# Rough terrain type of each airport, used only for the report tables
MOUNTAIN = {"ajaccio", "funchal", "guatemala", "kingston", "kiruna", "nice",
            "vancouver", "kota_kinabalu", "liege_sprimont", "noumea"}

DEM_URL = ("https://copernicus-dem-90m.s3.amazonaws.com/"
           "Copernicus_DSM_COG_30_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM/"
           "Copernicus_DSM_COG_30_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM.tif")


def tile_name(lat_floor: int, lon_floor: int) -> str:
    ns = "N" if lat_floor >= 0 else "S"
    ew = "E" if lon_floor >= 0 else "W"
    return DEM_URL.format(ns=ns, lat=abs(lat_floor), ew=ew, lon=abs(lon_floor))


class Terrain:
    """Terrain elevation in metres from Copernicus GLO-90 tiles (sea = 0 m)."""

    def __init__(self):
        DEM_DIR.mkdir(parents=True, exist_ok=True)
        self.tiles = {}

    def _tile(self, la: int, lo: int):
        key = (la, lo)
        if key not in self.tiles:
            path = DEM_DIR / f"dem_{la}_{lo}.tif"
            if not path.exists():
                try:
                    urllib.request.urlretrieve(tile_name(la, lo), path)
                    print("  downloaded DEM tile", la, lo)
                except Exception:          # no tile = open sea
                    path.write_bytes(b"")
            if path.stat().st_size == 0:
                self.tiles[key] = None
            else:
                ds = rasterio.open(path)
                self.tiles[key] = (ds, ds.read(1))
        return self.tiles[key]

    def elevation(self, lat, lon):
        lat = np.asarray(lat, float)
        lon = np.asarray(lon, float)
        out = np.zeros(lat.shape)
        la_f = np.floor(lat).astype(int)
        lo_f = np.floor(lon).astype(int)
        for la, lo in set(zip(la_f.tolist(), lo_f.tolist())):
            m = (la_f == la) & (lo_f == lo)
            t = self._tile(la, lo)
            if t is None:
                continue
            ds, arr = t
            rows, cols = rasterio.transform.rowcol(ds.transform, lon[m], lat[m])
            rows = np.clip(np.asarray(rows), 0, arr.shape[0] - 1)
            cols = np.clip(np.asarray(cols), 0, arr.shape[1] - 1)
            out[m] = arr[rows, cols]
        return np.where(out < -100, 0, out)   # nodata -> sea level


def project(lat, lon, track_deg, dist_m):
    """Straight-line position after dist_m along the track (flat earth, short range)."""
    r = 6371000.0
    tr = np.radians(track_deg)
    dlat = dist_m * np.cos(tr) / r
    dlon = dist_m * np.sin(tr) / (r * np.cos(np.radians(lat)))
    return lat + np.degrees(dlat), lon + np.degrees(dlon)


def build_flight(path: Path, terrain: Terrain) -> pd.DataFrame:
    name = path.name.replace(".json.gz", "")
    df = pd.read_json(path).sort_values("timestamp").reset_index(drop=True)
    df = df.dropna(subset=["latitude", "longitude", "altitude", "groundspeed",
                           "track", "vertical_rate"])
    # regular 5 s grid so that "60 s ahead" is a fixed row shift
    df = df.set_index("timestamp").resample(f"{STEP_S}s").mean(numeric_only=True)
    df = df.interpolate(limit=2).dropna().reset_index()

    df["terrain_ft"] = terrain.elevation(df.latitude, df.longitude) * FT_PER_M
    df["agl_ft"] = df.altitude - df.terrain_ft

    dist = df.groundspeed * KT_TO_MS * HORIZON_S
    plat, plon = project(df.latitude.values, df.longitude.values, df.track.values, dist.values)
    df["terrain_ahead_ft"] = terrain.elevation(plat, plon) * FT_PER_M
    # rule-based look-ahead: keep vertical speed and track for 60 s
    df["baseline_agl60_ft"] = (df.altitude + df.vertical_rate * HORIZON_S / 60.0
                               - df.terrain_ahead_ft)

    shift = HORIZON_S // STEP_S
    future = df.shift(-shift)
    gap_ok = (future.timestamp - df.timestamp).dt.total_seconds() == HORIZON_S
    df["target_agl60_ft"] = future.agl_ft.where(gap_ok)

    df["airport"] = name
    df["terrain_type"] = "mountain/coastal" if name in MOUNTAIN else "flat"
    return df.dropna(subset=["target_agl60_ft"])


def main():
    terrain = Terrain()
    frames = []
    for path in sorted(RAW.glob("*.json.gz")):
        print("flight", path.name)
        frames.append(build_flight(path, terrain))
    data = pd.concat(frames, ignore_index=True)

    # approach-like low-level segment: airborne and below 3,000 ft above terrain
    data = data[(data.groundspeed > 60) & (data.agl_ft.between(0, 3000))]
    cols = ["airport", "terrain_type", "timestamp", "latitude", "longitude",
            "altitude", "groundspeed", "track", "vertical_rate",
            "terrain_ft", "agl_ft", "terrain_ahead_ft",
            "baseline_agl60_ft", "target_agl60_ft"]
    data[cols].round({c: 3 for c in cols[3:]}).to_csv(OUT, index=False)
    print(f"saved {len(data)} rows from {data.airport.nunique()} airports -> {OUT}")


if __name__ == "__main__":
    main()
