import json
import logging
import os
import sys
from glob import glob

import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import interp1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DATA_DIR, PROCESSED_DIR, SPLIT_TEMPORAL, LOOKBACK

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

ERA5_DIR = os.path.join(DATA_DIR, "era5land_tmp")
POWER_DIR = os.path.join(DATA_DIR, "nasapower_tmp")

ERA5_VARS = {
    "t2m": "2m_temperature",
    "d2m": "2m_dewpoint_temperature",
    "sp": "surface_pressure",
    "u10": "10m_u_component_of_wind",
    "v10": "10m_v_component_of_wind",
}

POWER_VARS = ["T2M", "RH2M", "WS2M", "ALLSKY_SFC_SW_DWN"]


def cargar_chirps():
    ruta = os.path.join(DATA_DIR, "chirps_dmq_2000_2025.nc")
    ds = xr.open_dataset(ruta)
    serie = ds["precipitacion"].mean(dim=["lat", "lon"]).to_series()
    serie.index = pd.to_datetime(serie.index)
    serie.name = "precip"
    ds.close()
    return serie


def cargar_era5():
    dfs = {}
    for nombre_interno, nombre_variable in ERA5_VARS.items():
        rutas = sorted(glob(os.path.join(ERA5_DIR, f"era5land_{nombre_variable}_*.nc")))
        if not rutas:
            continue
        ds = xr.open_mfdataset(rutas, combine="by_coords")

        coords = set(ds.coords) | set(ds.dims)
        dim_tiempo = "valid_time" if "valid_time" in coords else "time"
        dim_lat = "latitude" if "latitude" in coords else "lat"
        dim_lon = "longitude" if "longitude" in coords else "lon"

        ignorar = {dim_tiempo, dim_lat, dim_lon, "number", "expver", "step"}
        var_nc = [v for v in ds.data_vars if v not in ignorar][0]

        dims_espaciales = [d for d in ds[var_nc].dims if d == dim_lat or d == dim_lon]
        arr = ds[var_nc].mean(dim=dims_espaciales).values
        tiempos = pd.to_datetime(ds[dim_tiempo].values)
        dfs[nombre_interno] = pd.Series(arr, index=tiempos, name=nombre_interno)
        ds.close()

    if not dfs:
        return pd.DataFrame()

    df = pd.DataFrame(dfs)

    if "t2m" in df.columns and "d2m" in df.columns:
        T = df["t2m"] - 273.15
        Td = df["d2m"] - 273.15
        df["rh"] = 100 * (np.exp((17.625 * Td) / (243.04 + Td)) / np.exp((17.625 * T) / (243.04 + T)))
        df["rh"] = df["rh"].clip(0, 100)

    if "u10" in df.columns and "v10" in df.columns:
        df["ws"] = np.sqrt(df["u10"] ** 2 + df["v10"] ** 2)

    df = df.drop(columns=["d2m"], errors="ignore")
    return df


def cargar_nasapower():
    rutas = sorted(glob(os.path.join(POWER_DIR, "nasapower_dmq_*.nc")))
    if not rutas:
        return pd.DataFrame()

    ds = xr.open_mfdataset(rutas, combine="by_coords")
    dfs = {}
    for var in POWER_VARS:
        if var in ds.data_vars:
            s = ds[var]
            for dim in [d for d in s.dims if d != "time"]:
                s = s.mean(dim=dim)
            dfs[var] = s.to_series()
    ds.close()

    df = pd.DataFrame(dfs)
    df.index = pd.to_datetime(df.index)
    return df


def cargar_oni_diario(fecha_inicio, fecha_fin):
    ruta = os.path.join(DATA_DIR, "oni_2000_2025.csv")
    if not os.path.exists(ruta):
        return pd.Series(dtype=float)

    df = pd.read_csv(ruta)

    MES_CENTRAL = {
        "DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4,
        "AMJ": 5, "MJJ": 6, "JJA": 7, "JAS": 8,
        "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12,
    }

    registros = []
    for _, row in df.iterrows():
        seas = row["SEAS"].strip()
        if seas in MES_CENTRAL:
            fecha = pd.Timestamp(year=int(row["YR"]), month=MES_CENTRAL[seas], day=15)
            registros.append({"fecha": fecha, "oni": float(row["ANOM"])})

    df_oni = pd.DataFrame(registros).sort_values("fecha").drop_duplicates("fecha").set_index("fecha")

    fechas_diarias = pd.date_range(fecha_inicio, fecha_fin, freq="D")
    ts_origen = df_oni.index.astype(np.int64)
    ts_destino = fechas_diarias.astype(np.int64)

    f_interp = interp1d(ts_origen, df_oni["oni"].values, kind="linear", bounds_error=False, fill_value="extrapolate")
    return pd.Series(f_interp(ts_destino), index=fechas_diarias, name="oni_anom")


def agregar_variables_derivadas(df):
    df["precip_acc3"] = df["precip"].rolling(window=3, min_periods=1).sum()
    df["precip_acc7"] = df["precip"].rolling(window=7, min_periods=1).sum()

    mes = df.index.month
    df["mes_sin"] = np.sin(2 * np.pi * mes / 12)
    df["mes_cos"] = np.cos(2 * np.pi * mes / 12)
    return df


def normalizar(df, cols_features, fecha_fin_train):
    # fit solo sobre entrenamiento, evita fuga de informacion hacia validacion y prueba
    df_train = df[df.index <= fecha_fin_train]
    medias = df_train[cols_features].mean()
    stds = df_train[cols_features].std().replace(0, 1)

    df_norm = df.copy()
    df_norm[cols_features] = (df[cols_features] - medias) / stds

    params = {col: {"mean": medias[col], "std": stds[col]} for col in cols_features}
    return df_norm, params


def construir_ventanas(df, cols_features, col_target, fecha_inicio, fecha_fin):
    subset = df[(df.index >= fecha_inicio) & (df.index <= fecha_fin)].copy()
    subset = subset.dropna(subset=cols_features + [col_target])

    X, y = [], []
    valores = subset[cols_features].values
    targets = subset[col_target].values

    for i in range(LOOKBACK, len(subset)):
        X.append(valores[i - LOOKBACK:i])
        y.append(targets[i])

    return np.array(X, dtype="float32"), np.array(y, dtype="float32")


def main():
    chirps = cargar_chirps()
    era5 = cargar_era5()
    power = cargar_nasapower()

    fecha_inicio = chirps.index.min().strftime("%Y-%m-%d")
    fecha_fin = chirps.index.max().strftime("%Y-%m-%d")
    oni = cargar_oni_diario(fecha_inicio, fecha_fin)

    df = pd.DataFrame({"precip": chirps})
    if not era5.empty:
        df = df.join(era5, how="left")
    if not power.empty:
        df = df.join(power, how="left")
    if not oni.empty:
        df = df.join(oni.rename("oni_anom"), how="left")

    df = agregar_variables_derivadas(df)

    cols_features = [c for c in df.columns if c != "precip"]
    df[cols_features] = df[cols_features].interpolate(method="time").ffill().bfill()

    fecha_fin_train = SPLIT_TEMPORAL["entrenamiento"][1]
    df_norm, scaler_params = normalizar(df, cols_features, fecha_fin_train)

    ruta_diario = os.path.join(PROCESSED_DIR, "dataset_diario.csv")
    df_norm.to_csv(ruta_diario)

    splits = {
        "train": SPLIT_TEMPORAL["entrenamiento"],
        "val": SPLIT_TEMPORAL["validacion"],
        "test": SPLIT_TEMPORAL["prueba"],
    }

    for nombre, (fecha_ini, fecha_fin_split) in splits.items():
        X, y = construir_ventanas(df_norm, cols_features, "precip", fecha_ini, fecha_fin_split)
        np.save(os.path.join(PROCESSED_DIR, f"X_{nombre}.npy"), X)
        np.save(os.path.join(PROCESSED_DIR, f"y_{nombre}.npy"), y)
        log.info(f"{nombre} X={X.shape} y={y.shape}")

    with open(os.path.join(PROCESSED_DIR, "scaler_params.json"), "w") as f:
        json.dump({k: {"mean": float(v["mean"]), "std": float(v["std"])} for k, v in scaler_params.items()}, f, indent=2)

    with open(os.path.join(PROCESSED_DIR, "feature_names.json"), "w") as f:
        json.dump(cols_features, f, indent=2)

    log.info(f"dataset guardado en {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
