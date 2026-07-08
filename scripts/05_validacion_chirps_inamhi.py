import logging
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import pearsonr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import ESTACIONES_INAMHI, ANIOS_VALIDACION, DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

PRECIP_COL = "PRECIPITACION SUM (mm) - 1 HORAS"

ARCHIVOS_INAMHI = {
    "M0002": "datos_M0002_2014-07-21_16-00-00.csv",
    "M0003": "datos_M0003_2000-01-01_00-00-00.csv",
    "M0024": "datos_M0024_2015-03-18_11-00-00.csv",
    "M0055": "datos_M0055_2016-11-12_14-00-00.csv",
}


def agregar_diario(ruta_csv):
    # conserva solo dias con al menos 22 de 24 horas validas
    df = pd.read_csv(ruta_csv, parse_dates=["FECHA"])
    df["fecha_dia"] = df["FECHA"].dt.date

    conteo_validas = df.groupby("fecha_dia")[PRECIP_COL].apply(lambda s: s.notna().sum())
    dias_confiables = conteo_validas[conteo_validas >= 22].index

    suma_diaria = df.groupby("fecha_dia")[PRECIP_COL].sum(min_count=1)
    suma_diaria = suma_diaria[suma_diaria.index.isin(dias_confiables)]
    suma_diaria.index = pd.to_datetime(suma_diaria.index)
    return suma_diaria


def calcular_metricas(obs, sim):
    rmse = np.sqrt(np.mean((sim - obs) ** 2))
    mae = np.mean(np.abs(sim - obs))
    bias = np.mean(sim - obs)
    nse = 1 - (np.sum((obs - sim) ** 2) / np.sum((obs - np.mean(obs)) ** 2))
    r, _ = pearsonr(obs, sim) if np.std(obs) > 0 and np.std(sim) > 0 else (np.nan, None)
    return {"RMSE": rmse, "MAE": mae, "BIAS": bias, "NSE": nse, "Pearson_r": r}


def main():
    ruta_chirps = os.path.join(DATA_DIR, "chirps_dmq_2000_2025.nc")
    ds = xr.open_dataset(ruta_chirps)
    inamhi_dir = os.path.join(DATA_DIR, "inamhi")

    resultados = []

    for codigo, info in ESTACIONES_INAMHI.items():
        ruta_csv = os.path.join(inamhi_dir, ARCHIVOS_INAMHI[codigo])
        if not os.path.exists(ruta_csv):
            log.warning(f"no encontrado {ruta_csv}")
            continue

        obs_diaria = agregar_diario(ruta_csv)

        celda = ds["precipitacion"].sel(lat=info["lat"], lon=info["lon"], method="nearest")
        sim_diaria = celda.to_series()
        sim_diaria.index = pd.to_datetime(sim_diaria.index)

        for anio in ANIOS_VALIDACION:
            obs_anio = obs_diaria[obs_diaria.index.year == anio]
            sim_anio = sim_diaria[sim_diaria.index.year == anio]

            comun = obs_anio.index.intersection(sim_anio.index)
            if len(comun) < 30:
                continue

            metricas = calcular_metricas(obs_anio.loc[comun].values, sim_anio.loc[comun].values)
            metricas.update({
                "estacion": codigo,
                "nombre": info["nombre"],
                "dentro_dmq": info["dentro_dmq"],
                "anio": anio,
                "n_dias": len(comun),
            })
            resultados.append(metricas)

    df_resultados = pd.DataFrame(resultados)
    columnas = ["estacion", "nombre", "dentro_dmq", "anio", "n_dias", "RMSE", "MAE", "BIAS", "NSE", "Pearson_r"]
    df_resultados = df_resultados[columnas]

    salida = os.path.join(DATA_DIR, "validacion_chirps_inamhi.csv")
    df_resultados.to_csv(salida, index=False)
    log.info(f"guardado {salida}")


if __name__ == "__main__":
    main()
