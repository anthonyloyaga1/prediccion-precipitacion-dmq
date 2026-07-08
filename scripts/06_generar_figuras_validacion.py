import logging
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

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

COLORES_ANIO = {2019: "#2a78d6", 2020: "#1baf7a", 2023: "#eda100", 2024: "#4a3aa7"}

plt.rcParams.update({
    "font.family": "Arial", "font.size": 10, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.35, "grid.linewidth": 0.5, "figure.dpi": 300,
})


def agregar_diario(ruta_csv):
    df = pd.read_csv(ruta_csv, parse_dates=["FECHA"])
    df["fecha_dia"] = df["FECHA"].dt.date
    conteo = df.groupby("fecha_dia")[PRECIP_COL].apply(lambda s: s.notna().sum())
    dias_ok = conteo[conteo >= 22].index
    suma = df.groupby("fecha_dia")[PRECIP_COL].sum(min_count=1)
    suma = suma[suma.index.isin(dias_ok)]
    suma.index = pd.to_datetime(suma.index)
    return suma


def cargar_chirps_punto(info):
    import xarray as xr
    ruta = os.path.join(DATA_DIR, "chirps_dmq_2000_2025.nc")
    ds = xr.open_dataset(ruta)
    celda = ds["precipitacion"].sel(lat=info["lat"], lon=info["lon"], method="nearest")
    serie = celda.to_series()
    serie.index = pd.to_datetime(serie.index)
    ds.close()
    return serie


def pares_emparejados(info, ruta_csv, anio):
    obs = agregar_diario(ruta_csv)
    sim = cargar_chirps_punto(info)
    obs_a = obs[obs.index.year == anio]
    sim_a = sim[sim.index.year == anio]
    comun = obs_a.index.intersection(sim_a.index)
    return obs_a.loc[comun].values, sim_a.loc[comun].values


def fig1_dispersion(output_dir):
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    axes = axes.flatten()
    inamhi_dir = os.path.join(DATA_DIR, "inamhi")

    for ax, codigo in zip(axes, ESTACIONES_INAMHI.keys()):
        info = ESTACIONES_INAMHI[codigo]
        ruta_csv = os.path.join(inamhi_dir, ARCHIVOS_INAMHI[codigo])
        if not os.path.exists(ruta_csv):
            continue

        all_obs, all_sim = [], []
        for anio in ANIOS_VALIDACION:
            obs, sim = pares_emparejados(info, ruta_csv, anio)
            mask = ~np.isnan(obs) & ~np.isnan(sim)
            obs, sim = obs[mask], sim[mask]
            ax.scatter(obs, sim, s=12, alpha=0.55, color=COLORES_ANIO.get(anio, "#888"),
                       label=str(anio), linewidths=0)
            all_obs.extend(obs)
            all_sim.extend(sim)

        if all_obs:
            lim = max(max(all_obs), max(all_sim)) * 1.05
            ax.plot([0, lim], [0, lim], "--", color="#888780", linewidth=1, label="1:1")
            ax.set_xlim(-0.5, lim)
            ax.set_ylim(-0.5, lim)

        dentro = "dentro del DMQ" if info["dentro_dmq"] else "fuera del DMQ"
        ax.set_title(f"{codigo}, {info['nombre']}, {dentro}", fontsize=10, fontweight="bold", pad=6)
        ax.set_xlabel("INAMHI observado (mm/dia)", fontsize=9)
        ax.set_ylabel("CHIRPS estimado (mm/dia)", fontsize=9)
        ax.legend(fontsize=8, markerscale=1.5, framealpha=0.5, handlelength=1.2, loc="upper left")

    fig.tight_layout()
    salida = os.path.join(output_dir, "fig_dispersion_por_estacion.png")
    fig.savefig(salida, bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig2_metricas_anio(output_dir, ruta_csv_metricas):
    df = pd.read_csv(ruta_csv_metricas)
    resumen = df.groupby("anio")[["RMSE", "MAE", "Pearson_r"]].mean().reset_index()

    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax2 = ax1.twinx()
    x = resumen["anio"].astype(str)
    xpos = range(len(x))

    ax1.plot(xpos, resumen["RMSE"], "o-", color="#2a78d6", linewidth=2, markersize=7, label="RMSE")
    ax1.plot(xpos, resumen["MAE"], "s--", color="#eda100", linewidth=2, markersize=7, label="MAE")
    ax2.plot(xpos, resumen["Pearson_r"], "^:", color="#1baf7a", linewidth=2, markersize=7, label="Pearson r")

    ax1.set_xlabel("Año", fontsize=10)
    ax1.set_ylabel("RMSE / MAE (mm/dia)", fontsize=10)
    ax2.set_ylabel("Correlacion de Pearson", fontsize=10, color="#1baf7a")
    ax2.tick_params(axis="y", colors="#1baf7a")
    ax1.set_xticks(xpos)
    ax1.set_xticklabels(x)
    ax1.set_ylim(0, max(resumen["RMSE"].max(), resumen["MAE"].max()) * 1.25)
    ax2.set_ylim(0, 1)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc="upper left", framealpha=0.6)

    fig.tight_layout()
    salida = os.path.join(output_dir, "fig_metricas_por_anio.png")
    fig.savefig(salida, bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig3_bias_heatmap(output_dir, ruta_csv_metricas):
    df = pd.read_csv(ruta_csv_metricas)
    pivot = df.pivot(index="nombre", columns="anio", values="BIAS")
    pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.heatmap(pivot, ax=ax, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                linewidths=0.5, linecolor="#e0e0e0",
                cbar_kws={"label": "BIAS (mm/dia)", "shrink": 0.8}, annot_kws={"fontsize": 10})
    ax.set_xlabel("Año", fontsize=10)
    ax.set_ylabel("")
    plt.yticks(rotation=0, fontsize=9)
    fig.tight_layout()
    salida = os.path.join(output_dir, "fig_bias_heatmap.png")
    fig.savefig(salida, bbox_inches="tight", dpi=300)
    plt.close(fig)


def main():
    output_dir = os.path.join(DATA_DIR, "figuras_validacion")
    os.makedirs(output_dir, exist_ok=True)

    ruta_metricas = os.path.join(DATA_DIR, "validacion_chirps_inamhi.csv")

    fig1_dispersion(output_dir)
    fig2_metricas_anio(output_dir, ruta_metricas)
    fig3_bias_heatmap(output_dir, ruta_metricas)

    log.info(f"figuras guardadas en {output_dir}")


if __name__ == "__main__":
    main()
