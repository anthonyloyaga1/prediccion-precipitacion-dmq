import logging
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DATA_DIR, PROCESSED_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

FIG_DIR = os.path.join(PROCESSED_DIR, "figuras_eda")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "Arial", "font.size": 10, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5, "figure.dpi": 300,
})

MESES_ES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]

ENSO_EVENTOS = [
    {"inicio": "2002-05", "fin": "2003-03", "tipo": "El Niño", "color": "#f97316"},
    {"inicio": "2007-07", "fin": "2008-06", "tipo": "La Niña", "color": "#3b82f6"},
    {"inicio": "2009-07", "fin": "2010-04", "tipo": "El Niño", "color": "#f97316"},
    {"inicio": "2010-06", "fin": "2011-05", "tipo": "La Niña", "color": "#3b82f6"},
    {"inicio": "2011-08", "fin": "2012-03", "tipo": "La Niña", "color": "#3b82f6"},
    {"inicio": "2015-03", "fin": "2016-05", "tipo": "El Niño", "color": "#f97316"},
    {"inicio": "2017-10", "fin": "2018-04", "tipo": "La Niña", "color": "#3b82f6"},
    {"inicio": "2018-09", "fin": "2019-06", "tipo": "El Niño", "color": "#f97316"},
    {"inicio": "2020-08", "fin": "2021-05", "tipo": "La Niña", "color": "#3b82f6"},
    {"inicio": "2021-09", "fin": "2023-03", "tipo": "La Niña", "color": "#3b82f6"},
    {"inicio": "2023-06", "fin": "2024-04", "tipo": "El Niño", "color": "#f97316"},
]


def cargar_dataset():
    ruta = os.path.join(PROCESSED_DIR, "dataset_diario.csv")
    return pd.read_csv(ruta, index_col=0, parse_dates=True)


def imprimir_estadisticos(df):
    precip = df["precip"].dropna()

    log.info(f"total dias {len(precip)}")
    log.info(f"dias con precip 0mm {(precip == 0).sum()}")
    log.info(f"media diaria {precip.mean():.3f} mm/dia")
    log.info(f"mediana {precip.median():.3f} mm/dia")
    log.info(f"skewness {precip.skew():.3f}")
    for umbral in [10, 20, 30]:
        n = (precip >= umbral).sum()
        log.info(f"dias >= {umbral}mm: {n} ({100*n/len(precip):.2f}%)")


def fig_eda1_distribucion(df):
    precip = df["precip"].dropna()
    precip_lluvia = precip[precip > 0]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].hist(precip, bins=60, color="#2a78d6", alpha=0.8, edgecolor="white", linewidth=0.3)
    axes[0].axvline(precip.mean(), color="#dc2626", linestyle="--", linewidth=1.5, label=f"media {precip.mean():.2f} mm")
    axes[0].axvline(precip.median(), color="#16a34a", linestyle=":", linewidth=1.5, label=f"mediana {precip.median():.2f} mm")
    axes[0].set_xlabel("Precipitacion diaria (mm/dia)", fontsize=10)
    axes[0].set_ylabel("Frecuencia (dias)", fontsize=10)
    axes[0].legend(fontsize=9)

    axes[1].hist(precip_lluvia, bins=50, color="#1baf7a", alpha=0.8, edgecolor="white", linewidth=0.3)
    axes[1].set_yscale("log")
    for umbral, color in [(10, "#eda100"), (20, "#dc2626"), (30, "#7c3aed")]:
        axes[1].axvline(umbral, color=color, linestyle="--", linewidth=1.2, label=f"{umbral} mm")
    axes[1].set_xlabel("Precipitacion diaria (mm/dia)", fontsize=10)
    axes[1].set_ylabel("Frecuencia (escala log)", fontsize=10)
    axes[1].legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_eda1_distribucion_precipitacion.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig_eda2_boxplot_mensual(df):
    df_plot = df[["precip"]].copy()
    df_plot["mes"] = df_plot.index.month

    fig, ax = plt.subplots(figsize=(11, 4.5))
    data_por_mes = [df_plot[df_plot["mes"] == m]["precip"].dropna().values for m in range(1, 13)]

    bp = ax.boxplot(data_por_mes, patch_artist=True, notch=False,
                    medianprops=dict(color="#dc2626", linewidth=2),
                    flierprops=dict(marker=".", markersize=3, alpha=0.4))

    colores = ["#3b82f6" if m in [2, 3, 4, 10, 11] else "#93c5fd" for m in range(1, 13)]
    for patch, color in zip(bp["boxes"], colores):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.set_xticklabels(MESES_ES)
    ax.set_xlabel("Mes", fontsize=10)
    ax.set_ylabel("Precipitacion diaria (mm/dia)", fontsize=10)

    medias = [np.mean(d) for d in data_por_mes]
    ax.plot(range(1, 13), medias, "D--", color="#1baf7a", markersize=5, linewidth=1.2, label="Media mensual")
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_eda2_boxplot_mensual.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig_eda3_serie_enso(df):
    precip_suave = df["precip"].rolling(window=90, center=True, min_periods=30).mean()
    oni = df["oni_anom"] if "oni_anom" in df.columns else None

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})

    axes[0].fill_between(df.index, df["precip"], alpha=0.25, color="#93c5fd")
    axes[0].plot(precip_suave.index, precip_suave.values, color="#1e40af", linewidth=1.5)

    for evento in ENSO_EVENTOS:
        axes[0].axvspan(pd.Timestamp(evento["inicio"]), pd.Timestamp(evento["fin"]), alpha=0.15, color=evento["color"])

    patch_nino = mpatches.Patch(color="#f97316", alpha=0.35, label="El Niño")
    patch_nina = mpatches.Patch(color="#3b82f6", alpha=0.35, label="La Niña")
    line_precip = plt.Line2D([0], [0], color="#1e40af", linewidth=1.5, label="precip mov 90d")
    axes[0].legend(handles=[line_precip, patch_nino, patch_nina], fontsize=9, loc="upper right")
    axes[0].set_ylabel("Precipitacion (mm/dia)", fontsize=10)

    if oni is not None:
        axes[1].plot(oni.index, oni.values, color="#64748b", linewidth=1, label="ONI")
        axes[1].axhline(0.5, color="#f97316", linestyle="--", linewidth=0.8, alpha=0.7)
        axes[1].axhline(-0.5, color="#3b82f6", linestyle="--", linewidth=0.8, alpha=0.7)
        axes[1].fill_between(oni.index, oni.values, 0, where=oni.values > 0.5, color="#f97316", alpha=0.3)
        axes[1].fill_between(oni.index, oni.values, 0, where=oni.values < -0.5, color="#3b82f6", alpha=0.3)
        axes[1].set_ylabel("ONI (°C)", fontsize=10)
        axes[1].set_ylim(-2.5, 2.5)

    axes[1].set_xlabel("Año", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_eda3_serie_temporal_enso.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig_eda4_estacionalidad(df):
    media_m = df.groupby(df.index.month)["precip"].mean()
    std_m = df.groupby(df.index.month)["precip"].std()
    pct90_m = df.groupby(df.index.month)["precip"].quantile(0.90)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = range(1, 13)

    ax.bar(x, media_m.values, color="#2a78d6", alpha=0.75, label="Media mensual")
    ax.errorbar(x, media_m.values, yerr=std_m.values, fmt="none", color="#1e3a5f", capsize=4, linewidth=1.2)
    ax.plot(x, pct90_m.values, "D--", color="#dc2626", markersize=6, linewidth=1.2, label="Percentil 90")

    ax.set_xticks(list(x))
    ax.set_xticklabels(MESES_ES)
    ax.set_xlabel("Mes", fontsize=10)
    ax.set_ylabel("Precipitacion media diaria (mm/dia)", fontsize=10)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_eda4_estacionalidad_mensual.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig_eda5_extremos(df):
    precip = df["precip"].dropna()
    umbrales = [5, 10, 15, 20, 25, 30, 40, 50]
    n_dias = [int((precip >= u).sum()) for u in umbrales]
    pct_dias = [100 * (precip >= u).mean() for u in umbrales]

    anual = df.groupby(df.index.year)["precip"].apply(lambda s: (s >= 20).sum())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    bars = axes[0].bar([str(u) for u in umbrales], n_dias, color="#2a78d6", alpha=0.8, edgecolor="white")
    axes[0].axvline(x=3.5, color="#dc2626", linestyle="--", linewidth=1.5, label="umbral 20mm")
    for bar, n, pct in zip(bars, n_dias, pct_dias):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5, f"{n}\n({pct:.1f}%)",
                    ha="center", va="bottom", fontsize=8)
    axes[0].set_xlabel("Umbral de precipitacion (mm/dia)", fontsize=10)
    axes[0].set_ylabel("Numero de dias", fontsize=10)
    axes[0].legend(fontsize=9)

    axes[1].bar(anual.index, anual.values, color="#4a3aa7", alpha=0.8, edgecolor="white")
    axes[1].axhline(anual.mean(), color="#dc2626", linestyle="--", linewidth=1.5, label=f"media {anual.mean():.1f} dias")
    for anio_nino in [2002, 2009, 2015, 2018, 2023]:
        if anio_nino in anual.index:
            axes[1].bar(anio_nino, anual[anio_nino], color="#f97316", alpha=0.9)
    axes[1].set_xlabel("Año", fontsize=10)
    axes[1].set_ylabel("Dias con precipitacion >= 20 mm", fontsize=10)
    axes[1].legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_eda5_extremos_umbral.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig_eda6_correlaciones(df):
    cols = [c for c in df.columns if c not in ["precip_acc3", "precip_acc7"]]
    cols_plot = [c for c in cols if df[c].notna().sum() > 1000]

    corr = df[cols_plot].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, ax=ax, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, mask=mask,
                linewidths=0.4, linecolor="#e5e7eb", annot_kws={"fontsize": 8},
                cbar_kws={"label": "Correlacion de Pearson", "shrink": 0.8})
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_eda6_correlaciones.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig_eda7_dispersion(df):
    target = "precip"
    excluir = {"precip", "precip_acc3", "precip_acc7", "mes_sin", "mes_cos"}
    corr_con_precip = df.drop(columns=list(excluir & set(df.columns))).corrwith(df[target]).abs()
    top4 = corr_con_precip.nlargest(4).index.tolist()

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    colores_mes = plt.cm.tab20(np.linspace(0, 1, 12))

    for ax, var in zip(axes, top4):
        sub = df[[target, var]].dropna().sample(min(3000, len(df)), random_state=42)
        meses = sub.index.month - 1
        scatter_colors = [colores_mes[m] for m in meses]
        ax.scatter(sub[var], sub[target], c=scatter_colors, s=6, alpha=0.5)
        r, p = stats.pearsonr(sub[var], sub[target])
        ax.set_xlabel(var, fontsize=9)
        ax.set_title(f"r = {r:.3f}", fontsize=9, fontweight="bold")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_eda7_dispersion_variables.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def main():
    df = cargar_dataset()
    imprimir_estadisticos(df)
    fig_eda1_distribucion(df)
    fig_eda2_boxplot_mensual(df)
    fig_eda3_serie_enso(df)
    fig_eda4_estacionalidad(df)
    fig_eda5_extremos(df)
    fig_eda6_correlaciones(df)
    fig_eda7_dispersion(df)
    log.info(f"figuras en {FIG_DIR}")


if __name__ == "__main__":
    main()
