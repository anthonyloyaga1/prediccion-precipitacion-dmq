import logging
import os
import sys

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DATA_DIR, FECHA_INICIO, FECHA_FIN

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"


def main():
    resp = requests.get(ONI_URL, timeout=60)
    resp.raise_for_status()

    salida_raw = os.path.join(DATA_DIR, "oni_raw.txt")
    with open(salida_raw, "w") as f:
        f.write(resp.text)

    df = pd.read_csv(salida_raw, sep=r"\s+")
    df.columns = [c.strip().upper() for c in df.columns]

    anio_inicio = int(FECHA_INICIO[:4])
    anio_fin = int(FECHA_FIN[:4])
    df_periodo = df[(df["YR"] >= anio_inicio - 1) & (df["YR"] <= anio_fin + 1)].copy()

    salida = os.path.join(DATA_DIR, "oni_2000_2025.csv")
    df_periodo.to_csv(salida, index=False)
    log.info(f"guardado {salida} con {len(df_periodo)} registros")


if __name__ == "__main__":
    main()
