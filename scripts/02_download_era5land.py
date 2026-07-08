import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import BBOX, FECHA_INICIO, FECHA_FIN, DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

TODAS_LAS_VARIABLES = [
    "2m_temperature",
    "2m_dewpoint_temperature",
    "surface_pressure",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
]

AREA_CDS = [BBOX["lat_max"], BBOX["lon_min"], BBOX["lat_min"], BBOX["lon_max"]]


def descargar_un_anio(client, anio, variable, salida):
    if os.path.exists(salida):
        return

    request = {
        "variable": [variable],
        "year": str(anio),
        "month": [f"{m:02d}" for m in range(1, 13)],
        "day": [f"{d:02d}" for d in range(1, 32)],
        "daily_statistic": "daily_mean",
        "time_zone": "utc-05:00",
        "frequency": "1_hourly",
        "area": AREA_CDS,
    }
    client.retrieve("derived-era5-land-daily-statistics", request).download(salida)


def main(variables):
    import cdsapi

    client = cdsapi.Client()
    era5_dir = os.path.join(DATA_DIR, "era5land_tmp")
    os.makedirs(era5_dir, exist_ok=True)

    anio_inicio = int(FECHA_INICIO[:4])
    anio_fin = int(FECHA_FIN[:4])

    for variable in variables:
        log.info(f"variable {variable}")
        for anio in range(anio_inicio, anio_fin + 1):
            salida = os.path.join(era5_dir, f"era5land_{variable}_{anio}.nc")
            try:
                descargar_un_anio(client, anio, variable, salida)
            except Exception as e:
                log.error(f"fallo {variable}/{anio}: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variables", type=str, default=None)
    args = parser.parse_args()

    if args.variables:
        variables = [v.strip() for v in args.variables.split(",")]
    else:
        variables = TODAS_LAS_VARIABLES

    main(variables)
