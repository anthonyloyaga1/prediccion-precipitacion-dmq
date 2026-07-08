import logging
import os
import sys
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import BBOX, FECHA_INICIO, FECHA_FIN, DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

BASE_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

# API regional exige minimo 2 grados de rango, DMQ es mas pequeno, se usa endpoint de punto sobre el centroide
CENTROIDE_DMQ = {
    "lat": (BBOX["lat_min"] + BBOX["lat_max"]) / 2,
    "lon": (BBOX["lon_min"] + BBOX["lon_max"]) / 2,
}

PARAMETROS = ["T2M", "T2M_MAX", "T2M_MIN", "RH2M", "WS2M", "ALLSKY_SFC_SW_DWN", "PRECTOTCORR"]

MAX_RETRIES = 3
TIMEOUT = 60


def descargar_un_anio(anio, salida):
    if os.path.exists(salida):
        return True

    params = {
        "parameters": ",".join(PARAMETROS),
        "community": "RE",
        "latitude": CENTROIDE_DMQ["lat"],
        "longitude": CENTROIDE_DMQ["lon"],
        "start": f"{anio}0101",
        "end": f"{anio}1231",
        "format": "NETCDF",
    }

    for intento in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(BASE_URL, params=params, timeout=TIMEOUT)
            resp.raise_for_status()
            with open(salida, "wb") as f:
                f.write(resp.content)
            return True
        except Exception as e:
            log.warning(f"intento {intento}/{MAX_RETRIES} fallo: {e}")
            time.sleep(5)

    log.error(f"fallo la descarga del anio {anio}")
    return False


def main():
    power_dir = os.path.join(DATA_DIR, "nasapower_tmp")
    os.makedirs(power_dir, exist_ok=True)

    anio_inicio = int(FECHA_INICIO[:4])
    anio_fin = int(FECHA_FIN[:4])

    for anio in range(anio_inicio, anio_fin + 1):
        salida = os.path.join(power_dir, f"nasapower_dmq_{anio}.nc")
        descargar_un_anio(anio, salida)


if __name__ == "__main__":
    main()
