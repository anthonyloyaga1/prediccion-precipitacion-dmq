import argparse
import gzip
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta

import numpy as np
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import BBOX, FECHA_INICIO, FECHA_FIN, DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

CHIRPS_URL_TMPL = (
    "https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_daily/tifs/p05/"
    "{year}/chirps-v2.0.{year}.{month:02d}.{day:02d}.tif.gz"
)

MAX_WORKERS = 8
TIMEOUT = 60
MAX_RETRIES = 3


def daterange(start, end):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def descargar_y_recortar_un_dia(d):
    import rasterio
    from rasterio.windows import from_bounds

    url = CHIRPS_URL_TMPL.format(year=d.year, month=d.month, day=d.day)

    for intento in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(url, timeout=TIMEOUT)
            if resp.status_code == 404:
                return d, None
            resp.raise_for_status()

            tif_bytes = gzip.decompress(resp.content)

            with rasterio.io.MemoryFile(tif_bytes) as memfile:
                with memfile.open() as src:
                    window = from_bounds(
                        BBOX["lon_min"], BBOX["lat_min"],
                        BBOX["lon_max"], BBOX["lat_max"],
                        transform=src.transform,
                    )
                    arr = src.read(1, window=window)
                    arr = arr.copy()
                    nodata = src.nodata if src.nodata is not None else -9999
                    arr = np.where(arr == nodata, np.nan, arr).astype("float32")
                    return d, arr

        except Exception as e:
            log.warning(f"{d}: intento {intento}/{MAX_RETRIES} fallo ({e})")

    return d, None


def obtener_lat_lon_desde_array(d, arr):
    # deriva la grilla del primer array real descargado, evita desfase de 1 pixel por redondeo flotante
    import rasterio
    from rasterio.windows import from_bounds

    url = CHIRPS_URL_TMPL.format(year=d.year, month=d.month, day=d.day)
    resp = requests.get(url, timeout=TIMEOUT)
    resp.raise_for_status()
    tif_bytes = gzip.decompress(resp.content)

    with rasterio.io.MemoryFile(tif_bytes) as memfile:
        with memfile.open() as src:
            window = from_bounds(
                BBOX["lon_min"], BBOX["lat_min"],
                BBOX["lon_max"], BBOX["lat_max"],
                transform=src.transform,
            )
            win_transform = src.window_transform(window)
            height, width = arr.shape
            lons = win_transform.c + win_transform.a * (np.arange(width) + 0.5)
            lats = win_transform.f + win_transform.e * (np.arange(height) + 0.5)
            return lats, lons


def main(test_mode=False):
    import xarray as xr

    inicio = date.fromisoformat(FECHA_INICIO)
    fin = date.fromisoformat(FECHA_FIN)
    fechas = list(daterange(inicio, fin))
    if test_mode:
        fechas = fechas[:5]

    salida = os.path.join(DATA_DIR, "chirps_dmq_TEST.nc" if test_mode else "chirps_dmq_2000_2025.nc")
    if os.path.exists(salida):
        log.info(f"ya existe {salida}")
        return

    resultados = {}
    n_total = len(fechas)
    log.info(f"descargando {n_total} dias de chirps {fechas[0]} a {fechas[-1]}")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futuros = {executor.submit(descargar_y_recortar_un_dia, d): d for d in fechas}
        completados = 0
        for futuro in as_completed(futuros):
            d, arr = futuro.result()
            resultados[d] = arr
            completados += 1
            if completados % 500 == 0 or completados == n_total:
                log.info(f"progreso {completados}/{n_total}")

    primer_dia_ok = next((d for d in sorted(resultados) if resultados[d] is not None), None)
    if primer_dia_ok is None:
        log.error("no se descargo ningun dia correctamente")
        return

    shape_real = resultados[primer_dia_ok].shape
    lats, lons = obtener_lat_lon_desde_array(primer_dia_ok, resultados[primer_dia_ok])

    fechas_ok = sorted(resultados.keys())
    fallidas = [d for d in fechas_ok if resultados[d] is None]
    if fallidas:
        ruta_fallidas = os.path.join(DATA_DIR, "chirps_dias_fallidos.txt")
        with open(ruta_fallidas, "w") as f:
            f.write("\n".join(str(d) for d in fallidas))
        log.warning(f"{len(fallidas)} dias fallidos, lista en {ruta_fallidas}")

    stack = np.full((len(fechas_ok), *shape_real), np.nan, dtype="float32")
    for i, d in enumerate(fechas_ok):
        if resultados[d] is not None:
            stack[i] = resultados[d]

    ds = xr.Dataset(
        {"precipitacion": (["time", "lat", "lon"], stack)},
        coords={"time": [str(d) for d in fechas_ok], "lat": lats, "lon": lons},
        attrs={
            "fuente": "CHIRPS v2.0 Funk et al 2015 data.chc.ucsb.edu",
            "unidades": "mm/dia",
            "area": "Distrito Metropolitano de Quito, buffer 0.05 grados",
        },
    )
    ds.to_netcdf(salida)
    log.info(f"guardado {salida} time={len(fechas_ok)} lat={len(lats)} lon={len(lons)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    main(test_mode=args.test)
