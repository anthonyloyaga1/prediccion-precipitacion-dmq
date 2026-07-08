import os

BBOX = {
    "lat_min": -0.639,
    "lat_max": 0.306,
    "lon_min": -78.998,
    "lon_max": -78.115,
}

FECHA_INICIO = "2000-01-01"
FECHA_FIN = "2025-12-31"

SPLIT_TEMPORAL = {
    "entrenamiento": ("2000-01-01", "2016-12-31"),
    "validacion": ("2017-01-01", "2019-12-31"),
    "prueba": ("2020-01-01", "2025-12-31"),
}

# M0003 Izobamba queda fuera del limite administrativo del DMQ, se conserva como referencia regional
ESTACIONES_INAMHI = {
    "M0002": {"nombre": "La Tola", "lat": -0.2316, "lon": -78.3703, "dentro_dmq": True},
    "M0003": {"nombre": "Izobamba", "lat": -0.3658, "lon": -78.5550, "dentro_dmq": False},
    "M0024": {"nombre": "Iñaquito", "lat": -0.1783, "lon": -78.4878, "dentro_dmq": True},
    "M0055": {"nombre": "Aeropuerto Parque Bicentenario", "lat": -0.1400, "lon": -78.4850, "dentro_dmq": True},
}

ANIOS_VALIDACION = [2019, 2020, 2023, 2024]

LOOKBACK = 21

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_raw")
os.makedirs(DATA_DIR, exist_ok=True)

PROCESSED_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)
