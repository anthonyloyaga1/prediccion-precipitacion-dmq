# prediccion-precipitacion-dmq

Prediccion cuantitativa de precipitacion diaria en el Distrito Metropolitano de Quito mediante arquitecturas de aprendizaje profundo. Trabajo Fin de Especializacion, Master en Inteligencia Artificial, UNIR.

## Estructura

```
scripts/
  config.py                          area de estudio, periodo, splits
  01_download_chirps.py              descarga CHIRPS v2.0
  02_download_era5land.py            descarga ERA5-Land via API Copernicus CDS
  03_download_nasapower.py           descarga NASA POWER
  04_download_oni.py                 descarga indice ONI NOAA CPC
  05_validacion_chirps_inamhi.py     validacion cruzada CHIRPS vs estaciones INAMHI
  06_generar_figuras_validacion.py   figuras de la validacion
  07_preprocesamiento_dataset.py     construccion del dataset final, ventanas de 21 dias
  08_eda.py                          analisis exploratorio de datos

notebooks/
  entrenamiento.ipynb        baselines, LSTM, GRU, PatchTST, busqueda Optuna
  interpretabilidad.ipynb    SHAP, attention weights, desempeno por estacion, sensibilidad
```

## Orden de ejecucion

```bash
pip install -r requirements.txt

python scripts/01_download_chirps.py
python scripts/02_download_era5land.py
python scripts/03_download_nasapower.py
python scripts/04_download_oni.py
python scripts/05_validacion_chirps_inamhi.py
python scripts/06_generar_figuras_validacion.py
python scripts/07_preprocesamiento_dataset.py
python scripts/08_eda.py
```

Los notebooks se ejecutan en Google Colab con GPU. Requieren los archivos `.npy` generados por `07_preprocesamiento_dataset.py` subidos a Google Drive.

## Datos

CHIRPS, ERA5-Land, NASA POWER y ONI son de acceso publico, las URLs de descarga estan en cada script. Los registros de las estaciones INAMHI fueron proporcionados por el Instituto Nacional de Meteorologia e Hidrologia del Ecuador y no se distribuyen en este repositorio.

ERA5-Land requiere cuenta en Copernicus Climate Data Store y token configurado en `~/.cdsapirc`.

## Area de estudio

Distrito Metropolitano de Quito, bounding box con buffer de 0.05 grados sobre el limite cantonal. Periodo 2000-2025.
