# Horus: clasificación de mensajes con ciberacoso

Proyecto de tesis de Ingeniería en Informática. Horus clasifica mensajes breves
en dos clases, con ciberacoso o sin ciberacoso. Entrena siete clasificadores
sobre representaciones TF-IDF, combina sus votos con una regla de consenso
ponderada por el F1 de validación cruzada y muestra el veredicto en una
aplicación web. Los mensajes en español se traducen al inglés antes de
clasificarse, porque el corpus de entrenamiento está en inglés.

La versión del código que describe la tesis tiene la etiqueta
[`tesis-v1.0`](https://github.com/juampi20/horus-cyberbullying-detection/tree/tesis-v1.0).

La investigación tiene dos partes. Los notebooks de [`notebooks/`](notebooks/)
contienen la exploración original. Los scripts de [`scripts/`](scripts/)
reproducen los resultados de la tesis y entrenan los modelos que usa la
aplicación.

## Estructura

```plaintext
.
├── backend/          API de clasificación (FastAPI)
├── frontend/         Aplicación web (Streamlit)
├── notebooks/        Exploración original de la investigación
├── scripts/          Pipeline reproducible: depuración, partición, entrenamiento y auditorías
├── reports/          Resultados versionados: JSON, CSV, informes y figuras
├── data/             Datos del pipeline (data/raw no se versiona)
├── .code_quality/    Configuración de ruff y mypy
├── Makefile          Calidad de código, pruebas, reproducción y despliegue
└── docker-compose.yml
```

### backend

- `app/main.py`: arranque de la aplicación.
- `app/core/`: configuración por variables de entorno, constantes y logging.
- `app/api/`: endpoints, esquemas y modelos serializados (`*.pkl`, Git LFS).
- `app/services/`: métricas, regla de consenso, normalización y traducción
  del texto.

### frontend

- `streamlit_app.py`: aplicación principal.
- `api.py`: cliente HTTP hacia la API.
- `presentation.py`: funciones de presentación, como las etiquetas y los
  colores del veredicto.
- `constants.py`: constantes de la interfaz.

## Investigación

Los notebooks corren en orden y cada uno consume lo que produce el anterior:

- `00_normalize`: carga el dataset crudo, normaliza el texto (minúsculas,
  limpieza de ruido, lematización con spaCy) y exporta el dataset preprocesado
  a `data/processed/`.
- `01_explore`: análisis exploratorio. Distribución de clases, frecuencia de
  términos y estadísticas descriptivas.
- `02_features`: vectorización TF-IDF y features de referencia. La
  vectorización que usan los modelos ocurre dentro del pipeline de cada uno.
- `03_train`: entrenamiento original de los siete clasificadores (pipeline
  `TfidfVectorizer` + clasificador, CV=5, F1, umbral de 0,5). Queda como
  referencia. Los modelos que usa la aplicación los entrena
  `scripts/train_models.py` sobre el corpus deduplicado.

La configuración de cada modelo, las semillas y el entorno están en
[`reports/experiment_setup.md`](reports/experiment_setup.md).

### Scripts

Cada script escribe su resultado en [`reports/`](reports/):

| Script | Qué hace | Resultado |
| ------ | -------- | --------- |
| `audit_provenance.py` | Huella del archivo crudo, filas descartadas al normalizar y deduplicación | `audit_provenance.json` |
| `audit_source_match.py` | Atribuye cada fila del CSV crudo a los conjuntos de Kaggle que contienen su texto | salida por consola |
| `audit_orphan_match.py` | Compara el CSV crudo con otros conjuntos candidatos de Kaggle | salida por consola |
| `audit_label_consistency.py` | Compara la etiqueta binaria con la etiqueta original de cada fuente | `audit_label_consistency.json` |
| `train_models.py` | Deduplica, parte 80/20 sin textos compartidos, valida con 5 pliegues y reentrena los siete modelos del backend | `train_models.json`, predicciones `oof_predictions.csv` y `test_predictions.csv` |
| `evaluate_consensus.py` | Pesos del consenso con el F1 fuera de pliegue y su evaluación en prueba | `evaluate_consensus.json`, `test_sample_ids.csv` |
| `eda_ablation.py` | Relectura del análisis exploratorio y ablación de longitud y negación | `eda_ablation.json` |
| `check_eda_ablation.py` | Comprueba `eda_ablation.py` con un corpus mínimo calculado a mano | salida por consola |
| `measure_latency.py` | Latencia p50 y p95 por endpoint del backend | `measure_latency.json` |
| `generate_figures.py` | Figuras de la tesis: proceso de investigación, longitud por clase, nubes de palabras, métricas de los siete modelos, componentes y secuencia de una clasificación | `figures/*.png` |

`common.py` reúne las rutas, la semilla, la deduplicación y la definición de
los modelos que comparten los scripts.

## Dataset

El conjunto de datos fue construido a partir de diferentes fuentes públicas de
Kaggle, unificadas con una etiqueta binaria 0/1:

- [andrewmvd/cyberbullying-classification](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification)
  (CC BY 4.0), derivado del corpus de SOSNet (Wang et al., IEEE BigData 2020).
- [syedabbasraza/suspicious-communication-on-social-platforms](https://www.kaggle.com/datasets/syedabbasraza/suspicious-communication-on-social-platforms),
  que incluye textos de Formspring.
- [soorajtomar/cyberbullying-tweets](https://www.kaggle.com/datasets/soorajtomar/cyberbullying-tweets).
- [gbiamgaurav/cyberbullying-detection](https://www.kaggle.com/datasets/gbiamgaurav/cyberbullying-detection),
  con tweets de Waseem y Hovy (2016).

La procedencia de cada fuente y sus criterios de etiquetado están en
[`reports/corpus_provenance.md`](reports/corpus_provenance.md).

Los datos crudos (`data/raw/`) no se versionan, porque contienen tweets reales
con nombres de usuario de terceros. El pipeline espera el archivo en
`data/raw/cyberbullying.csv`.

## Ejecución con Docker Compose

Requisitos: Docker con el plugin Compose y [Git LFS](https://git-lfs.com).
Los modelos entrenados se versionan con LFS, y sin él el clon descarga
punteros en lugar de los archivos reales.

```sh
make up
```

- Frontend (Streamlit): `http://localhost:8501`
- Backend (FastAPI): `http://localhost:8000`. La raíz redirige a la
  documentación interactiva de la API (Swagger UI).

`make down` detiene los servicios, `make logs` muestra los logs en vivo y
`make ps` informa su estado.

## Uso de la aplicación

1. Abrir `http://localhost:8501`.
2. Escribir o pegar un mensaje de hasta 500 caracteres.
3. Clasificarlo. La aplicación muestra el veredicto del consenso, el acuerdo
   entre modelos y la predicción de cada uno de los siete clasificadores.

El veredicto puede ser «Acoso», «No acoso» o «Incierto». Lo decide la
proporción ponderada de votos a favor de la clase de ciberacoso. Por debajo
del 45 % el veredicto es «No acoso», por encima del 55 % es «Acoso» y entre
ambos valores es «Incierto». La herramienta es un prototipo de apoyo y su
veredicto no debe usarse para sancionar a nadie.

### API

Los endpoints de clasificación están bajo `/api/v1/classification`. La API
devuelve las categorías con identificadores en inglés (`Bullying`,
`Not Bullying` y `Uncertain`), y la interfaz las muestra en español.

| Método y ruta | Qué hace |
| ------------- | -------- |
| `GET /info` | Métricas de cada modelo en prueba y su F1 de validación cruzada |
| `POST /predict` | Clasifica un texto con un modelo |
| `POST /compare` | Clasifica un texto con los siete modelos y devuelve el veredicto del consenso |
| `GET /healthcheck` | Estado del servicio y de los modelos cargados |

## Desarrollo local

```sh
make lint
make types
make test
make test-ui
```

`make test` corre las pruebas del backend y `make test-ui` las del frontend.
La integración continua de GitHub Actions corre las dos suites en cada pull
request hacia `main`.

Las dependencias se instalan desde los archivos `requirements.lock`, que
también fijan las dependencias transitivas. Después de editar un
`requirements.txt`, `make lock` los regenera.

## Reproducción de las tablas de la tesis

```sh
make init_env
make thesis-tables-processed
```

`make thesis-tables-processed` reentrena los siete modelos desde
`data/processed/cyberbullying_preprocessed.csv`, que está versionado, y
escribe los resultados en `reports/`. Es el comando para un clon limpio. En
la máquina descrita en
[`reports/experiment_setup.md`](reports/experiment_setup.md), el
entrenamiento de los siete modelos tardó unos 70 minutos.

`make thesis-tables` además normaliza `data/raw/cyberbullying.csv` y audita
su procedencia, así que necesita el archivo crudo, que no se redistribuye (ver
[Dataset](#dataset)). Todos los pasos usan la semilla 42.

## Alcance y limitaciones

El proyecto es un prototipo académico desarrollado en unos tres meses y sin
GPU. Por eso usa clasificadores clásicos de aprendizaje automático sobre
representaciones TF-IDF. Su objetivo es un pipeline completo y evaluable, no
el mejor modelo posible.

- El corpus está en inglés. Los mensajes en español se traducen antes de
  clasificarse, y esa traducción no se evaluó.
- TF-IDF ignora el orden de las palabras y el contexto, por lo que los
  clasificadores aprenden correlaciones (menciones de identidad, longitud del
  mensaje) y no la intención de quien escribe.
- Un modelo léxico no reconoce acoso expresado con palabras que no aparecieron
  en el entrenamiento.
- El trabajo futuro prioriza modelos contextuales, la mitigación del sesgo
  asociado a términos de identidad y una evaluación en español.

## Configuración

El backend y el frontend se configuran por variables de entorno. Todas tienen
valores por defecto, así que el proyecto corre sin configuración adicional.

| Variable | Valor por defecto | Descripción |
| -------- | ----------------- | ----------- |
| `API_URL` | `http://localhost:8000/` | URL del backend que usa el frontend (la define docker-compose) |
| `MODELS_DIR` | `backend/app/api/models` | Carpeta de los modelos serializados |
| `METRICS_PATH` | `backend/app/api/models/models_results.csv` | Archivo de métricas |
| `CORS_ORIGINS` | `["*"]` | Orígenes permitidos en el backend |
| `LOG_LEVEL` | `INFO` | Nivel de logging |
| `MODEL_TIMEOUT_SECONDS` | `5.0` | Tiempo máximo por predicción, en segundos |
| `DEEPL_API_KEY` | vacío | Clave de DeepL. Si está vacía, la traducción usa Google y MyMemory |

## Documentación

- [`reports/corpus_provenance.md`](reports/corpus_provenance.md): procedencia del corpus y criterios de etiquetado de cada fuente.
- [`reports/experiment_setup.md`](reports/experiment_setup.md): configuración de los modelos, reproducibilidad y verificación.
- `docs/` es local y no se versiona. Guarda los documentos de la tesis y las herramientas para editarlos.

## Licencia

MIT. Ver [`LICENSE`](LICENSE).
