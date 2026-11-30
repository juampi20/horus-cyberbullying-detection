# Horus — Detección de Cyberbullying con ML

Proyecto de tesis de ingeniería informática. Clasifica texto como bullying o no
bullying con machine learning, entrena 7 modelos, combina sus predicciones en un
consenso ponderado por el F1 de validación cruzada y muestra el resultado en
una aplicación web.

La investigación tiene dos partes. Los notebooks de [`notebooks/`](notebooks/)
contienen la exploración original, y los scripts de [`scripts/`](scripts/)
reproducen los resultados de la tesis y entrenan los modelos que usa la
aplicación. El deploy es solo la cara visible de ese pipeline.

## Estructura

```plaintext
.
├── backend/          API de predicción (FastAPI)
├── frontend/         Aplicación web (Streamlit)
├── notebooks/        Exploración original de la investigación
├── scripts/          Pipeline reproducible: depuración, partición, entrenamiento y auditorías
├── reports/          Resultados versionados: JSON, CSV, informes y figuras
├── data/             Datos del pipeline
├── docs/             Documentos de la tesis y herramientas de edición (local, ignorado por git)
├── .code_quality/    Configuración de ruff y mypy
├── Makefile          Calidad de código, pruebas y deploy
└── docker-compose.yml
```

### backend

- `app/main.py`: bootstrap de la aplicación.
- `app/core/`: configuración por variables de entorno, constantes y logging.
- `app/api/`: endpoints, schemas y modelos serializados (`*.pkl`, Git LFS).
- `app/services/`: métricas y consenso entre modelos, normalización y
  traducción del texto.

### frontend

- `streamlit_app.py`: aplicación principal.
- `api.py`: cliente HTTP hacia la API.
- `presentation.py`: componentes de presentación.
- `constants.py`: constantes de la UI.

## Investigación

Los notebooks corren en orden, cada fase consume lo que produce la anterior:

- `00_normalize`: carga el dataset crudo, normaliza el texto (minúsculas,
  limpieza de ruido, lematización con spaCy) y exporta el dataset preprocesado
  a `data/processed/`.
- `01_explore`: análisis exploratorio. Distribución de clases, frecuencia de
  términos y estadísticas descriptivas.
- `02_features`: vectorización TF-IDF y features referenciales. La
  vectorización productiva ocurre dentro del pipeline de modelado.
- `03_train`: entrenamiento original de los 7 clasificadores (pipeline
  `TfidfVectorizer` + clasificador, CV=5, F1, umbral de 0.5). Queda como
  referencia: los modelos que usa la aplicación los entrena
  `scripts/train_models.py` sobre el corpus deduplicado.

La configuración de cada modelo, las semillas y el entorno están en
[`reports/experiment_setup.md`](reports/experiment_setup.md).

### Scripts

Cada script escribe su resultado en [`reports/`](reports/):

| Script | Qué hace | Resultado |
| ------ | -------- | --------- |
| `audit_provenance.py` | Huella del archivo crudo, filas descartadas al normalizar y deduplicación | `audit_provenance.json` |
| `audit_source_match.py` | Atribuye cada fila del CSV crudo a los conjuntos de Kaggle que contienen su texto | salida por consola |
| `audit_orphan_match.py` | Busca en otros candidatos las filas sin fuente conocida | salida por consola |
| `audit_label_consistency.py` | Compara la etiqueta binaria con la etiqueta original de cada fuente | `audit_label_consistency.json` |
| `train_models.py` | Deduplica, parte 80/20 sin textos compartidos, valida con 5 pliegues y reentrena los 7 modelos del backend | `train_models.json`, predicciones `oof_predictions.csv` y `test_predictions.csv` |
| `evaluate_consensus.py` | Pesos del consenso con F1 fuera de pliegue y su evaluación en prueba | `evaluate_consensus.json`, `test_sample_ids.csv` |
| `eda_ablation.py` | Relectura del análisis exploratorio y ablación de longitud y negación | `eda_ablation.json` |
| `measure_latency.py` | Latencia p50 y p95 por endpoint del backend | `measure_latency.json` |
| `generate_figures.py` | Diagrama del proceso de investigación | `figures/figura_3_pipeline.png` |

`common.py` reúne las rutas, la semilla, la deduplicación y la definición de
los modelos que comparten los scripts.

## Dataset

El corpus es una compilación de fuentes públicas que se descargó de Kaggle en
2024 ya unificada y con etiqueta binaria 0/1. El archivo original no se
encontró publicado. Su composición se reconstruyó comparando el texto de cada
fila con las fuentes candidatas (`scripts/audit_source_match.py`):

| Fuente | Filas del corpus |
|---|---|
| [andrewmvd/cyberbullying-classification](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification) (CC BY 4.0), derivado de SOSNet (Wang, Fu y Lu, IEEE BigData 2020) | 49.671 |
| [syedabbasraza/suspicious-communication-on-social-platforms](https://www.kaggle.com/datasets/syedabbasraza/suspicious-communication-on-social-platforms), que incluye textos de Formspring y contiene el 75 % de [soorajtomar/cyberbullying-tweets](https://www.kaggle.com/datasets/soorajtomar/cyberbullying-tweets) | 24.750 |
| Tweets de Waseem y Hovy (2016) vía [gbiamgaurav/cyberbullying-detection](https://www.kaggle.com/datasets/gbiamgaurav/cyberbullying-detection), sin contar los que ya están en andrewmvd | 2.787 |
| soorajtomar, solo ahí | 2 |
| Sin fuente identificada | 4.207 |

En total se explica el 94,8 % de las filas. De las filas que vienen de
syedabbasraza, 3.379 tienen la etiqueta invertida respecto de esa fuente. El
detalle está en `reports/corpus_provenance.md`.

Los datos crudos (`data/raw/`) no se versionan: contienen tweets reales con
handles de terceros. El pipeline espera el archivo en
`data/raw/cyberbullying.csv` (81.417 filas, columnas `tweet_text` y
`cyberbullying_type` binaria 0/1, SHA-256
`a32acca3bd959c69ab93d3e15d0eda78280f04c285d234965ac27cd9ec905940`).

## Ejecución con Docker Compose

Requisitos: Docker con el plugin Compose y [Git LFS](https://git-lfs.com)
instalado (los modelos entrenados se versionan con LFS; sin él, el clon
descargaría punteros rotos en vez de los archivos reales).

```sh
make up
```

- Frontend (Streamlit): `http://localhost:8501`
- Backend (FastAPI): `http://localhost:8000`. La raíz redirige a la
  documentación interactiva del propio backend (Swagger UI).

Comandos útiles: `make down` (detener), `make logs` (logs en vivo), `make ps`
(estado).

## Uso de la Aplicación

1. Abre `http://localhost:8501`.
2. Ingresa el texto a clasificar.
3. Ejecuta y mira el veredicto del consenso ponderado por F1 y la comparación
   entre los 7 modelos.

- **Etiqueta**: veredicto del consenso: `Bullying`, `No Bullying` o `Incierto`
  (banda de incertidumbre 45–55%).
- **Confianza**: score ponderado de bullying y acuerdo entre modelos, en
  porcentaje.

## Desarrollo local

```sh
make lint
make types
make test
```

Las dependencias se instalan desde los archivos `requirements.lock`, que fijan
también las transitivas. Para regenerarlos después de editar un
`requirements.txt`, correr `make lock`.

## Reproducción de las tablas de la tesis

```sh
make init_env
make thesis-tables-processed
```

`make thesis-tables-processed` reentrena los 7 modelos desde
`data/processed/cyberbullying_preprocessed.csv`, que está versionado, y escribe
los resultados en `reports/`. Es el comando para un clon limpio. En la máquina
descrita en [`reports/experiment_setup.md`](reports/experiment_setup.md), el
entrenamiento de los 7 modelos sumó unos 70 minutos.

`make thesis-tables` además normaliza `data/raw/cyberbullying.csv` y audita su
procedencia, así que necesita el archivo crudo, que no se redistribuye (ver
[Dataset](#dataset)). Todo usa la semilla 42.

## Alcance y limitaciones

El proyecto es un MVP desarrollado en unos tres meses y sin GPU. Por eso usa
modelos clásicos de aprendizaje automático sobre representaciones TF-IDF, y su
objetivo es un pipeline completo y evaluable, no el mejor modelo posible.

- El corpus está en inglés. Los mensajes en español se traducen antes de
  clasificarse, y esa traducción no se evaluó.
- TF-IDF ignora el orden de las palabras y el contexto, por lo que el modelo
  aprende correlaciones (menciones de identidad, longitud del mensaje) y no la
  intención del autor.
- Un modelo léxico no reconoce acoso expresado con palabras que no aparecieron
  en el entrenamiento.
- El trabajo futuro prioriza modelos contextuales, la mitigación del sesgo
  asociado a términos de identidad y una evaluación en español.

## Configuración

El backend y el frontend se configuran por variables de entorno. Todas tienen
valores por defecto, así que el proyecto corre sin configuración adicional.

| Variable | Default | Descripción |
| -------- | ------- | ----------- |
| `API_URL` | `http://localhost:8000/` | URL del backend que usa el frontend (la define docker-compose) |
| `MODELS_DIR` | `backend/app/api/models` | Carpeta de los modelos serializados |
| `METRICS_PATH` | `backend/app/api/models/models_results.csv` | Archivo de métricas |
| `CORS_ORIGINS` | `["*"]` | Orígenes permitidos en el backend |
| `LOG_LEVEL` | `INFO` | Nivel de logging |
| `MODEL_TIMEOUT_SECONDS` | `10.0` | Timeout por predicción en segundos |

## Documentación

- [`reports/corpus_provenance.md`](reports/corpus_provenance.md): procedencia del corpus y criterios de etiquetado de cada fuente.
- [`reports/experiment_setup.md`](reports/experiment_setup.md): configuración de los modelos, reproducibilidad y verificación.
- `docs/` es local y no se versiona: guarda los documentos de la tesis y las herramientas para editarlos.

## Licencia

MIT. Ver [`LICENSE`](LICENSE).
