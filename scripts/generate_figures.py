"""Genera las Figuras 2 y 7, los diagramas de componentes y secuencia, el proceso y el EDA."""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from common import MODELS_DIR, SEED
from eda_ablation import load_split
from matplotlib.patches import FancyBboxPatch
from wordcloud import WordCloud

matplotlib.use("Agg")

OUT = Path(__file__).resolve().parents[1] / "reports" / "figures"
OUT.mkdir(exist_ok=True)

NAVY = "#2e3440"
SUB = "#5b6877"
EDGE = "#8ba4c2"
FACE = "#eef3f9"
ARROW = "#7a8aa0"

plt.rcParams.update(
    {
        "figure.dpi": 100,
        "font.family": "sans-serif",
    }
)

PHASES = [
    ("Preparación de datos", "dataset + normalización"),
    ("Exploración", "EDA"),
    ("Modelado", "vectorización + entrenamiento + evaluación"),
    ("Implementación", "servicios"),
]


def _text_width_pt(text, fontsize):
    fig = plt.gcf()
    fig.canvas.draw()
    probe = fig.text(0, 0, text, fontsize=fontsize)
    width_px = probe.get_window_extent(renderer=fig.canvas.get_renderer()).width
    probe.remove()
    return width_px * 72.0 / fig.dpi


def _display_title(title, inner_width_pt, max_lines=2):
    if _text_width_pt(title, 13) < inner_width_pt:
        return title
    parts = title.split()
    for n_lines in range(2, max_lines + 1):
        best = None
        for cuts in _split_indices(len(parts), n_lines):
            lines = [
                " ".join(parts[start:end]) for start, end in zip((0,) + cuts, cuts + (len(parts),))
            ]
            widest = max(_text_width_pt(line, 13) for line in lines)
            if widest < inner_width_pt and (best is None or widest < best[0]):
                best = (widest, "\n".join(lines))
        if best is not None:
            return best[1]
    return title


def _split_indices(n, k):
    if k <= 1:
        yield ()
        return
    for i in range(1, n):
        for rest in _split_indices(n - i, k - 1):
            yield (i,) + tuple(j + i for j in rest)


def figura_3_pipeline():
    fig = plt.figure(figsize=(11, 4.4))
    ax = fig.add_axes([0.02, 0.06, 0.96, 0.90])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    box_w_f, box_h_f = 0.20, 0.44
    y_box = 0.37
    y_caption = 0.145
    left_f, gap_f = 0.02, 0.05

    ax_w_in = fig.get_size_inches()[0] * 0.96
    inner_width_pt = box_w_f * ax_w_in * 72.0 - 6.0
    titles = {t: _display_title(t, inner_width_pt) for t, _ in PHASES}
    captions = {c: _display_title(c, inner_width_pt, max_lines=3) for _, c in PHASES}

    for title, caption in PHASES:
        wrapped = titles[title]
        assert all(_text_width_pt(line, 13) < inner_width_pt for line in wrapped.splitlines()), (
            f"título demasiado ancho: {title}"
        )
        wrapped_cap = captions[caption]
        assert all(
            _text_width_pt(line, 9.5) < inner_width_pt for line in wrapped_cap.splitlines()
        ), f"subtítulo demasiado ancho: {caption}"

    for i, (title, caption) in enumerate(PHASES):
        x = left_f + i * (box_w_f + gap_f)
        ax.add_patch(
            FancyBboxPatch(
                (x, y_box),
                box_w_f,
                box_h_f,
                boxstyle="round,pad=0.012",
                facecolor=FACE,
                edgecolor=EDGE,
                linewidth=1.6,
                transform=ax.transAxes,
            )
        )
        ax.text(
            x + box_w_f / 2,
            y_box + box_h_f / 2,
            titles[title],
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color=NAVY,
            transform=ax.transAxes,
        )
        ax.text(
            x + box_w_f / 2,
            y_caption,
            captions[caption],
            ha="center",
            va="center",
            fontsize=9.5,
            color=SUB,
            transform=ax.transAxes,
        )

        if i < len(PHASES) - 1:
            x0, x1 = x + box_w_f + gap_f * 0.12, x + box_w_f + gap_f * 0.88
            ax.annotate(
                "",
                xy=(x1, y_box + box_h_f / 2),
                xytext=(x0, y_box + box_h_f / 2),
                arrowprops=dict(arrowstyle="-|>", color=ARROW, lw=1.8),
                transform=ax.transAxes,
            )

    fig.suptitle(
        "Proceso de investigación", fontsize=15, fontweight="bold", color=NAVY, x=0.5, y=0.95
    )

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    x0, y0, x1, y1 = ax.get_window_extent(renderer).extents
    for text in ax.texts:
        tx0, ty0, tx1, ty1 = text.get_window_extent(renderer).extents
        assert x0 <= tx0 and y0 <= ty0 and tx1 <= x1 and ty1 <= y1, (
            f"texto fuera de la figura: {text.get_text()!r}"
        )

    path = OUT / "figura_3_pipeline.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"guardado: {path.name} ({path.stat().st_size / 1024:.0f} KB)")


def _save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"guardado: {path.name} ({path.stat().st_size / 1024:.0f} KB)")


def figuras_eda(train):
    """Celdas 11 y 15 del notebook 01_explore (histograma y nubes), solo sobre entrenamiento."""
    fig = plt.figure(figsize=(10, 5))
    for label_value in sorted(train["label"].unique()):
        subset = train.loc[train["label"] == label_value, "n_words"]
        label = f"Clase {label_value} (media: {subset.mean():.1f})".replace(".", ",")
        plt.hist(subset, bins=50, alpha=0.5, label=label)
        plt.axvline(
            subset.mean(),
            linestyle="--",
            alpha=0.8,
            color="tab:red" if label_value == 1 else "tab:blue",
        )
    plt.xlabel("Palabras por texto")
    plt.ylabel("Frecuencia")
    plt.title("Distribución de longitud en palabras por clase")
    plt.legend()
    _save(fig, "figura_3_longitud_por_clase.png")

    for label, name in ((1, "figura_4_nube_clase_1.png"), (0, "figura_5_nube_clase_0.png")):
        texts = " ".join(train.loc[train["label"] == label, "text_preprocessed"])
        # random_state fija la disposicion, el notebook la dejaba al azar.
        wc = WordCloud(collocations=False, width=2048, height=1080, random_state=SEED)
        fig = plt.figure(figsize=(10, 5))
        plt.imshow(wc.generate(texts), interpolation="bilinear")
        plt.axis("off")
        plt.title(f"Nube de palabras - Clase {label}")
        _save(fig, name)


NB_FACE = "#dce6f2"
SCRIPT_FACE = "#e2eedd"
DATA_FACE = "#f3f3f3"
LINE = "#3d5a80"

# Cajas de la Figura 2: (x, y) del centro, titulo, detalle, tipo.
PIPELINE_BOXES = {
    "crudo": ((5, 17), "Corpus crudo", "81.417 mensajes (no se redistribuye)", "data"),
    "normalize": ((15, 17), "00_normalize", "limpieza, lematización y negación", "notebook"),
    "normalizado": ((25, 17), "Conjunto normalizado", "80.974 mensajes (versionado)", "data"),
    "docs": (
        (5, 11.6),
        "01_explore, 02_features, 03_train",
        "documentación del proceso",
        "notebook",
    ),
    "eda": ((15, 11.6), "eda_ablation.py", "análisis exploratorio sobre entrenamiento", "script"),
    "train": (
        (25, 11.6),
        "train_models.py",
        "57.398 textos únicos, partición 45.918 / 11.480\n"
        "validación cruzada de 5 pliegues, 7 modelos",
        "script",
    ),
    "consensus": ((15, 6.2), "evaluate_consensus.py", "consenso, sensibilidad y lote", "script"),
    "modelos": ((25, 6.2), "Modelos exportados", "7 archivos .pkl y métricas", "data"),
    "backend": ((25, 1.4), "Backend (FastAPI)", "inferencia sobre texto nuevo", "data"),
}
PIPELINE_FACES = {"notebook": NB_FACE, "script": SCRIPT_FACE, "data": DATA_FACE}
BOX_W, BOX_H = 9.2, 3.4


def _pipeline_box(ax, key):
    (x, y), title, detail, kind = PIPELINE_BOXES[key]
    ax.add_patch(
        FancyBboxPatch(
            (x - BOX_W / 2, y - BOX_H / 2),
            BOX_W,
            BOX_H,
            boxstyle="round,pad=0,rounding_size=0.35",
            linewidth=1.8,
            linestyle="--" if key == "docs" else "-",
            edgecolor=LINE,
            facecolor=PIPELINE_FACES[kind],
        )
    )
    bold = kind != "data"
    ax.text(
        x,
        y + 0.55,
        title,
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold" if bold else "normal",
        color=NAVY,
    )
    ax.text(
        x, y - 0.65, detail, ha="center", va="center", fontsize=9.5, color=NAVY, linespacing=1.4
    )


def _arrow(ax, points):
    xs, ys = zip(*points)
    ax.plot(
        xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=LINE, linewidth=1.8, solid_capstyle="butt"
    )
    ax.annotate(
        "",
        xy=points[-1],
        xytext=points[-2],
        arrowprops={
            "arrowstyle": "-|>",
            "color": LINE,
            "lw": 1.8,
            "mutation_scale": 16,
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )


def figura_2_pipeline():
    fig, ax = plt.subplots(figsize=(16, 10.5))
    ax.set_xlim(0, 30)
    ax.set_ylim(-1, 19.5)
    ax.axis("off")
    for key in PIPELINE_BOXES:
        _pipeline_box(ax, key)
    top, bottom = BOX_H / 2, -BOX_H / 2
    _arrow(ax, [(9.6, 17), (10.4, 17)])
    _arrow(ax, [(19.6, 17), (20.4, 17)])
    _arrow(ax, [(25, 17 + bottom), (25, 11.6 + top)])
    _arrow(ax, [(25, 14.4), (15, 14.4), (15, 11.6 + top)])
    _arrow(ax, [(25, 11.6 + bottom), (25, 6.2 + top)])
    _arrow(ax, [(25, 9.1), (15, 9.1), (15, 6.2 + top)])
    _arrow(ax, [(25, 6.2 + bottom), (25, 1.4 + top)])
    for i, (label, face) in enumerate(
        [
            ("notebook de Jupyter", NB_FACE),
            ("script de Python", SCRIPT_FACE),
            ("datos o artefacto", DATA_FACE),
        ]
    ):
        y = 6.6 - i * 1.5
        ax.add_patch(
            FancyBboxPatch(
                (0.6, y - 0.4),
                1.4,
                0.8,
                boxstyle="round,pad=0,rounding_size=0.1",
                linewidth=1.4,
                edgecolor=LINE,
                facecolor=face,
            )
        )
        ax.text(2.5, y, label, va="center", fontsize=11, color=NAVY)
    ax.plot([0.6, 2.0], [2.1, 2.1], color=LINE, linewidth=1.6, linestyle="--")
    ax.text(
        2.5, 2.1, "documentación, fuera del proceso vigente", va="center", fontsize=11, color=NAVY
    )
    _save(fig, "figura_2_pipeline.png")


def _box(ax, x, y, w, h, title, detail="", face=DATA_FACE, dashed=False, size=11):
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.25",
            linewidth=1.6,
            linestyle="--" if dashed else "-",
            edgecolor=LINE,
            facecolor=face,
        )
    )
    dy = 0.35 if detail else 0
    ax.text(
        x, y + dy, title, ha="center", va="center", fontsize=size, fontweight="bold", color=NAVY
    )
    if detail:
        ax.text(
            x,
            y - 0.45,
            detail,
            ha="center",
            va="center",
            fontsize=size - 2.5,
            color=NAVY,
            linespacing=1.3,
        )


def _container(ax, x0, y0, w, h, label):
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.4",
            linewidth=1.8,
            edgecolor=LINE,
            facecolor="white",
        )
    )
    ax.text(
        x0 + 0.4,
        y0 + h - 0.5,
        label,
        ha="left",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color=NAVY,
    )


def figura_componentes():
    fig, ax = plt.subplots(figsize=(16, 9.5))
    ax.set_xlim(0, 32)
    ax.set_ylim(0, 19)
    ax.axis("off")
    _box(ax, 1.9, 13.2, 3.0, 1.8, "Usuario", face="white")
    _container(ax, 4.0, 2.5, 7.6, 14.5, "Frontend (Streamlit)")
    _box(ax, 7.8, 13.2, 6.2, 2.0, "streamlit_app.py", "interfaz y guía de uso", NB_FACE)
    _box(ax, 7.8, 9.6, 6.2, 2.0, "presentation.py", "etiquetas, colores y advertencias", NB_FACE)
    _box(ax, 7.8, 6.0, 6.2, 2.0, "api.py", "cliente HTTP de la API", NB_FACE)
    _container(ax, 12.6, 1.0, 14.6, 17.0, "Backend (FastAPI)")
    _box(ax, 16.4, 15.6, 6.6, 1.9, "main.py", "X-Request-ID y registros JSON", SCRIPT_FACE)
    _box(
        ax,
        16.4,
        10.6,
        6.6,
        2.4,
        "router.py",
        "/predict, /compare, /info, /healthcheck",
        SCRIPT_FACE,
    )
    _box(ax, 16.4, 5.0, 6.6, 1.9, "schemas.py", "validación de la entrada", SCRIPT_FACE)
    right = [
        (15.6, "translation.py", "proveedores en cascada"),
        (12.6, "normalization.py", "limpieza y lematización"),
        (9.6, "models.py", "ModelManager, 7 pipelines .pkl"),
        (6.6, "consensus.py", "pesos, proporción y veredicto"),
        (3.6, "metrics.py", "lee models_results.csv"),
    ]
    for y, title, detail in right:
        _box(ax, 23.5, y, 6.2, 1.9, title, detail, SCRIPT_FACE)
        _arrow(ax, [(20.1, y), (20.4, y)])
    ax.plot([19.7, 20.1], [10.6, 10.6], color=LINE, linewidth=1.8)
    ax.plot([20.1, 20.1], [3.6, 15.6], color=LINE, linewidth=1.8)
    _box(ax, 29.9, 15.6, 3.8, 2.6, "Proveedores", "DeepL, Google\ny MyMemory", dashed=True)
    _arrow(ax, [(3.4, 13.2), (4.7, 13.2)])
    _arrow(ax, [(7.8, 12.2), (7.8, 10.6)])
    _arrow(ax, [(4.7, 12.6), (4.4, 12.6), (4.4, 6.0), (4.7, 6.0)])
    _arrow(ax, [(10.9, 6.0), (12.1, 6.0), (12.1, 10.6), (13.1, 10.6)])
    _arrow(ax, [(16.4, 14.65), (16.4, 11.8)])
    _arrow(ax, [(16.4, 9.4), (16.4, 5.95)])
    _arrow(ax, [(26.6, 15.6), (28.0, 15.6)])
    ax.text(
        0.6,
        0.4,
        "Cada recuadro grande es un contenedor de Docker. Las flechas indican qué "
        "módulo llama a cuál, y la línea punteada marca servicios externos.",
        fontsize=10,
        color=NAVY,
    )
    _save(fig, "figura_componentes.png")


SEQ_ACTORS = [
    "Usuario",
    "Frontend",
    "router.py",
    "translation.py",
    "Proveedor\nexterno",
    "normalization.py",
    "models.py",
    "consensus.py\ny metrics.py",
]
SEQ_STEPS = [
    (0, 1, "texto y botón Clasificar", False),
    (1, 2, "POST /compare", False),
    (2, 2, "valida el cuerpo (schemas.py)", False),
    (2, 3, "traducir el texto", False),
    (3, 4, "pedido al primer proveedor disponible", False),
    (4, 3, "texto en inglés", True),
    (3, 2, "texto traducido y proveedor", True),
    (2, 5, "normalizar", False),
    (5, 2, "texto normalizado", True),
    (2, 6, "predecir con los 7 modelos", False),
    (6, 2, "predicciones y modelos fallidos", True),
    (2, 7, "consenso con los pesos F1 de validación", False),
    (7, 2, "veredicto, proporción y acuerdo", True),
    (2, 1, "JSON con resultados y consenso", True),
    (1, 0, "veredicto, indicadores y advertencias", True),
]
SEQ_FACES = {"Usuario": "white", "Frontend": NB_FACE, "Proveedor\nexterno": DATA_FACE}


def figura_secuencia():
    fig, ax = plt.subplots(figsize=(17, 11))
    xs = [1.5 + i * 3.1 for i in range(len(SEQ_ACTORS))]
    top = len(SEQ_STEPS) + 2.2
    ax.set_xlim(0, xs[-1] + 1.6)
    ax.set_ylim(-0.2, top + 1.2)
    ax.axis("off")
    for x, name in zip(xs, SEQ_ACTORS, strict=True):
        _box(
            ax,
            x,
            top,
            2.8,
            1.3,
            name,
            face=SEQ_FACES.get(name, SCRIPT_FACE),
            dashed=name.startswith("Proveedor"),
            size=10,
        )
        ax.plot([x, x], [top - 0.65, 0.2], color=LINE, linewidth=1.0, linestyle=":")
    for i, (a, b, label, reply) in enumerate(SEQ_STEPS):
        y = top - 1.6 - i
        ax.text(0.15, y, f"{i + 1}", va="center", fontsize=9, color=SUB)
        if a == b:
            x = xs[a]
            ax.plot([x, x + 0.7, x + 0.7], [y + 0.2, y + 0.2, y - 0.25], color=LINE, linewidth=1.4)
            ax.annotate(
                "",
                xy=(x, y - 0.25),
                xytext=(x + 0.7, y - 0.25),
                arrowprops={"arrowstyle": "-|>", "color": LINE, "lw": 1.4},
            )
            ax.text(
                x + 0.85,
                y,
                label,
                va="center",
                fontsize=9.5,
                color=NAVY,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
            )
            continue
        ax.annotate(
            "",
            xy=(xs[b], y),
            xytext=(xs[a], y),
            arrowprops={
                "arrowstyle": "-|>",
                "color": LINE,
                "lw": 1.4,
                "linestyle": "--" if reply else "-",
            },
        )
        ax.text(
            (xs[a] + xs[b]) / 2,
            y + 0.18,
            label,
            ha="center",
            va="bottom",
            fontsize=9.5,
            color=NAVY,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )
    ax.text(
        0.15,
        -0.1,
        "Flecha continua, llamada. Flecha discontinua, respuesta.",
        fontsize=10,
        color=NAVY,
    )
    _save(fig, "figura_secuencia.png")


MODEL_NAMES_ES = {
    "Logistic Regression": "Regresión Logística",
    "Multinomial Naive Bayes": "Naive Bayes Multinomial",
    "Support Vector Machine (Linear Kernel)": "SVM lineal",
    "Random Forest": "Random Forest",
    "Gradient Boosting": "Gradient Boosting",
    "XGBoost": "XGBoost",
    "Neural Network": "Perceptrón Multicapa",
}
METRICS = [
    ("Precision", "#2e4a7d"),
    ("Recall", "#e0a458"),
    ("F1", "#5b8cc4"),
    ("Accuracy", "#9c6b98"),
]


def figura_7_metricas():
    """Metricas de prueba de los siete modelos, ordenadas por F1, desde models_results.csv."""
    results = pd.read_csv(MODELS_DIR / "models_results.csv").sort_values("F1")
    assert set(results["Model"]) == set(MODEL_NAMES_ES), (
        "models_results.csv no tiene los siete modelos"
    )
    fig, ax = plt.subplots(figsize=(10, 7))
    height = 0.2
    for k, (metric, color) in enumerate(METRICS):
        ys = [i + (k - 1.5) * height for i in range(len(results))]
        label = "F1-Score" if metric == "F1" else metric
        ax.barh(ys, results[metric], height=height, color=color, label=label)
        for y, value in zip(ys, results[metric]):
            ax.text(
                value + 0.003,
                y,
                f"{value:.3f}".replace(".", ","),
                va="center",
                fontsize=7.5,
                color=NAVY,
            )
    ax.set_yticks(range(len(results)))
    ax.set_yticklabels([MODEL_NAMES_ES[m] for m in results["Model"]], fontsize=10)
    ax.set_xlim(0.6, 1.0)
    ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.1f}".replace(".", ","))
    ax.set_xlabel(
        "Valor de la métrica en el conjunto de prueba (el eje comienza en 0,6)", fontsize=10
    )
    ax.grid(axis="x", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles[::-1],
        labels[::-1],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=4,
        fontsize=9,
        frameon=False,
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    _save(fig, "figura_7_metricas.png")


def main():
    figura_7_metricas()
    figura_2_pipeline()
    figura_componentes()
    figura_secuencia()
    figura_3_pipeline()
    _, train, _ = load_split()
    figuras_eda(train)


if __name__ == "__main__":
    main()
