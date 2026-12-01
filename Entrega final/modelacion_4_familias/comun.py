"""Funciones compartidas por los cuadernos de las 4 familias de modelos.

Cada cuaderno (F1 a F4) importa este archivo, corre su familia y guarda los
resultados en resultados/ para que el comparativo final no tenga que repetir nada.
"""
import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import loguniform
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (cohen_kappa_score, f1_score, accuracy_score, recall_score, precision_score,
                             roc_auc_score, balanced_accuracy_score, make_scorer, confusion_matrix)
from sklearn.utils.class_weight import compute_sample_weight
from scipy.stats import wilcoxon
from statsmodels.stats.contingency_tables import mcnemar
import optuna
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEMILLA = 42
N_ITER = 15            # combinaciones de hiperparámetros por búsqueda (RandomizedSearchCV)
N_TRIALS = 30          # intentos de Optuna para XGBoost
N_PARTICIONES = 5      # partición externa
N_REPETICIONES = 2     # 5 x 2 = 10 evaluaciones por modelo
RUTA_DATOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Entrega 2", "df_eda_completo.csv")

RELOJ = ["enmo_general_semana", "enmo_general_fin_de_semana", "enmo_madrugada", "enmo_libre",
         "anglez_madrugada", "light_dia", "light_madrugada"]

AZ, NA, VE, GR = "#3b7ea1", "#e08e45", "#6a994e", "#bdbdbd"
ETQ = {"Regresión logística": "Reg. logística", "Gradient boosting": "Gradient boosting",
       "Bosque aleatorio": "Bosque aleatorio", "XGBoost": "XGBoost"}
METRICA_PRINCIPAL = {"multi": "QWK", "bin": "AUC"}

os.makedirs("figuras", exist_ok=True)
os.makedirs("resultados", exist_ok=True)
sns.set_theme(style="ticks")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10})


# ----------------------------------------------------------------------------- datos
def cargar_datos():
    """Devuelve (lab, sub, SIN_RELOJ, CON_RELOJ) con las decisiones de preparación de la Entrega 2."""
    df = pd.read_csv(RUTA_DATOS)
    lab = df[df["sii"].notna()].copy()
    lab["sii"] = lab["sii"].astype(int)
    for c in ["Physical-BMI", "Physical-Weight", "Physical-Diastolic_BP", "Physical-Systolic_BP"]:
        lab.loc[lab[c] <= 0, c] = np.nan
    excluir = [c for c in lab.columns
               if c.startswith(("PCIAT", "CGAS")) or "Season" in c or c in ("id", "sii")]
    candidatas = [c for c in lab.columns if c not in excluir]
    sin_reloj = [c for c in candidatas if c not in RELOJ]
    con_reloj = sin_reloj + RELOJ
    sub = lab[lab[RELOJ].notna().any(axis=1)].copy()
    return lab, sub, sin_reloj, con_reloj


# ----------------------------------------------------------------------------- métricas
def qwk(yt, yp):
    return cohen_kappa_score(yt, yp, weights="quadratic")


SCORER = {"multi": make_scorer(qwk), "bin": "roc_auc"}


def metricas(tipo, yt, yp, proba=None):
    yt, yp = np.asarray(yt), np.asarray(yp)
    if tipo == "multi":
        return {"QWK": qwk(yt, yp),
                "F1 macro": f1_score(yt, yp, average="macro"),
                "Exactitud": accuracy_score(yt, yp),
                "Recall 2-3": recall_score(yt >= 2, yp >= 2, zero_division=0),
                "Recall 3": recall_score(yt == 3, yp == 3, zero_division=0)}
    return {"AUC": roc_auc_score(yt, proba) if proba is not None else 0.5,
            "Exactitud bal.": balanced_accuracy_score(yt, yp),
            "Recall 1": recall_score(yt, yp, zero_division=0),
            "Precisión 1": precision_score(yt, yp, zero_division=0),
            "F1 clase 1": f1_score(yt, yp, zero_division=0)}


def nombres_metricas(tipo):
    return ["QWK", "F1 macro", "Exactitud", "Recall 2-3", "Recall 3"] if tipo == "multi" else \
           ["AUC", "Exactitud bal.", "Recall 1", "Precisión 1", "F1 clase 1"]


# ----------------------------------------------------------------------------- modelos
def _imputar():
    return SimpleImputer(strategy="median", add_indicator=True)


def modelos():
    """nombre -> (modelo base, modelo para la búsqueda, espacio de búsqueda)."""
    return {
        "Regresión logística": (
            lambda: make_pipeline(_imputar(), StandardScaler(),
                                  LogisticRegression(C=0.5, class_weight="balanced", max_iter=3000)),
            lambda: make_pipeline(_imputar(), StandardScaler(), LogisticRegression(max_iter=3000)),
            {"logisticregression__C": loguniform(1e-3, 10),
             "logisticregression__class_weight": [None, "balanced"]}),
        "Gradient boosting": (
            lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                   class_weight="balanced", random_state=SEMILLA),
            lambda: HistGradientBoostingClassifier(random_state=SEMILLA),
            {"learning_rate": loguniform(0.01, 0.2),
             "max_depth": [2, 3, 4, 6, None],
             "max_iter": [100, 200, 400],
             "min_samples_leaf": [10, 20, 40, 80],
             "l2_regularization": loguniform(1e-3, 10),
             "class_weight": [None, "balanced"]}),
        "Bosque aleatorio": (
            lambda: make_pipeline(_imputar(), RandomForestClassifier(
                n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
                random_state=SEMILLA, n_jobs=1)),
            lambda: make_pipeline(_imputar(), RandomForestClassifier(random_state=SEMILLA, n_jobs=1)),
            {"randomforestclassifier__n_estimators": [200, 400],
             "randomforestclassifier__max_depth": [4, 6, 8, 12, None],
             "randomforestclassifier__min_samples_leaf": [2, 5, 10, 20],
             "randomforestclassifier__max_features": ["sqrt", 0.3, 0.5],
             "randomforestclassifier__class_weight": [None, "balanced", "balanced_subsample"]}),
    }


# ----------------------------------------------------------------------------- XGBoost + Optuna
def _xgb(tipo, **params):
    obj = {"objective": "multi:softprob", "eval_metric": "mlogloss"} if tipo == "multi" else \
          {"objective": "binary:logistic", "eval_metric": "logloss"}
    return XGBClassifier(tree_method="hist", random_state=SEMILLA, n_jobs=8, verbosity=0, **obj, **params)


XGB_BASE = {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8,
            "colsample_bytree": 0.8}


def xgb_base(X, y, tipo):
    """XGBoost con configuración fija y pesos balanceados (como los demás modelos base)."""
    return _xgb(tipo, **XGB_BASE).fit(X, y, sample_weight=compute_sample_weight("balanced", y))


def xgb_optuna(X, y, tipo, semilla):
    """Ajuste de XGBoost con Optuna (muestreo TPE). Cada intento se evalúa con validación cruzada
    de 3 particiones sobre los datos de entrenamiento recibidos; luego se reentrena con lo mejor."""
    interna = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=SEMILLA).split(X, y))

    def objetivo(trial):
        p = {"n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
             "max_depth": trial.suggest_int("max_depth", 2, 8),
             "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
             "subsample": trial.suggest_float("subsample", 0.6, 1.0),
             "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
             "min_child_weight": trial.suggest_float("min_child_weight", 1, 20, log=True),
             "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
             "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
             "gamma": trial.suggest_float("gamma", 0, 5)}
        balanceado = trial.suggest_categorical("pesos_balanceados", [True, False])
        notas = []
        for tr, va in interna:
            w = compute_sample_weight("balanced", y[tr]) if balanceado else None
            m = _xgb(tipo, **p).fit(X.iloc[tr], y[tr], sample_weight=w)
            if tipo == "multi":
                notas.append(qwk(y[va], m.predict(X.iloc[va])))
            else:
                notas.append(roc_auc_score(y[va], m.predict_proba(X.iloc[va])[:, 1]))
        return float(np.mean(notas))

    estudio = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=semilla))
    estudio.optimize(objetivo, n_trials=N_TRIALS)
    mejor = dict(estudio.best_params)
    balanceado = mejor.pop("pesos_balanceados")
    m = _xgb(tipo, **mejor).fit(X, y, sample_weight=compute_sample_weight("balanced", y) if balanceado else None)
    return m, {**mejor, "pesos_balanceados": balanceado}


# ----------------------------------------------------------------------------- evaluación
def evaluar_familia(familia, datos, tipo, conjuntos):
    """Validación cruzada anidada. Devuelve (métricas por partición, hiperparámetros, predicciones)."""
    y = datos["sii"].values if tipo == "multi" else (datos["sii"].values >= 1).astype(int)
    externas = list(RepeatedStratifiedKFold(n_splits=N_PARTICIONES, n_repeats=N_REPETICIONES,
                                            random_state=SEMILLA).split(datos, y))
    interna = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEMILLA)
    filas, elegidos, preds = [], [], []
    t0 = time.time()
    for nombre_conj, cols in conjuntos.items():
        X = datos[cols]
        for k, (tr, te) in enumerate(externas):
            d = DummyClassifier(strategy="most_frequent").fit(X.iloc[tr], y[tr])
            filas.append({"Familia": familia, "Conjunto": nombre_conj, "Modelo": "Mayoritaria",
                          "Versión": "base", "Partición": k,
                          **metricas(tipo, y[te], d.predict(X.iloc[te]),
                                     d.predict_proba(X.iloc[te])[:, -1] if tipo == "bin" else None)})
            for nombre in ETQ:
                for version in ("base", "ajustado"):
                    if nombre == "XGBoost":
                        if version == "base":
                            m = xgb_base(X.iloc[tr], y[tr], tipo)
                        else:
                            m, mejores = xgb_optuna(X.iloc[tr], y[tr], tipo, SEMILLA + k)
                            elegidos.append({"Familia": familia, "Conjunto": nombre_conj, "Modelo": nombre,
                                             "Partición": k, **mejores})
                    else:
                        base, buscable, espacio = modelos()[nombre]
                        if version == "base":
                            m = base().fit(X.iloc[tr], y[tr])
                        else:
                            m = RandomizedSearchCV(buscable(), espacio, n_iter=N_ITER, scoring=SCORER[tipo],
                                                   cv=interna, random_state=SEMILLA + k, n_jobs=-1, refit=True)
                            m.fit(X.iloc[tr], y[tr])
                            elegidos.append({"Familia": familia, "Conjunto": nombre_conj, "Modelo": nombre,
                                             "Partición": k,
                                             **{p.split("__")[-1]: v for p, v in m.best_params_.items()}})
                    yp = m.predict(X.iloc[te])
                    proba = m.predict_proba(X.iloc[te])[:, 1] if tipo == "bin" else None
                    filas.append({"Familia": familia, "Conjunto": nombre_conj, "Modelo": nombre,
                                  "Versión": version, "Partición": k, **metricas(tipo, y[te], yp, proba)})
                    preds.append(pd.DataFrame({"Familia": familia, "Conjunto": nombre_conj, "Modelo": nombre,
                                               "Versión": version, "Partición": k,
                                               "Repetición": k // N_PARTICIONES + 1,
                                               "id": datos["id"].values[te],
                                               "real": y[te], "predicho": yp}))
            print(f"  {familia} · {nombre_conj} · partición {k + 1}/{len(externas)} "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    res, hp, pr = pd.DataFrame(filas), pd.DataFrame(elegidos), pd.concat(preds, ignore_index=True)
    res.to_csv(f"resultados/{familia}_por_particion.csv", index=False)
    hp.to_csv(f"resultados/{familia}_hiperparametros_por_particion.csv", index=False)
    pr.to_csv(f"resultados/{familia}_predicciones.csv", index=False)
    return res, hp, pr


def resumir(res, tipo):
    """Tabla con media ± desviación entre particiones, y las medias y desviaciones por separado."""
    cols = nombres_metricas(tipo)
    g = res.groupby(["Familia", "Conjunto", "Modelo", "Versión"], sort=False)[cols]
    m, s = g.mean(), g.std()
    tabla = m.copy().astype(object)
    for c in cols:
        tabla[c] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(m[c], s[c])]
    return tabla.reset_index(), m.reset_index(), s.reset_index()


def mejora_pareada(res, metrica, a, b, por="Versión"):
    """Diferencia b − a calculada partición por partición (mismas particiones)."""
    claves = [c for c in ["Familia", "Conjunto", "Modelo", "Versión"] if c != por]
    p = res[res["Modelo"] != "Mayoritaria"].pivot_table(index=claves + ["Partición"], columns=por,
                                                        values=metrica)
    d = (p[b] - p[a]).groupby(level=claves, sort=False)

    def p_wilcoxon(s):
        s = s.dropna()
        return np.nan if (s == 0).all() else wilcoxon(s).pvalue

    return pd.DataFrame({"Cambio medio": d.mean().round(3), "Desv.": d.std().round(3),
                         "Particiones con mejora": d.apply(lambda s: f"{(s > 0).sum()} de {len(s)}"),
                         "p (Wilcoxon)": d.apply(p_wilcoxon).round(4)}).reset_index()


# ----------------------------------------------------------------------------- McNemar
def prueba_mcnemar(pr, a, b):
    """Prueba de McNemar entre dos modelos evaluados sobre los mismos menores y las mismas particiones.

    a y b son tuplas (Conjunto, Modelo, Versión). Se hace una prueba por cada repetición de la
    validación cruzada, porque dentro de una repetición cada menor aparece una sola vez.
    Se compara si cada modelo acertó o no el nivel exacto de cada menor:
      n01 = a acierta y b falla, n10 = a falla y b acierta.
    Si n01 + n10 < 25 se usa la versión exacta (binomial); si no, la chi-cuadrado con corrección.
    """
    filas = []
    sel = lambda t: pr[(pr.Conjunto == t[0]) & (pr.Modelo == t[1]) & (pr["Versión"] == t[2])]
    for rep in sorted(pr["Repetición"].unique()):
        pa, pb = sel(a), sel(b)
        m = pa[pa["Repetición"] == rep].merge(pb[pb["Repetición"] == rep], on=["Partición", "id"],
                                               suffixes=("_a", "_b"))
        ca, cb = m.real_a == m.predicho_a, m.real_b == m.predicho_b
        n11, n01, n10, n00 = (ca & cb).sum(), (ca & ~cb).sum(), (~ca & cb).sum(), (~ca & ~cb).sum()
        r = mcnemar([[n11, n01], [n10, n00]], exact=(n01 + n10) < 25, correction=True)
        filas.append({"A": " · ".join(a), "B": " · ".join(b), "Repetición": rep, "Menores": len(m),
                      "Aciertos A": int(ca.sum()), "Aciertos B": int(cb.sum()),
                      "Solo A acierta": int(n01), "Solo B acierta": int(n10),
                      "p (McNemar)": round(float(r.pvalue), 4)})
    return pd.DataFrame(filas)


def tabla_mcnemar(pr, pares):
    return pd.concat([prueba_mcnemar(pr, a, b) for a, b in pares], ignore_index=True)


# ----------------------------------------------------------------------------- imputación en el pipeline
def demostrar_imputacion(datos, cols, tipo="multi", n_mostrar=6):
    """Muestra que la mediana que usa el imputador sale SOLO de la parte de entrenamiento de cada
    partición, y no de todos los datos ni de la parte de prueba."""
    from sklearn.base import clone
    y = datos["sii"].values if tipo == "multi" else (datos["sii"].values >= 1).astype(int)
    X = datos[cols]
    externas = list(RepeatedStratifiedKFold(n_splits=N_PARTICIONES, n_repeats=N_REPETICIONES,
                                            random_state=SEMILLA).split(datos, y))
    pipe_modelo = modelos()["Regresión logística"][0]()
    faltan = X.isna().mean().sort_values(ascending=False)
    ejemplo = [c for c in faltan.index if 0.2 < faltan[c] < 0.9 and X[c].nunique() > 10][:n_mostrar]
    filas = []
    for k in (0, 1):
        tr, te = externas[k]
        pipe = clone(pipe_modelo).fit(X.iloc[tr], y[tr])
        imp = pipe.named_steps["simpleimputer"]
        usada = pd.Series(imp.statistics_, index=cols)
        for c in ejemplo:
            filas.append({"Partición": k + 1, "Variable": c, "% vacío": round(faltan[c] * 100, 1),
                          "Mediana usada por el imputador": round(usada[c], 4),
                          "Mediana del entrenamiento": round(X[c].iloc[tr].median(), 4),
                          "Mediana de la prueba": round(X[c].iloc[te].median(), 4),
                          "Mediana de todos los datos": round(X[c].median(), 4)})
    t = pd.DataFrame(filas)
    t["¿Igual a la del entrenamiento?"] = np.isclose(t["Mediana usada por el imputador"],
                                                    t["Mediana del entrenamiento"])
    return pipe_modelo, t


def valor_tipico(s):
    if s.isna().all():          # el hiperparámetro no es de este modelo
        return "—"
    s = s.astype(object).where(s.notna(), "ninguno")   # None (sin pesos de clase) queda como "ninguno"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in s) and pd.Series(s).nunique() > 4:
        return f"{pd.Series(s, dtype=float).median():.3g} (mediana)"
    v = s.astype(str).value_counts()
    return f"{v.index[0]} ({v.iloc[0]} de {len(s)})"


def tabla_hiperparametros(hp):
    cols = [c for c in hp.columns if c not in ("Familia", "Conjunto", "Modelo", "Partición")]
    t = hp.groupby(["Familia", "Conjunto", "Modelo"], sort=False)[cols].agg(valor_tipico).reset_index()
    return t.loc[:, (t != "—").any()]


# ----------------------------------------------------------------------------- tabla de resultados como imagen
def tabla_imagen(med, sd, tipo, titulo, archivo, conjuntos=None):
    """Dibuja la tabla de resultados (media ± desviación) lista para el documento.
    La mayoritaria va en gris como referencia y en negrita el mejor valor de cada métrica."""
    cols = nombres_metricas(tipo)
    conjuntos = conjuntos or list(dict.fromkeys(med["Conjunto"]))
    filas, estilos, conj_fila = [], [], []
    orden = ["Mayoritaria"] + list(ETQ)
    for conj in conjuntos:
        m = med[med["Conjunto"] == conj]
        s = sd[sd["Conjunto"] == conj]
        mejores = {c: m[m.Modelo != "Mayoritaria"][c].max() for c in cols}
        for mod in orden:
            for ver in (["base"] if mod == "Mayoritaria" else ["base", "ajustado"]):
                fm = m[(m.Modelo == mod) & (m["Versión"] == ver)]
                fs = s[(s.Modelo == mod) & (s["Versión"] == ver)]
                if fm.empty:
                    continue
                primera = not conj_fila or conj_fila[-1] != conj
                celdas = (([conj] if primera else [""]) if len(conjuntos) > 1 else []) + [
                    "Mayoritaria (siempre 0)" if mod == "Mayoritaria" else mod,
                    "—" if mod == "Mayoritaria" else ("Base" if ver == "base" else "Ajustado")]
                negrita = [False] * len(celdas)
                for c in cols:
                    v, e = fm[c].values[0], fs[c].values[0]
                    celdas.append(f"{v:.3f} ± {e:.3f}".replace(".", ","))
                    negrita.append(mod != "Mayoritaria" and np.isclose(v, mejores[c]))
                filas.append(celdas)
                conj_fila.append(conj)
                estilos.append((mod == "Mayoritaria", negrita))
    encabezado = (["Conjunto"] if len(conjuntos) > 1 else []) + ["Modelo", "Versión"] + [
        {"Recall 2-3": "Recall 2 y 3", "Recall 3": "Recall nivel 3", "Exactitud bal.": "Exactitud\nbalanceada",
         "Recall 1": "Recall\nclase 1", "Precisión 1": "Precisión\nclase 1", "F1 clase 1": "F1\nclase 1"}.get(c, c)
        for c in cols]

    alto = 0.3 * (len(filas) + 1) + 0.35
    fig, ax = plt.subplots(figsize=(10.5 if len(conjuntos) > 1 else 9.5, alto))
    ax.axis("off")
    anchos = ([0.11] if len(conjuntos) > 1 else []) + [0.22, 0.1]
    anchos += [(1 - sum(anchos)) / len(cols)] * len(cols)
    t = ax.table(cellText=filas, colLabels=encabezado, loc="upper center", cellLoc="center", edges="open",
                 colWidths=anchos)
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    t.scale(1, 1.45)
    ncol = len(encabezado)
    for (i, j), celda in t.get_celld().items():
        celda.set_linewidth(0)
        if i == 0:
            celda.set_text_props(weight="bold")
            celda.set_height(celda.get_height() * 1.35)
            continue
        gris, negrita = estilos[i - 1]
        if gris and not (len(conjuntos) > 1 and j == 0):
            celda.set_text_props(color="#6b6b6b", style="italic")
        if len(conjuntos) > 1 and j == 0:
            celda.set_text_props(weight="bold")
        if negrita[j]:
            celda.set_text_props(weight="bold")
    fig.canvas.draw()
    # líneas tipo libro: arriba, debajo del encabezado y al final
    bb = [t[0, j].get_window_extent() for j in range(ncol)]
    inv = ax.transAxes.inverted()
    x0 = inv.transform((bb[0].x0, 0))[0]
    x1 = inv.transform((bb[-1].x1, 0))[0]
    y_top = inv.transform((0, bb[0].y1))[1]
    y_head = inv.transform((0, bb[0].y0))[1]
    y_bot = inv.transform((0, t[len(filas), 0].get_window_extent().y0))[1]
    for y, lw in [(y_top, 1.2), (y_head, 0.7), (y_bot, 1.2)]:
        ax.plot([x0, x1], [y, y], color="k", lw=lw, transform=ax.transAxes, clip_on=False)
    # separar la referencia y los conjuntos
    for i in range(1, len(filas)):
        cambia_conj = len(conjuntos) > 1 and conj_fila[i] != conj_fila[i - 1]
        if cambia_conj:
            y = inv.transform((0, t[i + 1, 0].get_window_extent().y1))[1]
            ax.plot([x0, x1], [y, y], color="k", lw=0.5, transform=ax.transAxes, clip_on=False)
    ax.set_title(titulo, fontsize=10, loc="left", x=x0)
    nota = (f"Media ± desviación en {N_PARTICIONES * N_REPETICIONES} particiones de validación cruzada "
            f"({N_PARTICIONES} particiones × {N_REPETICIONES} repeticiones). En negrita, el mejor valor de cada métrica.\n"
            f"La mayoritaria es la referencia: un modelo útil debe superarla con claridad.")
    ax.text(x0, y_bot - 0.025, nota, transform=ax.transAxes, fontsize=7.5, va="top", ha="left",
            color="#333333", linespacing=1.4)
    plt.savefig(f"figuras/{archivo}", dpi=220, bbox_inches="tight")
    plt.show()


def tabla_simple_imagen(df, titulo, archivo, nota="", negrita=None, anchos=None, ancho_fig=10):
    """Cualquier tabla (DataFrame con texto ya formateado) como imagen, con el mismo estilo de libro.
    negrita: DataFrame booleano del mismo tamaño que df (opcional)."""
    filas = df.astype(str).values.tolist()
    ncol = len(df.columns)
    fig, ax = plt.subplots(figsize=(ancho_fig, 0.32 * (len(filas) + 1) + 0.4))
    ax.axis("off")
    t = ax.table(cellText=filas, colLabels=list(df.columns), loc="upper center", cellLoc="center",
                 edges="open", colWidths=anchos)
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    t.scale(1, 1.5)
    for (i, j), celda in t.get_celld().items():
        celda.set_linewidth(0)
        if i == 0:
            celda.set_text_props(weight="bold")
            celda.set_height(celda.get_height() * 1.35)
        elif negrita is not None and bool(negrita.iloc[i - 1, j]):
            celda.set_text_props(weight="bold")
    fig.canvas.draw()
    inv = ax.transAxes.inverted()
    bb = [t[0, j].get_window_extent() for j in range(ncol)]
    x0, x1 = inv.transform((bb[0].x0, 0))[0], inv.transform((bb[-1].x1, 0))[0]
    y_top = inv.transform((0, bb[0].y1))[1]
    y_head = inv.transform((0, bb[0].y0))[1]
    y_bot = inv.transform((0, t[len(filas), 0].get_window_extent().y0))[1]
    for y, lw in [(y_top, 1.2), (y_head, 0.7), (y_bot, 1.2)]:
        ax.plot([x0, x1], [y, y], color="k", lw=lw, transform=ax.transAxes, clip_on=False)
    ax.set_title(titulo, fontsize=10, loc="left", x=x0)
    if nota:
        ax.text(x0, y_bot - 0.025, nota, transform=ax.transAxes, fontsize=7.5, va="top", ha="left",
                color="#333333", linespacing=1.4)
    plt.savefig(f"figuras/{archivo}", dpi=220, bbox_inches="tight")
    plt.show()


# ----------------------------------------------------------------------------- gráficas
def grafica_base_vs_ajuste(med, sd, tipo, conjunto, titulo, archivo):
    met = METRICA_PRINCIPAL[tipo]
    m = med[med["Conjunto"] == conjunto]
    s = sd[sd["Conjunto"] == conjunto]
    nombres = list(ETQ)
    y = np.arange(len(nombres))
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for j, (ver, col, lab) in enumerate([("base", GR, "Configuración base"), ("ajustado", AZ, "Con ajuste")]):
        sel = lambda d, n: d[(d.Modelo == n) & (d["Versión"] == ver)][met].values[0]
        mm, ss = [sel(m, n) for n in nombres], [sel(s, n) for n in nombres]
        pos = y + (0.2 if j == 0 else -0.2)
        ax.barh(pos, mm, height=0.38, xerr=ss, color=col, capsize=2, label=lab)
        for yy, v, e in zip(pos, mm, ss):
            ax.text(v + e + 0.006, yy, f"{v:.3f}", va="center", fontsize=8)
    ref = m[m.Modelo == "Mayoritaria"][met].values[0]
    ax.axvline(ref, color="k", ls=":", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([ETQ[n] for n in nombres])
    ax.set_xlabel(f"{met} (media ± desviación, {N_PARTICIONES * N_REPETICIONES} particiones)")
    ax.set_title(titulo, fontsize=10)
    ax.set_xlim(ref - 0.02 if tipo == "multi" else 0.45, (m[met] + s[met]).max() * 1.15)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
    plt.tight_layout()
    plt.savefig(f"figuras/{archivo}", dpi=200)
    plt.show()


def grafica_efecto_reloj(med, sd, tipo, titulo, archivo, conjuntos=("Sin reloj", "Con reloj", "Solo reloj")):
    """Compara los conjuntos de variables con los modelos ajustados, sobre los mismos menores."""
    met = METRICA_PRINCIPAL[tipo]
    conjuntos = [c for c in conjuntos if c in set(med["Conjunto"])]
    colores = {"Sin reloj": GR, "Con reloj": NA, "Solo reloj": VE}
    nombres = list(ETQ)
    y = np.arange(len(nombres))
    k = len(conjuntos)
    alto = 0.8 / k
    fig, ax = plt.subplots(figsize=(6.6, 0.9 + 0.75 * len(nombres) * k / 2))
    for j, conj in enumerate(conjuntos):
        sel = lambda d, n: d[(d.Modelo == n) & (d["Versión"] == "ajustado") & (d.Conjunto == conj)][met].values[0]
        mm, ss = [sel(med, n) for n in nombres], [sel(sd, n) for n in nombres]
        pos = y + (k - 1) / 2 * alto - j * alto
        ax.barh(pos, mm, height=alto * 0.95, xerr=ss, color=colores.get(conj, AZ), capsize=2, label=conj)
        for yy, v, e in zip(pos, mm, ss):
            ax.text(v + e + 0.006, yy, f"{v:.3f}", va="center", fontsize=7.5)
    ref = med[med.Modelo == "Mayoritaria"][met].iloc[0]
    ax.axvline(ref, color="k", ls=":", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([ETQ[n] for n in nombres])
    ax.set_xlabel(f"{met} con ajuste (media ± desviación)")
    ax.set_title(titulo, fontsize=10)
    ax.set_xlim(ref - 0.02 if tipo == "multi" else 0.45, (med[met] + sd[met]).max() * 1.15)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=k, frameon=False)
    plt.tight_layout()
    plt.savefig(f"figuras/{archivo}", dpi=200)
    plt.show()


def matriz_confusion(pr, med, tipo, conjunto, titulo, archivo):
    """Matriz del mejor modelo ajustado (% por fila). Se usa solo la primera repetición de la
    validación, para que cada menor aparezca una sola vez."""
    met = METRICA_PRINCIPAL[tipo]
    cand = med[(med["Versión"] == "ajustado") & (med.Conjunto == conjunto) & (med.Modelo != "Mayoritaria")]
    mejor = cand.loc[cand[met].idxmax(), "Modelo"]
    p = pr[(pr.Modelo == mejor) & (pr["Versión"] == "ajustado") & (pr.Conjunto == conjunto)
           & (pr["Partición"] < N_PARTICIONES)]
    etq = [0, 1, 2, 3] if tipo == "multi" else [0, 1]
    cm = confusion_matrix(p.real, p.predicho, labels=etq, normalize="true") * 100
    n = confusion_matrix(p.real, p.predicho, labels=etq)
    fig, ax = plt.subplots(figsize=(4.2, 3.4) if tipo == "multi" else (3.4, 2.8))
    anot = np.array([[f"{cm[i, j]:.0f} %\n({n[i, j]})" for j in range(len(etq))] for i in range(len(etq))])
    sns.heatmap(cm, annot=anot, fmt="", cmap="Blues", vmin=0, vmax=100, cbar=False, ax=ax,
                xticklabels=etq, yticklabels=etq, annot_kws={"fontsize": 8})
    palabra = "Nivel" if tipo == "multi" else "Clase"
    ax.set_xlabel(f"{palabra} predicho" if tipo == "multi" else "Clase predicha")
    ax.set_ylabel(f"{palabra} real")
    ax.set_title(f"{titulo}\n{mejor} con ajuste", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"figuras/{archivo}", dpi=200)
    plt.show()
    return mejor
