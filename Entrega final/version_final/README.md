# Modelación: las 4 familias de modelos

Desarrollo de la sección 7 del documento final (*Propuesta modelación*).

| Familia | Datos | Variable objetivo | Cuaderno |
|---|---|---|---|
| F1 | 2.736 menores con `sii` | Multiclase (`sii` de 0 a 3) | `F1_multiclase_2736.ipynb` |
| F2 | 2.736 menores con `sii` | Binaria (0 = sin riesgo, 1 = `sii` ≥ 1) | `F2_binaria_2736.ipynb` |
| F3 | 996 menores con acelerómetro | Multiclase | `F3_multiclase_reloj_996.ipynb` |
| F4 | 996 menores con acelerómetro | Binaria | `F4_binaria_reloj_996.ipynb` |
| — | Resultados de F1 a F4 | Comparativo y selección del modelo | `comparativo_final.ipynb` |

## Qué hace cada cuaderno

- Mismas decisiones de preparación de la Entrega 2 (exclusión del PCIAT, el CGAS, las temporadas y el `id`; ceros imposibles a vacío).
- Demostración de que la imputación ocurre dentro del pipeline (la mediana del imputador sale solo del entrenamiento de cada partición).
- Cuatro algoritmos más la referencia (mayoritaria): regresión logística, gradient boosting, bosque aleatorio y XGBoost, cada uno con configuración **base** y **ajustada**.
- Ajuste con validación cruzada anidada (5 × 2 por fuera, 3 por dentro): `RandomizedSearchCV` (15 combinaciones) y **Optuna** (30 intentos) para XGBoost.
- Pruebas pareadas sobre las mismas particiones: **McNemar** y Wilcoxon.
- En F3 y F4, comparación sin reloj / con reloj / solo reloj sobre los mismos 996 menores.

## Archivos

- `comun.py`: funciones compartidas (datos, modelos, métricas, pruebas, tablas y gráficas).
- `resultados/`: tablas en CSV (métricas por partición, resúmenes, hiperparámetros, McNemar, predicciones).
- `figuras/`: tablas y gráficas en PNG para el documento.

## Cómo reproducir

1. Requiere la base `../../Entrega 2/df_eda_completo.csv` (la genera `generador bd.ipynb` de la Entrega 2).
2. Librerías: `pandas`, `numpy`, `scikit-learn`, `xgboost`, `optuna`, `statsmodels`, `scipy`, `matplotlib`, `seaborn`.
3. Correr en orden F1, F2, F3, F4 y al final `comparativo_final.ipynb`. Tiempos aproximados con 16 núcleos: F1 16 min, F2 8 min, F3 29 min, F4 14 min; el comparativo tarda segundos porque solo lee `resultados/`.
