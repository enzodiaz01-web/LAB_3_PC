# Guión para Video de Presentación (Parte 2: Modelo PCA, Experimentos en el Servidor y Resultados)

> **Recurso de apoyo visual**: aplicación Streamlit (`app.py`) en la pestaña **📊 Resultados y Discusión**, y una terminal conectada al servidor UCN con el log de `scripts/run_experiments_ucn.sh`.
> Los números de este guion corresponden a la corrida actual; si se vuelve a ejecutar en el servidor, leerlos directamente desde la app.

---

## 1. Cómo usamos el PCA (~60–75 s)
*(Mostrar secciones **3.1 Varianza explicada** y **3.2 Eigen-tuercas**)*

- **Idea central**: el PCA se entrena **solo con piezas sanas** (176 de `train/good`; las otras 44 se reservan como validación). Aprende el "subespacio" de cómo se ve una tuerca normal.
- **Pasos (los mismos de Ciencia de Datos)**:
  1. Centrar los datos restando la media $\mu$ (y probamos además estandarizar con z-score).
  2. Matriz de covarianza → como cada imagen tiene 16.384 píxeles, la covarianza sería de 16.384 × 16.384 (~1 GB), así que usamos la **matriz de Gram** $ZZ^\top/(N-1)$ de 176 × 176, que tiene los mismos valores propios (truco de *Eigenfaces*).
  3. Valores y vectores propios con `np.linalg.eigh`, ordenados de mayor a menor.
  4. **Varianza explicada** $\lambda_i / \sum \lambda_j$: mostrar el gráfico acumulado y la línea del 90 % / 95 %.
- **Reconstrucción y MSE**: $\hat{x} = \mu + V_k V_k^\top (x-\mu)$. Si la pieza tiene un defecto, el PCA no lo sabe reconstruir y el **MSE sube**.
- **Umbral**: percentil 99 del MSE de las piezas sanas de validación (no usamos defectos para fijarlo, como pasaría en una fábrica real).
- **Eigen-tuercas**: señalar que la media es un anillo borroso y que PC1/PC2 tienen forma de aspas → **el PCA está modelando la rotación** de la tuerca.

---

## 2. Pruebas en el servidor UCN (~45–60 s)
*(Mostrar la terminal del servidor y luego el resumen superior de la pestaña)*

- Lanzamos `bash scripts/run_experiments_ucn.sh`, que crea el entorno, descarga los datos, corre la grilla y guarda un log con el nombre del servidor y los núcleos.
- **Grilla**: 3 filtros de ruido × CLAHE sí/no × 4 bordes/texturas × 2 escalados = **48 configuraciones**, cada una con **14 valores de $k$** (0 a 150) → **672 experimentos**.
- **Optimización**: cada configuración se preprocesa y se ajusta **una sola vez** con el máximo $k$; los demás $k$ se evalúan truncando la matriz de componentes (sin reentrenar).
- **Salidas con Pandas**: `experiments.csv` (métricas), `scores.csv` (MSE por imagen), `variance.csv`, `projections.csv`, `threshold_comparison.csv`, más los modelos `.pkl` y `run_info.json` con el servidor y tiempos.
- Métricas: MSE, precisión, recall, F1, especificidad, **AUROC de imagen** y **AUROC por píxel** contra las máscaras `ground_truth`.

---

## 3. Análisis de resultados (~90–120 s)
*(Recorrer secciones 3.3 a 3.10)*

1. **Efecto de $k$ y aporte del PCA (3.3)**: con $k=0$ (plantilla promedio, *sin PCA*) el AUROC de imagen es ~0,48, o sea **azar**; con PCA sube a ~0,69 y el AUROC por píxel de 0,74 a 0,92. En el codo se ve que el error de train cae a casi cero, pero la separación sanas/defectuosas deja de crecer desde $k \approx 50$.
2. **Filtros (3.4)**: mostrar el mapa de calor de AUROC. filtrar el ruido es clave (Gaussiano ≈ mediana, ambos muy por sobre no filtrar); Sobel es el mejor descriptor; LBP **empeora** respecto a no usar descriptor (su textura es tan ruidosa que el PCA la confunde con defecto); CLAHE ayuda.
3. **Configuración final**: **Gaussiano + CLAHE + Sobel, centrado, $k=50$** (93 % de varianza). Criterio: promedio de AUROC imagen + píxel (detectar **y** localizar); se elige el menor $k$ a menos de 0,005 del máximo (parsimonia).
4. **Umbral (3.5)**: mover el slider de τ y mostrar cómo cambian la matriz de confusión y el punto en la curva ROC; comentar la tabla de estrategias de umbral (p95, p99, máx, 3σ, IQR).
5. **Por tipo de defecto (3.6)**: `flip` se detecta perfecto; `color` es el más difícil porque **trabajamos en escala de grises**.
6. **Casos (3.8)**: mostrar un verdadero positivo con el mapa de calor sobre el defecto y un falso negativo de `color`.
7. **MSE global vs máximo local (3.9)**: el máximo del mapa de error supera al MSE en la mayoría de configuraciones → los defectos son locales y el promedio los diluye.
8. **Limitaciones (3.10)**: rotación de las piezas, escala de grises, PCA lineal y global, pocas piezas para calibrar el umbral.
