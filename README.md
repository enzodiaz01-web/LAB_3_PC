# Detección de Defectos Superficiales en Piezas Industriales (Visión por Computador + PCA)

Parte 1 del proyecto para **Laboratorio 3 - Programación Científica (UCN)**: descarga y preparación de **MVTec AD (`metal_nut`)**, preprocesamiento y extracción de características, generación de mapas de calor de defectos, diagrama gráfico del pipeline y pestañas de **Introducción** y **Metodología** en Streamlit.

## Estructura del Proyecto

```text
T3/
├── app.py                              # Aplicación Streamlit (Introducción y Metodología)
├── requirements.txt                    # Dependencias Python
├── assets/
│   └── pipeline_diagram.png            # Diagrama gráfico autocontenido del pipeline
├── docs/
│   └── guion_video_parte1.md           # Guión para la presentación en video
├── scripts/
│   ├── download_mvtec.py               # Descarga MVTec AD (metal_nut) e indexa con Pandas
│   ├── generate_pipeline_diagram.py    # Genera el diagrama gráfico del pipeline
│   ├── run_experiments.py              # Experimentos PCA: filtros × k → CSV + modelos .pkl
│   └── run_experiments_ucn.sh          # Lanzador para el servidor UCN (venv + log)
├── src/
│   ├── data_loader.py                  # Carga e indexación tabular (Pandas + OpenCV)
│   ├── preprocessing.py                # Grises, resize, Gaussiano, Mediana, CLAHE, Sobel, LBP, NumPy
│   ├── heatmap.py                      # Mapa de calor del error de reconstrucción
│   ├── pca_model.py                    # PCAAnomalyDetector: PCA con NumPy, reconstrucción, MSE y umbral
│   ├── metrics.py                      # AUROC, curva ROC, precisión, recall, F1, AUROC por píxel
│   ├── experiments.py                  # Grilla de experimentos y selección de la configuración final
│   ├── results_analysis.py             # Análisis Pandas de los CSV de resultados
│   ├── inference.py                    # analyze_image(): preprocesa, reconstruye, mapa de calor y veredicto
│   └── ui/
│       ├── intro_methodology.py        # Pestañas Introducción y Metodología en Streamlit
│       └── results_discussion.py       # Pestaña Resultados y Discusión
├── results/                            # CSV de experimentos (generados en el servidor UCN)
├── models/
│   ├── pca_final.pkl                   # Modelo final seleccionado (k y umbrales incluidos)
│   └── experiments/                    # Un .pkl por configuración (no versionado, se regenera)
└── tests/
    ├── test_pipeline.py                # Pruebas unitarias preprocesamiento / heatmap
    └── test_pca_model.py               # Pruebas unitarias PCA y métricas
```

## Ejecución Rápida

1. **Instalar dependencias**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Descargar y preparar el dataset MVTec AD (`metal_nut`)**:
   ```bash
   python scripts/download_mvtec.py
   ```

3. **Generar el diagrama gráfico del pipeline**:
   ```bash
   python scripts/generate_pipeline_diagram.py
   ```

4. **Ejecutar pruebas unitarias**:
   ```bash
   python -m unittest discover -s tests -v
   ```

5. **Ejecutar los experimentos PCA** (en el servidor UCN):
   ```bash
   bash scripts/run_experiments_ucn.sh
   ```
   o directamente `python scripts/run_experiments.py` (`--quick` para una prueba corta, `--help` para ver todas las opciones).
   Genera en `results/`: `experiments.csv`, `scores.csv`, `variance.csv`, `projections.csv`,
   `threshold_comparison.csv` y `run_info.json`; y en `models/`: `pca_final.pkl` y un `.pkl` por configuración.

6. **Iniciar la aplicación Streamlit**:
   ```bash
   streamlit run app.py
   ```

## Modelo PCA (Parte 2)

- **Entrenamiento solo con piezas sanas**: `train/good` se divide en entrenamiento (80 %) y validación (20 %, semilla 42).
- **PCA con NumPy** (`src/pca_model.py`): centrado (o estandarización z-score), matriz de Gram $ZZ^\top/(N-1)$,
  valores y vectores propios con `np.linalg.eigh`, varianza explicada $\lambda_i/\sum\lambda_j$.
- **Reconstrucción y MSE**: $\hat{x} = \mu + V_k V_k^\top (x-\mu)$, $\text{MSE} = \frac{1}{D}\lVert x-\hat{x}\rVert^2$.
- **Umbral**: percentil 99 del MSE de las piezas sanas de validación (también se comparan p95, máx, 3σ e IQR).
- **Experimentos**: filtro (none/gaussian/median) × CLAHE × bordes/textura (none/sobel/lbp/sobel+lbp) × escalado,
  con $k \in \{0, 1, 2, 3, 5, 10, 15, 20, 30, 40, 50, 75, 100, 150\}$; $k=0$ es la línea base *sin PCA*.
- **Uso desde la app** (Persona 3):
  ```python
  from src.inference import load_final_model, analyze_image
  model = load_final_model()
  res = analyze_image(model, imagen_bgr, k=20, threshold=None)
  res.preprocessed, res.reconstructed, res.heatmap.overlay_rgb, res.mse, res.threshold, res.verdict
  ```
  `model.max_components`, `model.default_k` y `model.get_threshold(k)` sirven para configurar los sliders de $k$ y umbral.
