# Detección de Defectos Superficiales en Piezas Industriales (Visión por Computador + PCA)

Proyecto del **Laboratorio 3 - Programación Científica (UCN)**. Detecta tuercas metálicas defectuosas de **MVTec AD (`metal_nut`)** entrenando un **PCA solo con piezas sanas**: si al reconstruir una pieza el error (MSE) supera un umbral, la pieza se rechaza, y la diferencia entre original y reconstrucción forma un **mapa de calor** que ubica el defecto. Incluye una aplicación **Streamlit** con una demo interactiva y las secciones informativas del trabajo.

| Parte | Contenido |
|---|---|
| 1 | Datos, preprocesamiento, mapa de calor, diagrama del pipeline, pestañas de Introducción y Metodología |
| 2 | Modelo PCA, experimentos, resultados (`results/`, `models/`), pestaña de Resultados y Discusión |
| 3 | Estructura del proyecto, demo interactiva, arquitectura (UML), conclusiones, referencias |

## Estructura del Proyecto

```text
LAB_3_PC/
├── app.py                              # Aplicación Streamlit (6 pestañas)
├── requirements.txt                    # Dependencias Python
├── assets/
│   ├── pipeline_diagram.png            # Diagrama gráfico autocontenido del pipeline
│   └── uml_diagram.png                 # Diagrama UML del software
├── docs/
│   ├── guion_video_parte1.md           # Guiones para la presentación en video
│   ├── guion_video_parte2.md
│   ├── guion_video_parte3.md
│   └── uml_diagram.mmd                 # Fuente (Mermaid) del diagrama UML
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
│       ├── intro_methodology.py        # Pestañas Introducción y Metodología
│       ├── interactive_demo.py         # Pestaña Demo interactiva (subir imagen, sliders k y umbral, veredicto)
│       ├── results_discussion.py       # Pestaña Resultados y Discusión
│       └── architecture_conclusions.py # Pestañas Arquitectura (UML), Conclusiones y Referencias
├── results/                            # CSV de experimentos (generados en el servidor UCN)
├── models/
│   ├── pca_final.pkl                   # Modelo final seleccionado (k y umbrales incluidos)
│   └── experiments/                    # Un .pkl por configuración (no versionado, se regenera)
└── tests/
    ├── test_pipeline.py                # Pruebas unitarias preprocesamiento / heatmap
    └── test_pca_model.py               # Pruebas unitarias PCA y métricas
```

## Ejecución Rápida

Requiere Python 3.10 o superior.

1. **Instalar dependencias** (se recomienda un entorno virtual):
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # en Windows: .venv\Scripts\activate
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
   La app **no reentrena nada**: carga `models/pca_final.pkl` y los CSV de `results/`, que ya vienen en el repositorio.
   Sin el dataset local (`data/`) la demo funciona igual subiendo una imagen; el paso 2 habilita además las imágenes de ejemplo y las métricas sobre el set de test.

## Aplicación Streamlit (6 pestañas)

| Pestaña | Qué muestra |
|---|---|
| Introducción y Datos | Problema, motivación, objetivos y descripción del dataset |
| Metodología y Pipeline | Filtros, CLAHE, Sobel/LBP, PCA y diagrama del pipeline |
| **Demo interactiva** | Subir o elegir una pieza; sliders de $k$ y umbral; original, preprocesada, reconstrucción y mapa de calor; veredicto APROBADA/DEFECTUOSA; métricas sobre el set de test en vivo |
| Resultados y Discusión | Gráficos de los experimentos (desde los CSV) y su análisis |
| Arquitectura (UML) | Diagrama UML, capas y decisiones de diseño |
| Conclusiones y Referencias | Cumplimiento de objetivos, limitaciones, mejoras y bibliografía |

Para regenerar el diagrama UML tras cambiar `docs/uml_diagram.mmd`: `npx -p @mermaid-js/mermaid-cli mmdc -i docs/uml_diagram.mmd -o assets/uml_diagram.png -s 2 -b white -w 1600`.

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