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
│   └── generate_pipeline_diagram.py    # Genera el diagrama gráfico del pipeline
├── src/
│   ├── data_loader.py                  # Carga e indexación tabular (Pandas + OpenCV)
│   ├── preprocessing.py                # Grises, resize, Gaussiano, Mediana, CLAHE, Sobel, LBP, NumPy
│   ├── heatmap.py                      # Mapa de calor del error de reconstrucción
│   └── ui/
│       └── intro_methodology.py        # Pestañas Introducción y Metodología en Streamlit
└── tests/
    └── test_pipeline.py                # Pruebas unitarias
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

5. **Iniciar la aplicación Streamlit**:
   ```bash
   streamlit run app.py
   ```
