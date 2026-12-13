# Guión para Video de Presentación (Parte 3: Diagrama UML, Demostración en vivo y Conclusiones)

> **Recurso de apoyo visual**: aplicación Streamlit (`streamlit run app.py`). Pestañas **🏗️ Arquitectura (UML)**, **🔬 Demo interactiva** y **✅ Conclusiones y Referencias**.
> **Antes de grabar**: tener el dataset descargado (`python scripts/download_mvtec.py`) para elegir imágenes de ejemplo, y las cifras de este guion verificadas contra la app (si se re-ejecutan los experimentos, los números pueden cambiar).
> Tiempo total sugerido: **3 a 4 minutos**.

---

## 1. Diseño de software: diagrama UML (~60–75 s)
*(Mostrar la pestaña **Arquitectura (UML)**)*

- **Idea central**: separamos la aplicación en tres capas para que la interfaz no tenga algoritmos dentro.
  1. **Interfaz** (`app.py` y `src/ui/*`): solo muestra resultados y recibe parámetros (sliders, subida de imagen).
  2. **Lógica de aplicación** (`inference.py`, `results_analysis.py`, `metrics.py`, `experiments.py`): coordina el flujo.
  3. **Procesamiento y modelo** (`preprocessing.py`, `heatmap.py`, `pca_model.py`): filtros, PCA, reconstrucción, MSE y mapa de calor.
- **Señalar en el diagrama**:
  - La clase central **`PCAAnomalyDetector`**: entrenar (`fit`), reconstruir, calcular el error y el umbral, guardar y cargar.
  - Compone un **`PreprocessConfig`**: el modelo recuerda con qué filtros fue entrenado, así una imagen nueva siempre se procesa igual.
  - **`analyze_image`** devuelve un **`AnalysisResult`**, que contiene un **`HeatmapResult`**. La demo y la pestaña de resultados usan esa misma función (**sin duplicar código**).
- **Cierre**: "Los experimentos se corren aparte y la app solo carga el modelo `.pkl` y los CSV; mover un slider no reentrena nada."

---

## 2. Demostración en vivo (~100–120 s)
*(Pestaña **Demo interactiva**. Ensayar antes con las mismas imágenes.)*

1. **Pieza sana** (tipo `good`): mostrar las cuatro vistas (original, preprocesada, reconstrucción, mapa de calor) y el veredicto verde **APROBADA**. Explicar que la reconstrucción se parece a la original porque el PCA aprendió cómo luce una pieza normal.
2. **Pieza con defecto grande** (tipo `flip`): el MSE sube sobre el umbral, veredicto rojo **DEFECTUOSA**.
3. **Pieza con defecto sutil** (`scratch` o `color`): mostrar el mapa de calor y abrir *Comparar con la máscara real*. Esta es la parte fuerte del método: **localiza** el defecto aunque no siempre lo detecte.
4. **Slider de k**: bajarlo a 5 (reconstrucción borrosa) y subirlo a 150 (reconstruye más detalle, incluso parte del defecto). Abrir *Comparar reconstrucciones con distintos k*. Decir que k = 0 equivale a comparar con la pieza promedio (sin PCA).
5. **Slider de umbral**: desmarcar *Usar el umbral calibrado* y mover el umbral. Mostrar abajo cómo cambian en vivo la **matriz de confusión, precisión, recall y F1** sobre el set de test.
   - Umbral bajo → se detectan más defectos pero se rechazan piezas sanas.
   - Umbral alto → casi no hay falsos positivos pero se escapan defectos.
6. **Subir una imagen propia** (cualquier foto) para mostrar que la app procesa muestras nuevas.

> Si una pieza defectuosa sale APROBADA, no esconderlo: es un resultado real y se conecta con las limitaciones de la sección siguiente.

---

## 3. Conclusiones (~45–60 s)
*(Pestaña **Conclusiones y Referencias**)*

- **Qué se logró**: un sistema que detecta piezas falladas entrenando **solo con piezas sanas**, con mapas de calor y una app interactiva. Leer las métricas del panel (AUROC de imagen, AUROC por píxel, precisión y recall) directamente de la pestaña.
- **Aporte del PCA**: sin PCA (k = 0) el AUROC de imagen es equivalente al azar; con k = 50 sube de forma clara. Localiza mejor (AUROC por píxel alto) de lo que clasifica la pieza completa.
- **Limitaciones (decirlas con honestidad)**:
  - Con el umbral conservador casi no hay falsas alarmas, pero se escapan defectos sutiles (rayas y manchas de color).
  - Solo se probó la categoría `metal_nut`.
  - La configuración se eligió mirando el set de test, y el test tiene pocas piezas sanas (22).
- **Mejoras**: evaluar por parches locales en vez de toda la imagen, probar un autoencoder o características de redes preentrenadas, y calibrar el umbral según el costo de dejar pasar un defecto.

---

## Notas para quien presenta
- No afirmar que los experimentos se corrieron en el servidor UCN si `results/run_info.json` muestra otro equipo en `hostname`. Revisar eso antes de grabar.
- Si se hace una pregunta sobre por qué el recall es bajo: el umbral se fijó con el percentil 99 de piezas sanas (decisión conservadora) y el PCA global tiene dificultad con defectos pequeños; el control deslizante muestra el compromiso.