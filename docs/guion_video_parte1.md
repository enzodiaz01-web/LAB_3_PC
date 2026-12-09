# Guión para Video de Presentación (Parte 1: Problema, Datos, Filtros y Pipeline)

> **Recurso de apoyo visual**: Mantener abierta la aplicación Streamlit (`app.py`) en las pestañas **Introducción y Datos** y **Metodología, Filtros y Pipeline**.

---

## 1. Descripción del Problema y Objetivos (~45–60 s)
*(Mostrar pestaña **📖 Introducción y Datos**)*

- **Contexto industrial**: En líneas de manufactura, revisar manualmente piezas metálicas buscando grietas, rayas o abolladuras es lento, costoso y depende de la fatiga visual del operario.
- **El cuello de botella de los datos**: En la práctica industrial abundan las fotos de piezas en buen estado, pero existen muy pocos ejemplos de cada falla posible. Por eso un clasificador supervisado tradicional no escala bien.
- **Nuestra solución**: Entrenar un modelo **PCA** *únicamente* con piezas normales para que aprenda cómo se ve una pieza sana. Al reconstruir una pieza nueva, si tiene un defecto el error de reconstrucción (MSE) se dispara y, restando la imagen original con la reconstruida, generamos un **mapa de calor** que ubica la falla.

---

## 2. Los Datos: MVTec Anomaly Detection Dataset (~45 s)
*(Hacer scroll a la tabla resumen de Pandas y la galería de muestras en la pestaña **Introducción y Datos**)*

- Trabajamos con la categoría **`metal_nut`** del dataset **MVTec AD**.
- Como se observa en la tabla generada con **Pandas**:
  - La partición `train` contiene **exclusivamente imágenes normales (`good`)** para ajustar el PCA sin contaminación de fallas.
  - La partición `test` mezcla piezas buenas (`good`) con distintos defectos reales (`bent`, `color`, `flip`, `scratch`) más sus máscaras `ground_truth`.
- *(Señalar brevemente la galería de muestras comparando una tuerca normal frente a `scratch` o `bent`)*.

---

## 3. Filtros de Preprocesamiento y Visión por Computador (~60–75 s)
*(Cambiar a pestaña **⚙️ Metodología, Filtros y Pipeline** y usar el **Explorador Interactivo de Filtros**)*

- Mostrar en vivo sobre una pieza con defecto (`scratch`):
  1. **Escala de grises y Redimensionamiento (`128×128`)**: reducimos de 3 canales a 1 y unificamos dimensiones para obtener vectores de tamaño fijo ($128 \times 128 = 16.384$ píxeles).
  2. **Filtro Gaussiano (`5×5`)**: suaviza el ruido de alta frecuencia del sensor para que el PCA no confunda grano metálico con defectos.
  3. **Ecualización adaptativa CLAHE**: empareja la iluminación local y resalta el contraste superficial sin quemar reflejos metálicos.
  4. **Sobel y LBP**: Sobel destaca bordes y rayas finas; LBP captura patrones locales de textura.
  5. **Vectorización NumPy**: mostramos en pantalla el shape `(16384,)` y tipo `float32` normalizado en `[0, 1]`, listo para construir la matriz $\mathbf{X}$ del PCA.
  6. **Vista previa del Mapa de Calor**: mostramos cómo `generate_defect_heatmap` calcula el error cuadrático por píxel, lo suaviza y superpone el mapa `JET` sobre la zona exacta del defecto.

---

## 4. Explicación del Diagrama Gráfico del Pipeline (~45 s)
*(Mostrar `pipeline_diagram.png` en la parte superior de la pestaña **Metodología**)*

- Recorrer el diagrama de izquierda a derecha y de arriba hacia abajo:
  1. **Entrada (`MVTec AD`)** → separación estricta `train/good` vs `test`.
  2. **Preprocesamiento + Bordes/Texturas** → Grises, Resize, Gaussiano, CLAHE, Sobel/LBP.
  3. **Vectorización NumPy** → matriz $\mathbf{X} \in \mathbb{R}^{N \times 16384}$.
  4. **PCA (solo normales)** → proyección a $k$ componentes y reconstrucción $\hat{\mathbf{I}}$.
  5. **Mapa de Calor y Decisión** → error espacial $E = (I - \hat{I})^2$, mapa superpuesto y decisión binaria **APROBADA vs. DEFECTUOSA** según el umbral $\tau$ del MSE.
