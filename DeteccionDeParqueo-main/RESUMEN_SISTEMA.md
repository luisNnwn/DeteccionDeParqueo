# Resumen del funcionamiento del sistema

## 1. Objetivo

Este proyecto es una aplicación de escritorio para controlar la ocupación de un estacionamiento. Permite analizar:

- fotos estáticas,
- videos,
- cámara en vivo,
- y mostrar el estado de cada plaza (ocupada o libre) junto con información adicional como tipo y color del vehículo.

`app.py` contiene la interfaz Tkinter y los flujos con los que interactúa el usuario.
`parking_engine.py` concentra la configuración y el motor de detección y análisis con
YOLO y OpenCV. Las pruebas están separadas en `tests/` y no forman parte del
arranque normal de la aplicación.

## 2. Arquitectura general

El sistema combina dos partes:

1. Interfaz y definición del mapa del estacionamiento (`app.py`)
2. Detección local de vehículos con YOLO + OpenCV (`parking_engine.py`)

La aplicación está pensada para funcionar en un estacionamiento fijo, donde cada plaza debe marcarse una sola vez con un polígono o por detección automática de líneas de pintura.

## 3. Configuración y datos persistentes

La app carga dos archivos principales en la carpeta `data/`:

- `parking_config.json`: almacena los espacios del estacionamiento (`spaces`), el `capacity`, y las dimensiones de referencia de la imagen.
- `settings.json`: guarda parámetros del motor de análisis, como:
  - `analysis_interval_s`,
  - `confirm_frames`,
  - `yolo_model`,
  - filtros de detección YOLO/OpenCV,
  - etc.
- `results/last_state.json`: conserva la última ocupación por espacio y la restaura al abrir la app, solo si coincide la configuración. Si no hay un análisis válido, el mapa indica `SIN ANALISIS` en lugar de marcar los espacios como libres.

Cada espacio suele tener una ID como `A1`, `A2`, `A3`, ... y un conjunto de 4 puntos que describen el polígono del hueco.

## 4. Interfaz del sistema

La app usa una interfaz `Tkinter` con varias pestañas:

- Vigilante: muestra el mapa del estacionamiento y métricas de ocupación.
- Fotos: permite cargar imágenes y analizar una o varias fotos.
- Cámara en vivo: conecta a webcam o cámara IP/RTSP.
- Espacios: permite definir y ajustar la geometría de los estacionamientos.
- Historial: revisa resultados previos.

El usuario puede definir los espacios una vez, guardar la configuración y luego reutilizarla para análisis subsiguientes.

## 5. Flujo de trabajo para definir espacios

La aplicación puede:

- marcar manualmente cada plaza sobre una imagen de referencia,
- o intentar detectar automáticamente filas de plazas a partir de líneas de pintura.

Cada plaza se representa como un polígono, y la app lo transforma a coordenadas internas para poder compararlo con la imagen actual.

Este paso es crucial porque el sistema no analiza la imagen completa como si fuera un único bloque: analiza cada hueco individualmente.

## 6. Pipeline de análisis de una imagen

Cuando se analiza una foto o un frame de video, la app llama a funciones como `analyze_frame()` y `analyze_raw()`.

La secuencia típica es:

1. Cargar la imagen y los espacios definidos.
2. Interpretar cada plaza por separado.
3. YOLO detecta vehículos y asigna cada resultado al espacio con mayor solapamiento.
4. OpenCV ayuda con objetos parcialmente visibles y descarta sombras y falsos positivos.
5. Construir el resultado final con ocupación, tipo y color del vehículo.

## 7. Motor local: YOLO + OpenCV

### YOLO

El modelo predeterminado es `yolo11m.pt` (COCO), que reconoce vehículos tanto en tomas oblicuas como desde arriba. Las detecciones se asignan a los espacios definidos por el usuario según su solapamiento con cada polígono; si YOLO encuentra un vehículo en un espacio, ese espacio se marca ocupado.

### OpenCV

OpenCV complementa la detección con:

- filtrado de sombras,
- detección de contornos,
- comparación de regiones,
- cálculo de solapamiento entre vehículos detectados y espacios,
- y comparación con una línea base automática de cada espacio.

También hay un mecanismo para descartar falsos positivos por sombras: el sistema compara el brillo medio y la textura del objeto detectado para determinar si lo que se vio es un vehículo real o simplemente una sombra.

## 8. Evitar falsos cambios: suavizado de ocupación

El sistema no cambia de estado inmediatamente tras un solo frame. Tiene una clase llamada `OccupancySmoother` que exige que varios análisis consecutivos coincidan antes de aceptar un cambio real.

Esto evita:

- parpadeos,
- fluctuaciones por ruido,
- detecciones inconsistentes entre frames.

El parámetro `confirm_frames` controla cuántos análisis deben concordar para cambiar el estado del espacio.

## 9. Cámara en vivo y análisis asíncrono

Para la cámara en vivo, el sistema usa un `AsyncAnalyzer` en un hilo separado.

La lógica es:

- capturar frames desde la cámara,
- comparar la escena con la última revisión,
- no analizar el video si la escena no cambió mucho,
- ni si no ha pasado el intervalo mínimo configurado,
- y ejecutar el análisis en segundo plano para que la interfaz no se congela.

Además, se usa una firma visual (resized grayscale) para comparar cómo cambió la escena. Si la imagen es prácticamente igual, no se procesa de nuevo.

## 10. Resultados y salida gráfica

Una vez resuelto el estado del parking, la app genera un resultado con:

- número de plazas ocupadas,
- número libres,
- porcentaje de ocupación,
- imagen anotada con colores verdes/rojos sobre cada espacio,
- notas del sistema,
- timestamp de la operación.

La imagen final suele mostrar cada plaza con su estado textual (`OCUPADO` o `LIBRE`) y, si aplica, el tipo y color del vehículo.

## 11. Línea base automática de los espacios

OpenCV guarda y actualiza automáticamente características de los espacios que identifica como vacíos. Las usa como referencia para comparar fotogramas posteriores; no es necesario marcar ejemplos ni entrenar un modelo desde la pestaña **Espacios**.

## 12. Flujo típico del sistema

En resumen, el funcionamiento del sistema es:

1. El usuario define o carga el mapa del estacionamiento.
2. La app almacena espacios y parámetros.
3. Se analiza una imagen o un frame en vivo.
4. YOLO detecta vehículos y OpenCV refina la decisión.
5. Se suaviza el estado para evitar cambios erráticos.
6. La interfaz muestra el mapa con espacios ocupados/libres y estadísticas.
7. El resultado queda disponible para consulta o historial.

## 13. Conclusión

El proyecto combina visión artificial local y lógica de control de estado para reproducir un sistema de aforo inteligente de parking. Su fortaleza está en la combinación de:

- detección local rápida,
- validación visual con OpenCV,
- y un diseño orientado a estabilidad en tiempo real.

Esto permite realizar análisis puntuales y supervisión continua con cámara sin depender de servicios externos.
