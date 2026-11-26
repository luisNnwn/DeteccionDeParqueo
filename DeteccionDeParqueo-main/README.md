# Sistema Inteligente de Aforo Vehicular — Panel del Vigilante

Detecta espacios libres y ocupados con YOLO y OpenCV, usando una cámara fija.
El análisis de imágenes se ejecuta localmente con YOLO y OpenCV.

## Instalación

```bash
pip install -r requirements.txt
```

Inicia la aplicación con:

```bash
python app.py
```

`app.py` contiene la interfaz y el flujo de uso; `parking_engine.py` contiene la
lógica de detección y análisis. Las pruebas automatizadas están aparte en `tests/`.

## Preparar el estacionamiento

1. En **ESPACIOS**, toma una foto de referencia desde la cámara USB o carga una imagen
   capturada desde la misma posición de la cámara.
2. Marca y guarda las esquinas de los espacios.
3. En **CÁMARA EN VIVO**, elige el índice de la cámara USB detectada y conéctala.

La imagen de referencia define la geometría y los límites de los espacios; no es una
foto que se compare píxel por píxel con cada fotograma. Con la cámara fija basta una
referencia para marcar los espacios. La iluminación puede afectar la detección, por
lo que conviene validar el rendimiento de noche durante las pruebas reales antes de
crear perfiles de iluminación separados.

## Operación en vivo

- La cámara se muestra en vivo; YOLO/OpenCV analiza un fotograma al iniciar y luego
  cada 5 minutos mientras la cámara permanece activa.
- Cada análisis actualiza automáticamente el mapa, el detalle por espacio y el conteo.
- La pantalla de cámara muestra la hora y el número de espacios ocupados.
- Los fotogramas analizados se guardan en `results/camera_snapshots` y se conservan
  durante 7 días; las capturas más antiguas se eliminan al guardar una nueva.
- El archivo de pesos de YOLO está en `models/`; no lo elimines si quieres mantener
  la detección YOLO.
