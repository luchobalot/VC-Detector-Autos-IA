# Deteccion de autos rojos en video (Vision por Computadora - Parte 1)

## Descripcion del problema y alcance

Dado un video de una calle con trafico filmada con camara fija, el sistema detecta los
vehiculos, decide cuales son rojos y registra cada aparicion en un archivo CSV
(frame, segundo y evento).

Esta es la primera parte de la evaluacion integradora: preprocesamiento,
deteccion sobre material visual con evidencia (capturas) y registro estructurado.
No incluye entrenamiento de modelos ni otras partes de la evaluacion.

### Como funciona (resumen)

1. Se lee el video frame a frame con OpenCV (que carga en BGR).
2. Cada frame se redimensiona (ancho maximo 1280 px) y se suaviza levemente.
3. YOLO preentrenado (`yolo11s.pt`, inferencia a 960 px) detecta `car` y `truck` (camionetas
   y SUV suelen salir como `truck`) y ByteTrack, ajustado en `src/tracker_trafico.yaml`,
   asigna un ID a cada vehiculo.
4. De cada caja se toma el 60% central, se pasa a HSV y se calcula el porcentaje de pixeles
   rojos. El rojo ocupa los dos extremos del tono (H 165-179 y 0-10).
5. Por cada ID se toma la **mediana** de los frames donde la caja alcanza al menos el 40%
   de su area maxima, es decir, donde el auto esta cerca y visible.

### Limitaciones conocidas

- **Rojo vs bordo, naranja o marron:** dependen de los umbrales HSV; hay que calibrarlos.
- **Luces traseras y carteles rojos:** pueden sumar rojo, sobre todo en autos chicos o tapados.
- **Camiones rojos:** al incluir la clase `truck`, tambien cuentan como vehiculos rojos.
- **Autos tapados:** una caja parcial incluye el objeto que tapa y distorsiona la medicion.
- **Cambios de ID del tracker:** si pierde un auto y le da otro ID, se cuenta dos veces.
- **Parametros ajustados al video de trafico:** los rangos HSV y el umbral (13%) se eligieron
  mirando ese video y su anotacion, asi que la precision medida sobre el es optimista.
  Con otro video hay que recalibrar.
- **Velocidad:** sin placa de video corre en CPU y un video largo tarda varios minutos.

## Instalacion

```
python -m venv .venv
.venv\Scripts\activate          (Windows)
source .venv/bin/activate       (Linux / Mac)
pip install -r requirements.txt
```

La primera ejecucion descarga `yolo11s.pt` automaticamente (requiere internet).

## Ejecucion

Los scripts se ejecutan desde la raiz del proyecto con `python src/<script>.py`.

```
python src/run_pipeline.py --video video/mi_video.mp4
python src/run_pipeline.py --video video/mi_video.mp4 --max-frames 150
python src/run_pipeline.py --video video/mi_video.mp4 --max-seconds 10
python src/run_pipeline.py --video video/mi_video.mp4 --sweep
python src/calibrate_hsv.py --video video/mi_video.mp4 --frame 100
python src/evaluate.py --tolerance 1.5
```

Si no se indica `--video`, se usa el primer video de `video/`.
Otros argumentos de `run_pipeline.py`: `--conf`, `--red-threshold`, `--model`, `--output-dir`.
Todos los valores por defecto estan en `src/config.py`.

## Estructura

| Archivo | Responsabilidad |
|---|---|
| `src/config.py` | Todos los parametros en un solo lugar |
| `src/video_io.py` | Lectura/escritura de video, fps |
| `src/preprocessing.py` | Redimensionado, suavizado y recorte de cajas |
| `src/detector.py` | YOLO + tracking |
| `src/color.py` | HSV, mascara y porcentaje de rojo |
| `src/events.py` | De detecciones por frame a eventos por track ID |
| `src/visualization.py` | Dibujo de cajas y capturas de ejemplo |
| `src/run_pipeline.py` | Script principal |
| `src/calibrate_hsv.py` | Calibracion de rangos HSV |
| `src/evaluate.py` | Comparacion contra anotacion manual |
| `anotaciones/verdad.csv` | Anotacion manual de los autos rojos (vacia: completar con el video propio) |

## Archivos de salida (carpeta `resultados/`)

- **`eventos.csv`**: una fila por track ID con `track_id, frame_inicio, segundo_inicio,
  frame_fin, segundo_fin, confianza_media, porcentaje_rojo_medio, decision`.
  La decision es `rojo`, `no_rojo` o `insuficiente` (el track tuvo menos de
  `MIN_FRAMES_FOR_DECISION` frames y no se pudo decidir). Los eventos de autos rojos son
  las filas con `decision = rojo`. Se guardan tambien los no rojos para trazabilidad.
- **`detecciones_por_frame.csv`**: una fila por auto por frame con `frame, segundo, track_id,
  confianza, porcentaje_rojo, es_rojo`. Aca `es_rojo` es la medicion de ese frame solo;
  sirve para analizar errores.
- **`video_anotado.mp4`**: cajas rojas (autos rojos) y grises (el resto) con ID y porcentaje.
  El color usa la mediana acumulada hasta ese frame, por eso puede cambiar al principio del track.
- **`capturas/`**: recortes de ejemplo `aceptado_id<ID>_rojo<pct>.jpg` y
  `descartado_id<ID>_rojo<pct>.jpg`. Se borran y regeneran en cada corrida.
- **`barrido_confianza.csv`**: tabla del modo `--sweep` (confianza 0.15, 0.30 y 0.50 con
  cantidad de eventos). Los detalles de cada corrida quedan en `resultados/barrido/`.
- **`calibracion/`**: mascaras de prueba del modo `--headless` de `calibrate_hsv.py`.

## GUIA PARA PROBAR EL SISTEMA

1. **Instalar y verificar.** Seguir la instalacion y correr
   `python -c "import ultralytics, cv2; print(ultralytics.__version__, cv2.__version__)"`.
2. **Prueba rapida.** Poner un video corto en `video/` (por ejemplo de Pexels o Pixabay) y correr
   `python src/run_pipeline.py --video video/mi_video.mp4 --max-frames 150`.
   Comprobar que se generan los archivos en `resultados/`.
3. **Revisar el video anotado.** Abrir `resultados/video_anotado.mp4` y verificar a ojo que las
   cajas esten bien ubicadas sobre los autos.
4. **Calibrar HSV.** Correr `python src/calibrate_hsv.py --video video/mi_video.mp4 --frame N`
   con un frame donde haya autos rojos y otros de colores parecidos. Ajustar los trackbars hasta que la
   mascara resalte solo los rojos, cerrar la ventana y copiar los valores impresos a
   `HSV_LOWER` y `HSV_UPPER` en `config.py`. Sin pantalla, usar `--headless` y elegir entre
   las imagenes de `resultados/calibracion/`.
5. **Revisar capturas.** Mirar `resultados/capturas/` y buscar errores tipicos: autos naranjas, bordo o con
   luces traseras aceptados, autos rojos descartados, oclusiones.
6. **Evaluar.** Anotar a mano en `anotaciones/verdad.csv` el segundo en que pasa cada auto
   rojo (una fila por auto, columna `segundo`) y correr `python src/evaluate.py`.
   Un auto real cuenta como detectado si su segundo cae dentro del intervalo
   `[segundo_inicio, segundo_fin]` de un evento rojo, mas o menos la tolerancia.
7. **Barrer umbrales de confianza.** Correr `python src/run_pipeline.py --video ... --sweep`
   y comparar la tabla `resultados/barrido_confianza.csv`.
8. **Interpretar.**
   - Muchos falsos positivos: subir `RED_PERCENT_THRESHOLD` o el umbral de confianza,
     o subir la saturacion minima (S min).
   - Se pierden autos: bajar esos umbrales o `MIN_FRAMES_FOR_DECISION`.
   - Muchos tracks `insuficiente`: el auto aparece pocos frames o el tracker lo pierde.
   - Si cambian la camara, la hora o la iluminacion, repetir la calibracion y la evaluacion
     con videos propios para confirmar que los parametros siguen sirviendo.

## Como citar fuentes de videos de terceros

Si usas videos de Pexels, Pixabay u otros sitios, anota para cada uno: **autor**, **sitio**,
**link** y **licencia**. Esa informacion debe aparecer en el informe de la entrega.
Los videos no se incluyen en este repositorio.
