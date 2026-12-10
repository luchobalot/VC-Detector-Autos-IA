# Deteccion de autos rojos en video

Trabajo de Vision por Computadora, parte 1.

El programa toma un video de una calle filmada con camara fija, detecta los autos, se fija
cuales son rojos y guarda en un CSV en que frame y segundo aparece cada uno.

## Como funciona

Cada frame se redimensiona si es muy ancho y se suaviza un poco. Despues YOLO11s detecta los
vehiculos y ByteTrack les pone un ID. Del centro de cada caja se calcula en HSV cuanto rojo hay,
y al final se decide una vez por auto usando la mediana de los frames donde se ve grande.

## Instalacion

```
python -m venv .venv
.venv\Scripts\activate          (Windows)
source .venv/bin/activate       (Linux / Mac)
pip install -r requirements.txt
```

La primera vez se baja el modelo `yolo11s.pt`, asi que hace falta internet.

## Video

Use un recorte de [4K Road traffic video for object detection and tracking](https://www.youtube.com/watch?v=MNn9qKG2UFI),
de [Karol Majek](https://www.youtube.com/@KarolMajek) (16/07/2018, licencia Creative Commons Atribucion).
No esta en el repo: hay que bajarlo y copiarlo en `video/`.

## Como correrlo

```
python src/run_pipeline.py
python src/evaluate.py
```

Sin `--video` usa el primer video que encuentra en `video/`. Otras opciones:

```
python src/run_pipeline.py --video video/otro.mp4 --max-seconds 10
python src/run_pipeline.py --sweep
python src/calibrate_hsv.py --frame 100
```

Los parametros estan en `src/config.py`. En CPU tarda bastante: el video de 4 minutos llevo
cerca de una hora.

## Resultados

Quedan en `resultados/`:

- `eventos.csv`: una fila por auto seguido (`rojo`, `no_rojo` o `insuficiente`)
- `detecciones_por_frame.csv`
- `video_anotado.mp4`: caja roja para los autos rojos y gris para el resto
- `capturas/`

En `evidencia/` hay una copia de los resultados de mi corrida.

Para evaluar, en `anotaciones/verdad.csv` se anota el segundo en que aparece cada auto rojo.

## Limitaciones

- Los bordo en sombra cuestan mas y se reconocen cuando les da la luz.
- Un auto tapado por un camion rojo puede salir como rojo.
- Si el seguimiento pierde un auto, lo cuenta de nuevo.
- El acoplado de un camion puede contarse como otro vehiculo.
- El rango de color y el umbral los ajuste con este video, con otro hay que volver a calibrar.
