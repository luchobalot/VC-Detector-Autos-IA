# Deteccion de autos rojos en video

Trabajo de Vision por Computadora. La parte 1 es el detector y la parte 2 es el dataset,
el entrenamiento y la comparacion (al final de este archivo).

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

## Parte 2: dataset y entrenamiento

Arme un dataset con el mismo video, entrene YOLO11s de dos formas y compare los resultados con
el sistema de la parte 1.

### Dataset

Son 244 imagenes (una por segundo) con dos clases, `auto_rojo` y `otro_vehiculo`, en formato YOLO.

| Grupo | Segundos del video | Imagenes | Cajas rojas | Cajas de otros |
|---|---|---|---|---|
| train | 93 a 121 y 166 a 250 | 109 | 105 | 579 |
| val | 121 a 166 | 43 | 30 | 221 |
| test | 0 a 93 | 92 | 36 | 576 |

Separe por tramos de tiempo para que un mismo auto no quede en dos grupos. No esta en el repo:
se entrega aparte en `dataset_autos_rojos.zip`.

Para armarlo de nuevo, con el video en `video/`:

```
python src/make_dataset.py
python src/fix_labels.py
```

El primero marca las cajas con YOLO11s y el segundo aplica las correcciones que hice a mano
(`anotaciones/correcciones_dataset.csv`). Las correcciones se buscan por coordenadas, asi que en
otra maquina alguna puede no coincidir; en ese caso `fix_labels.py` avisa. El zip tiene las
etiquetas que use.

### Entrenamiento

1. Abrir `notebooks/entrenamiento_autos_rojos.ipynb` en Google Colab.
2. Elegir GPU T4 y ejecutar todas las celdas.
3. Cuando lo pida, subir `dataset_autos_rojos.zip`.

El zip lleva la carpeta `dataset/` junto con `src/config.py` y `src/color.py`, porque el notebook
usa la misma regla de color de la parte 1. Cada entrenamiento tardo unos 6 minutos.

- Config. A: backbone congelado (`freeze=11`).
- Config. B: fine-tuning completo.

### Resultados sobre test

| Sistema | Clase | Precision | Recall | F1 | AP50 |
|---|---|---|---|---|---|
| Parte 1 (YOLO11s + HSV) | auto_rojo | 1.00 | 0.86 | 0.93 | 0.89 |
| A: congelado | auto_rojo | 0.96 | 0.75 | 0.84 | 0.74 |
| B: completo | auto_rojo | 0.96 | 0.75 | 0.84 | 0.77 |
| Parte 1 (YOLO11s + HSV) | otro_vehiculo | 0.98 | 0.96 | 0.97 | 0.98 |
| A: congelado | otro_vehiculo | 0.97 | 0.97 | 0.97 | 0.99 |
| B: completo | otro_vehiculo | 0.98 | 0.95 | 0.96 | 0.98 |

Para los autos rojos sigue siendo mejor el sistema de la parte 1. La mayor diferencia es el camion
con acoplado rojo, que los modelos entrenados marcan como otro vehiculo en las 6 imagenes donde
aparece. A y B quedaron practicamente iguales. Las curvas, los graficos y los errores estan en
`evidencia/parte2/`.

### Limitaciones de la comparacion

- Son pocos autos rojos distintos, de una sola camara y de dia.
- Las cajas del dataset las propuso YOLO11s, el mismo modelo de la parte 1, y el color lo ajuste
  mirando todo el video. Las dos cosas le dan algo de ventaja.
- Quedo sin marcar un auto bordo cortado en el borde (segundo 65). En la tabla figura como falsa
  alarma de A y B, pero es un error de la etiqueta.
- Se mide imagen por imagen, sin el seguimiento entre cuadros.
