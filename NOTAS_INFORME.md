# Notas para el informe

## Errores observados

- **Acoplado de camion contado como vehiculo** (0:26 a 0:31, ID 57). El acoplado rojo recibe
  una caja y un ID propios, separados de la cabina azul, y queda registrado como un vehiculo
  rojo. En `anotaciones/verdad.csv` esta anotado en el segundo 27, por lo que `evaluate.py`
  lo cuenta como acierto.
- **Falso positivo por oclusion** (cerca de 3:40, ID 387). Un auto plateado tapado en parte
  por un camion rojo se acepta como rojo.
- **Un camion contado varias veces** (3:38 a 3:46, IDs 384, 389 y 395). El tracker le cambia
  el ID y genera un evento nuevo cada vez.

## Observaciones al revisar el video

- Se detectaron todos los autos rojos, aunque algunos tardan mas en marcarse.
- Los bordo y rojo oscuro necesitan mas luz (o sol directo) para marcarse como rojos.
- La caja del video usa lo observado hasta ese frame, por eso puede empezar gris y pasar a
  rojo. La decision de `eventos.csv` usa el recorrido completo.

## Resultados con `evaluate.py` (tolerancia 1.5 s)

| Autos anotados | Detectados | Falsos positivos | Falsos negativos | Precision | Recall |
|---|---|---|---|---|---|
| 27 | 25 | 4 | 2 | 0.862 | 0.926 |

- Los valores HSV y el umbral se ajustaron con este mismo video y esta anotacion, por lo que
  las metricas son optimistas.
- La evaluacion empareja solo por tiempo: no verifica que el evento sea el mismo auto.
- Los 2 falsos negativos (0:12 y 3:02) no se confirmaron al revisar el video.

## Pendiente

- Citar el video: "4K Road traffic video for object detection and tracking - free download
  now!". Falta anotar autor, sitio, link y licencia.
