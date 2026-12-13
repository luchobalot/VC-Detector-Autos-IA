# Evidencia

Resultados de correr `python src/run_pipeline.py` sobre el video de trafico
(7509 frames, Python 3.14.6, sin GPU).

- `eventos.csv`: 337 autos seguidos, 29 rojos, 295 no rojos y 13 insuficientes
- `metricas.txt`: salida de `src/evaluate.py`
- `aciertos/`, `descartados/`, `errores/`: capturas
- `frames/`: imagenes del video anotado

Un mismo vehiculo puede figurar mas de una vez si el seguimiento le cambia el ID.

## Parte 2 (`parte2/`)

Resultados del entrenamiento en Colab.

- `comparacion_test.csv` y `comparacion.png`: los tres sistemas sobre test
- `curvas_entrenamiento.png`: perdidas y mAP de las configuraciones A y B
- `errores_0.jpg` (parte 1), `errores_1.jpg` (A), `errores_2.jpg` (B): fallas con autos rojos.
  En amarillo lo que no encontro y en azul lo que marco de mas
