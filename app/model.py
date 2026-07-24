"""
model.py
--------
Lógica de predicción: carga el modelo entrenado (.h5) y expone una
función para clasificar una flor Iris a partir de sus 4 medidas.

Esta es la única parte de la aplicación que conoce TensorFlow/Keras;
'ui.py' solo llama a 'predecir_especie()' y recibe un resultado simple
(str + dict), sin exponer detalles internos del modelo.
"""

from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model

NOMBRES_ESPECIES = ("setosa", "versicolor", "virginica")

RUTA_MODELO = Path(__file__).resolve().parent.parent / "models" / "modelo_iris.h5"

_modelo = None  # el modelo se carga una sola vez (lazy loading)


class ModeloNoEncontradoError(FileNotFoundError):
    """Se lanza cuando no existe el archivo .h5 del modelo entrenado."""


def _obtener_modelo():
    """Carga el modelo en memoria la primera vez que se necesita."""
    global _modelo
    if _modelo is None:
        if not RUTA_MODELO.exists():
            raise ModeloNoEncontradoError(
                f"No se encontró el modelo en '{RUTA_MODELO}'. "
                "Ejecuta 'python train_model.py' para generarlo, "
                "o coloca allí tu propio archivo 'modelo_iris.h5'."
            )
        _modelo = load_model(RUTA_MODELO)
    return _modelo


def predecir_especie(sepal_length: float, sepal_width: float,
                      petal_length: float, petal_width: float) -> dict:
    """
    Recibe las 4 medidas (en cm) y devuelve un diccionario con:
      - 'especie': nombre de la especie predicha
      - 'probabilidades': dict {especie: probabilidad} para cada clase
    """
    modelo = _obtener_modelo()

    entrada = np.array([[sepal_length, sepal_width, petal_length, petal_width]],
                        dtype="float32")
    salida = modelo.predict(entrada, verbose=0)[0]

    indice_predicho = int(np.argmax(salida))
    especie = NOMBRES_ESPECIES[indice_predicho]
    probabilidades = {
        NOMBRES_ESPECIES[i]: round(float(p), 4) for i, p in enumerate(salida)
    }

    return {"especie": especie, "probabilidades": probabilidades}
