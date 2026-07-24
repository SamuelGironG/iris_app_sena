"""
train_model.py
----------------
Script AUXILIAR (no forma parte del árbol de carpetas solicitado) que
entrena una red neuronal simple con Keras/TensorFlow para el dataset
Iris y la guarda en 'models/modelo_iris.h5'.

No tengo acceso al modelo .h5 que generaste en tu Actividad 1, así que
este script produce uno equivalente para que la app funcione de
inmediato. Si ya tienes tu propio 'modelo_iris.h5', simplemente
reemplaza el archivo en la carpeta 'models/' y NO necesitas ejecutar
este script — la app usará el tuyo automáticamente.

Uso:
    python train_model.py
"""

from pathlib import Path

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from tensorflow.keras import Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical

# Nota: se entrena directamente con las medidas en cm, sin escalar,
# para que 'app/model.py' pueda pasarle al modelo los valores tal cual
# los ingresa el usuario en la interfaz, sin depender de un escalador
# adicional que no está contemplado en la estructura solicitada.


def entrenar_y_guardar_modelo() -> None:
    dataset = load_iris()
    X, y = dataset.data, dataset.target
    y_categorico = to_categorical(y, num_classes=3)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_categorico, test_size=0.2, random_state=42, stratify=y
    )

    modelo = Sequential([
        Input(shape=(4,)),
        Dense(16, activation="relu"),
        Dense(8, activation="relu"),
        Dense(3, activation="softmax"),
    ])
    modelo.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    modelo.fit(X_train, y_train, epochs=100, batch_size=8, verbose=0)

    perdida, precision = modelo.evaluate(X_test, y_test, verbose=0)
    print(f"Accuracy en test: {precision:.4f}")

    ruta_salida = Path(__file__).resolve().parent / "models" / "modelo_iris.h5"
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    modelo.save(ruta_salida)
    print(f"Modelo guardado en: {ruta_salida}")


if __name__ == "__main__":
    entrenar_y_guardar_modelo()
