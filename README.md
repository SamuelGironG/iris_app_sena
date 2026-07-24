# Iris App

Aplicación de escritorio en **Python + Tkinter** que clasifica una flor
Iris (setosa, versicolor o virginica) a partir de sus cuatro medidas:
largo y ancho del sépalo, largo y ancho del pétalo, usando un modelo de
red neuronal (Keras/TensorFlow) previamente entrenado.

## Estructura del proyecto

```
iris_app/
├── app/
│   ├── __init__.py     # Hace que 'app' sea un módulo Python
│   ├── model.py         # Lógica: carga el .h5 y hace predicciones
│   └── ui.py             # Interfaz gráfica con Tkinter
├── models/
│   └── modelo_iris.h5    # Modelo entrenado (de la Actividad 1)
├── main.py                # Punto de entrada de la aplicación
├── requirements.txt       # Lista de dependencias
└── README.md               # Este archivo
```

## Requisitos

- Python 3.10 o superior.
- Tkinter (incluido en la instalación estándar de Python en Windows y
  macOS; en Linux instala `python3-tk` si no está presente:
  `sudo apt install python3-tk`).

## Instalación

```bash
# 1. Crear y activar un entorno virtual (recomendado)
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux/macOS

# 2. Instalar dependencias
pip install -r requirements.txt
```

## Sobre el modelo (`models/modelo_iris.h5`)

Este proyecto ya incluye un `modelo_iris.h5` funcional (red neuronal
densa entrenada con el dataset Iris de scikit-learn) para que la app
corra de inmediato.

**Si ya tienes tu propio modelo de la Actividad 1:** reemplaza
`models/modelo_iris.h5` por el tuyo. Debe cumplir dos condiciones para
ser compatible con `app/model.py` tal como está:

1. Recibir como entrada un vector de 4 valores en el orden
   `[largo_sepalo, ancho_sepalo, largo_petalo, ancho_petalo]`.
2. Devolver una salida de 3 valores (softmax) correspondientes a
   `["setosa", "versicolor", "virginica"]`, en ese orden.

Si tu modelo espera los datos escalados (por ejemplo con
`StandardScaler`), avísame para adaptar `app/model.py` y aplicar el
mismo escalado antes de predecir.

## Ejecutar la aplicación

```bash
python main.py
```

Se abrirá una ventana donde puedes ingresar las cuatro medidas (en cm)
y pulsar **"Predecir especie"** para ver el resultado junto con las
probabilidades por clase.

## Arquitectura y buenas prácticas

- **Alta cohesión:** `app/model.py` solo se ocupa de cargar el modelo
  y predecir; `app/ui.py` solo se ocupa de la interfaz.
- **Bajo acoplamiento:** `ui.py` nunca importa TensorFlow ni conoce
  detalles del modelo; solo llama a `predecir_especie(...)` y recibe un
  diccionario simple con el resultado.
- **Carga perezosa (lazy loading):** el modelo `.h5` se carga una sola
  vez, la primera vez que se necesita, no en cada predicción.
- **Manejo explícito de errores:** si falta el archivo `.h5`, se lanza
  `ModeloNoEncontradoError` con un mensaje claro en vez de un error
  genérico de TensorFlow.
- **Validación de entradas:** `ui.py` valida que los 4 campos sean
  numéricos y positivos antes de invocar al modelo.
