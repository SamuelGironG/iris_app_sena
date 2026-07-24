"""
ui.py
-----
Interfaz gráfica en Tkinter para el clasificador de flores Iris.
Captura las 4 medidas, valida los datos y delega la predicción a
'app.model.predecir_especie', mostrando el resultado en pantalla.
"""

import tkinter as tk
from tkinter import messagebox, ttk

from app.model import ModeloNoEncontradoError, predecir_especie

CAMPOS = (
    ("sepal_length", "Largo del sépalo (cm):"),
    ("sepal_width", "Ancho del sépalo (cm):"),
    ("petal_length", "Largo del pétalo (cm):"),
    ("petal_width", "Ancho del pétalo (cm):"),
)


class IrisApp:
    """Ventana principal de la aplicación."""

    def __init__(self, root: tk.Tk):
        self._entradas: dict[str, tk.Entry] = {}

        root.title("Clasificador de flores Iris")
        root.resizable(False, False)

        contenedor = ttk.Frame(root, padding=20)
        contenedor.grid(row=0, column=0)

        ttk.Label(
            contenedor, text="Ingrese las medidas de la flor",
            font=("Segoe UI", 12, "bold")
        ).grid(row=0, column=0, columnspan=2, pady=(0, 15))

        for i, (clave, etiqueta) in enumerate(CAMPOS, start=1):
            ttk.Label(contenedor, text=etiqueta).grid(row=i, column=0, sticky="w", pady=4)
            entrada = ttk.Entry(contenedor, width=15)
            entrada.grid(row=i, column=1, pady=4, padx=(10, 0))
            self._entradas[clave] = entrada

        ttk.Button(
            contenedor, text="Predecir especie", command=self._on_predecir
        ).grid(row=len(CAMPOS) + 1, column=0, columnspan=2, pady=(15, 5))

        self._resultado_var = tk.StringVar(value="")
        ttk.Label(
            contenedor, textvariable=self._resultado_var,
            font=("Segoe UI", 11, "bold"), foreground="#1a6f3c",
        ).grid(row=len(CAMPOS) + 2, column=0, columnspan=2, pady=(5, 0))

    def _leer_valores(self) -> dict:
        """Convierte el texto de cada campo a float, validando el formato."""
        valores = {}
        for clave, etiqueta in CAMPOS:
            texto = self._entradas[clave].get().strip().replace(",", ".")
            try:
                valor = float(texto)
            except ValueError:
                raise ValueError(f"'{etiqueta}' debe ser un número válido.")
            if valor <= 0:
                raise ValueError(f"'{etiqueta}' debe ser un valor positivo.")
            valores[clave] = valor
        return valores

    def _on_predecir(self) -> None:
        try:
            valores = self._leer_valores()
        except ValueError as error:
            messagebox.showerror("Datos inválidos", str(error))
            return

        try:
            resultado = predecir_especie(**valores)
        except ModeloNoEncontradoError as error:
            messagebox.showerror("Modelo no encontrado", str(error))
            return
        except Exception as error:  # noqa: BLE001
            messagebox.showerror("Error al predecir", str(error))
            return

        probs = resultado["probabilidades"]
        detalle = ", ".join(f"{especie}: {p:.0%}" for especie, p in probs.items())
        self._resultado_var.set(f"Especie: {resultado['especie']}\n{detalle}")


def iniciar_aplicacion() -> None:
    """Crea la ventana raíz y arranca el bucle principal de Tkinter."""
    root = tk.Tk()
    IrisApp(root)
    root.mainloop()
