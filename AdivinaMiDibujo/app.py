from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import base64
import io


# ==========================================
# CONFIGURACIÓN
# ==========================================

app = Flask(__name__)

MODELO_PATH = "modelo/adivina_dibujo.keras"

CLASES = [
    "House",
    "Tree",
    "Sun",
    "Umbrella",
    "Bicycle"
]


# ==========================================
# CARGAR MODELO
# ==========================================

print("Cargando modelo...")

modelo = tf.keras.models.load_model(
    MODELO_PATH
)

print("Modelo cargado correctamente.")


# ==========================================
# PÁGINA PRINCIPAL
# ==========================================

@app.route("/")
def inicio():

    return render_template(
        "index.html"
    )


# ==========================================
# PREDICCIÓN
# ==========================================

@app.route(
    "/predict",
    methods=["POST"]
)
def predecir():

    try:

        # ==================================
        # RECIBIR IMAGEN
        # ==================================

        datos = request.json["image"]

        datos = datos.split(",")[1]

        imagen_bytes = base64.b64decode(
            datos
        )

        imagen = Image.open(
            io.BytesIO(imagen_bytes)
        )


        # ==================================
        # ESCALA DE GRISES
        # ==================================

        imagen = imagen.convert("L")

        imagen = np.array(
            imagen
        )


        # ==================================
        # INVERTIR COLORES
        # ==================================

        # Canvas:
        # blanco = 255
        # negro  = 0
        #
        # Dataset:
        # negro  = 0
        # blanco = 255
        #
        # Invertimos la imagen.

        imagen = 255 - imagen


        # ==================================
        # DETECTAR EL DIBUJO
        # ==================================

        mascara = imagen > 20


        if np.any(mascara):

            filas, columnas = np.where(
                mascara
            )

            arriba = filas.min()

            abajo = filas.max()

            izquierda = columnas.min()

            derecha = columnas.max()


            # Recortar dibujo

            imagen = imagen[
                arriba:abajo + 1,
                izquierda:derecha + 1
            ]


        # ==================================
        # CONVERTIR A CUADRADO
        # ==================================

        alto, ancho = imagen.shape

        lado = max(
            alto,
            ancho
        )


        # Crear fondo negro

        cuadrado = np.zeros(
            (lado, lado),
            dtype=np.uint8
        )


        # Centrar dibujo

        offset_y = (
            lado - alto
        ) // 2

        offset_x = (
            lado - ancho
        ) // 2


        cuadrado[
            offset_y:offset_y + alto,
            offset_x:offset_x + ancho
        ] = imagen


        # ==================================
        # REDIMENSIONAR
        # ==================================

        imagen = Image.fromarray(
            cuadrado
        )

        imagen = imagen.resize(
            (28, 28),
            Image.Resampling.LANCZOS
        )


        # ==================================
        # NORMALIZAR
        # ==================================

        imagen = np.array(
            imagen
        )

        imagen = imagen.astype(
            "float32"
        ) / 255.0


        # ==================================
        # PREPARAR PARA CNN
        # ==================================

        imagen = imagen.reshape(
            1,
            28,
            28,
            1
        )


        # ==================================
        # PREDICCIÓN
        # ==================================

        predicciones = modelo.predict(
            imagen,
            verbose=0
        )[0]


        # ==================================
        # TOP 3
        # ==================================

        indices = np.argsort(
            predicciones
        )[::-1][:3]


        resultados = []


        for indice in indices:

            resultados.append({

                "clase":
                    CLASES[indice],

                "confianza":
                    round(
                        float(
                            predicciones[indice]
                        ) * 100,
                        2
                    )

            })


        # ==================================
        # RESPUESTA
        # ==================================

        return jsonify({

            "predicciones":
                resultados

        })


    except Exception as e:

        print(
            "Error:",
            e
        )

        return jsonify({

            "error":
                str(e)

        }), 500


# ==========================================
# SERVIDOR
# ==========================================

if __name__ == "__main__":

    print()
    print("================================")
    print("ADIVINA MI DIBUJO")
    print("================================")
    print(
        "Servidor iniciado:"
    )
    print(
        "http://127.0.0.1:5000"
    )
    print()
    print(
        "Esperando dibujos..."
    )


    app.run(
        debug=True
    )