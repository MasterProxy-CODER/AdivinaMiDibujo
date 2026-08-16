import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns


# ==========================================
# CONFIGURACIÓN
# ==========================================

ARCHIVO_DATASET = "dataset/quickdraw_5categorias.npz"

CARPETA_MODELO = "modelo"
CARPETA_RESULTADOS = "resultados"

NOMBRES_CLASES = [
    "House",
    "Tree",
    "Sun",
    "Umbrella",
    "Bicycle"
]

IMG_SIZE = 28
NUM_CLASES = 5

EPOCHS = 15
BATCH_SIZE = 64


# ==========================================
# CREAR CARPETAS
# ==========================================

os.makedirs(
    CARPETA_MODELO,
    exist_ok=True
)

os.makedirs(
    CARPETA_RESULTADOS,
    exist_ok=True
)


# ==========================================
# CARGAR DATASET
# ==========================================

print("\n================================")
print("CARGANDO DATASET")
print("================================")

datos = np.load(
    ARCHIVO_DATASET
)

X = datos["X"]
y = datos["y"]

print(
    f"Imágenes: {X.shape}"
)

print(
    f"Etiquetas: {y.shape}"
)


# ==========================================
# NORMALIZAR IMÁGENES
# ==========================================

X = X.astype(
    "float32"
) / 255.0


# ==========================================
# AGREGAR CANAL DE COLOR
# ==========================================

X = X.reshape(
    -1,
    IMG_SIZE,
    IMG_SIZE,
    1
)

print(
    f"Nuevo tamaño: {X.shape}"
)


# ==========================================
# DIVISIÓN DEL DATASET
# ==========================================

print("\n================================")
print("DIVIDIENDO DATASET")
print("================================")

# 70% entrenamiento
# 30% temporal

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# 15% validación
# 15% prueba

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print(
    f"Entrenamiento: {len(X_train)}"
)

print(
    f"Validación: {len(X_val)}"
)

print(
    f"Prueba: {len(X_test)}"
)


# ==========================================
# CREAR CNN
# ==========================================

print("\n================================")
print("CREANDO CNN")
print("================================")

modelo = tf.keras.Sequential([

    tf.keras.layers.Input(
        shape=(28, 28, 1)
    ),

    tf.keras.layers.Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(
        (2, 2)
    ),

    tf.keras.layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(
        (2, 2)
    ),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(
        128,
        activation="relu"
    ),

    tf.keras.layers.Dropout(
        0.3
    ),

    tf.keras.layers.Dense(
        NUM_CLASES,
        activation="softmax"
    )
])


# ==========================================
# COMPILAR
# ==========================================

modelo.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=[
        "accuracy"
    ]
)


# ==========================================
# MOSTRAR MODELO
# ==========================================

modelo.summary()


# ==========================================
# ENTRENAMIENTO
# ==========================================

print("\n================================")
print("INICIANDO ENTRENAMIENTO")
print("================================")

historial = modelo.fit(

    X_train,
    y_train,

    validation_data=(
        X_val,
        y_val
    ),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    verbose=1
)


# ==========================================
# EVALUACIÓN
# ==========================================

print("\n================================")
print("EVALUANDO MODELO")
print("================================")

loss, accuracy = modelo.evaluate(
    X_test,
    y_test,
    verbose=1
)

print(
    f"\nAccuracy de prueba: "
    f"{accuracy * 100:.2f}%"
)


# ==========================================
# GUARDAR MODELO
# ==========================================

ruta_modelo = os.path.join(
    CARPETA_MODELO,
    "adivina_dibujo.keras"
)

modelo.save(
    ruta_modelo
)

print(
    f"\nModelo guardado en:"
    f"\n{ruta_modelo}"
)


# ==========================================
# GRÁFICA DE ACCURACY
# ==========================================

plt.figure()

plt.plot(
    historial.history["accuracy"],
    label="Entrenamiento"
)

plt.plot(
    historial.history["val_accuracy"],
    label="Validación"
)

plt.title(
    "Accuracy durante el entrenamiento"
)

plt.xlabel(
    "Época"
)

plt.ylabel(
    "Accuracy"
)

plt.legend()

plt.savefig(
    os.path.join(
        CARPETA_RESULTADOS,
        "accuracy.png"
    )
)

plt.close()


# ==========================================
# MATRIZ DE CONFUSIÓN
# ==========================================

print("\n================================")
print("MATRIZ DE CONFUSIÓN")
print("================================")

predicciones = modelo.predict(
    X_test
)

y_pred = np.argmax(
    predicciones,
    axis=1
)

matriz = confusion_matrix(
    y_test,
    y_pred
)

plt.figure(
    figsize=(8, 6)
)

sns.heatmap(
    matriz,
    annot=True,
    fmt="d",
    xticklabels=NOMBRES_CLASES,
    yticklabels=NOMBRES_CLASES
)

plt.xlabel(
    "Predicción"
)

plt.ylabel(
    "Real"
)

plt.title(
    "Matriz de Confusión"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        CARPETA_RESULTADOS,
        "matriz_confusion.png"
    )
)

plt.close()


# ==========================================
# REPORTE
# ==========================================

reporte = classification_report(
    y_test,
    y_pred,
    target_names=NOMBRES_CLASES
)

print("\n================================")
print("REPORTE DE CLASIFICACIÓN")
print("================================")

print(
    reporte
)

with open(
    os.path.join(
        CARPETA_RESULTADOS,
        "reporte.txt"
    ),
    "w",
    encoding="utf-8"
) as archivo:

    archivo.write(
        reporte
    )

print(
    "\n================================"
)

print(
    "ENTRENAMIENTO FINALIZADO"
)

print(
    "================================"
)