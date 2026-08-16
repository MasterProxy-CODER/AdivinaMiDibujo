import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# CARGAR DATASET
# ==========================================

print("Cargando dataset...")

datos = np.load(
    "dataset/quickdraw_5categorias.npz"
)

X = datos["X"]
y = datos["y"]


# ==========================================
# CATEGORÍAS
# ==========================================

clases = [
    "House",
    "Tree",
    "Sun",
    "Umbrella",
    "Bicycle"
]


# ==========================================
# INFORMACIÓN DEL DATASET
# ==========================================

print()
print("================================")
print("INFORMACIÓN DEL DATASET")
print("================================")

print(
    "Forma original de X:",
    X.shape
)

print(
    "Forma de y:",
    y.shape
)

print(
    "Valores mínimos:",
    X.min()
)

print(
    "Valores máximos:",
    X.max()
)

print()


# ==========================================
# MOSTRAR EJEMPLOS
# ==========================================

fig, axes = plt.subplots(
    1,
    5,
    figsize=(15, 4)
)


for clase in range(5):

    # Buscar imágenes de esta categoría

    indices = np.where(
        y == clase
    )[0]


    # Primera imagen encontrada

    indice = indices[0]

    imagen = X[indice]


    # ======================================
    # CONVERTIR 784 → 28 × 28
    # ======================================

    imagen = imagen.reshape(
        28,
        28
    )


    # Mostrar

    axes[clase].imshow(
        imagen,
        cmap="gray"
    )

    axes[clase].set_title(
        clases[clase]
    )

    axes[clase].axis(
        "off"
    )


plt.tight_layout()

plt.show()


print(
    "Puedes cerrar la ventana para terminar."
)