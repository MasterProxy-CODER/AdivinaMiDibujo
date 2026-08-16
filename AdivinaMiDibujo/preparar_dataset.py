import os
import gc
import requests
import numpy as np

# ==========================================
# CONFIGURACIÓN
# ==========================================

CATEGORIAS = [
    "house",
    "tree",
    "sun",
    "umbrella",
    "bicycle"
]

DIBUJOS_POR_CATEGORIA = 2000

CARPETA_RAW = "raw_dataset"
CARPETA_FINAL = "dataset"

os.makedirs(CARPETA_RAW, exist_ok=True)
os.makedirs(CARPETA_FINAL, exist_ok=True)


# ==========================================
# DESCARGAR UNA CATEGORÍA
# ==========================================

def descargar_categoria(categoria):

    url = (
        "https://storage.googleapis.com/quickdraw_dataset/"
        f"full/numpy_bitmap/{categoria}.npy"
    )

    archivo = os.path.join(
        CARPETA_RAW,
        f"{categoria}.npy"
    )

    if os.path.exists(archivo):

        print(f"{categoria}: ya descargado.")

        return archivo

    print(f"\nDescargando {categoria}...")

    respuesta = requests.get(
        url,
        stream=True
    )

    if respuesta.status_code != 200:

        raise Exception(
            f"No se pudo descargar {categoria}. "
            f"Código: {respuesta.status_code}"
        )

    with open(archivo, "wb") as f:

        for bloque in respuesta.iter_content(
            chunk_size=1024 * 1024
        ):

            if bloque:
                f.write(bloque)

    print(
        f"{categoria}: descarga terminada."
    )

    return archivo


# ==========================================
# PROCESAR CATEGORÍAS
# ==========================================

imagenes = []
etiquetas = []

for indice, categoria in enumerate(CATEGORIAS):

    print("\n================================")
    print(f"Categoría: {categoria}")
    print("================================")

    archivo = descargar_categoria(
        categoria
    )

    print("Cargando dibujos...")

    datos = np.load(
        archivo,
        mmap_mode="r"
    )

    cantidad = min(
        DIBUJOS_POR_CATEGORIA,
        len(datos)
    )

    print(
        f"Seleccionando {cantidad} dibujos..."
    )

    seleccion = np.array(
        datos[:cantidad],
        dtype=np.uint8
    )

    # Guardar imágenes en memoria
    imagenes.append(
        seleccion
    )

    # Crear etiquetas
    etiquetas.append(
        np.full(
            cantidad,
            indice,
            dtype=np.uint8
        )
    )

    print(
        f"✓ {categoria} procesado."
    )

    # ======================================
    # CERRAR EL ARCHIVO
    # ======================================

    del datos

    gc.collect()

    # ======================================
    # BORRAR ARCHIVO ORIGINAL
    # ======================================

    print(
        f"Eliminando archivo original de {categoria}..."
    )

    try:

        os.remove(archivo)

        print(
            "Espacio liberado."
        )

    except PermissionError:

        print(
            "No se pudo eliminar todavía el "
            "archivo original."
        )

        print(
            "Puedes eliminarlo manualmente "
            "después de cerrar el programa."
        )


# ==========================================
# UNIR DATASET
# ==========================================

print("\n================================")
print("UNIENDO DATASET")
print("================================")

X = np.concatenate(
    imagenes,
    axis=0
)

y = np.concatenate(
    etiquetas,
    axis=0
)

print(
    f"Imágenes totales: {len(X)}"
)

print(
    f"Tamaño de imágenes: {X.shape}"
)

print(
    f"Tamaño de etiquetas: {y.shape}"
)


# ==========================================
# MEZCLAR DATASET
# ==========================================

print("\nMezclando datos...")

rng = np.random.default_rng(
    seed=42
)

indices = rng.permutation(
    len(X)
)

X = X[indices]

y = y[indices]


# ==========================================
# GUARDAR DATASET
# ==========================================

archivo_final = os.path.join(
    CARPETA_FINAL,
    "quickdraw_5categorias.npz"
)

print(
    "\nGuardando dataset comprimido..."
)

np.savez_compressed(
    archivo_final,
    X=X,
    y=y
)


# ==========================================
# RESULTADO
# ==========================================

print("\n================================")
print("DATASET COMPLETADO")
print("================================")

print(
    f"Archivo creado: {archivo_final}"
)

print(
    f"Total de imágenes: {len(X)}"
)

print(
    "\nCategorías:"
)

for indice, categoria in enumerate(
    CATEGORIAS
):

    cantidad = np.sum(
        y == indice
    )

    print(
        f"  {indice}: {categoria} → {cantidad}"
    )

print(
    "\nPuedes cerrar el programa."
)