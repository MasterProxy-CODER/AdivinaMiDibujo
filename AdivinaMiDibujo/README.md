# 🎨 Adivina Mi Dibujo

Sistema de clasificación de dibujos realizado con Inteligencia Artificial utilizando una Red Neuronal Convolucional (CNN).

El sistema permite al usuario dibujar mediante el mouse sobre un lienzo y realiza predicciones automáticamente en tiempo real, mostrando las tres categorías más probables junto con su porcentaje de confianza.

---

## 📌 Descripción del proyecto

Este proyecto fue desarrollado como parte del Proyecto Final Individual de la asignatura de Inteligencia Artificial.

El objetivo es desarrollar un sistema capaz de reconocer dibujos realizados por el usuario y clasificarlos automáticamente entre cinco categorías diferentes.

Las categorías utilizadas son:

- 🏠 House
- 🌳 Tree
- ☀️ Sun
- ☂️ Umbrella
- 🚲 Bicycle

El sistema analiza el dibujo mientras el usuario lo está realizando y actualiza las predicciones periódicamente.

---

## 🧠 Tecnologías utilizadas

- Python 3.12
- TensorFlow / Keras
- NumPy
- Matplotlib
- Scikit-learn
- Flask
- HTML
- CSS
- JavaScript

---

## 📊 Dataset

Para el entrenamiento se utilizó el **Quick, Draw! Dataset de Google**.

Se seleccionaron cinco categorías:

1. House
2. Tree
3. Sun
4. Umbrella
5. Bicycle

Se utilizaron:

- 2.000 imágenes por categoría
- 5 categorías
- 10.000 imágenes en total

Las imágenes fueron convertidas a escala de grises y redimensionadas a:

**28 × 28 píxeles**

---

## 🧠 Arquitectura del modelo

El modelo fue construido utilizando una Red Neuronal Convolucional (CNN) desde cero.

La arquitectura utilizada es:

text Entrada
28 × 28 × 1
     ↓
Conv2D
32 filtros
     ↓
MaxPooling2D
     ↓
Conv2D
64 filtros
     ↓
MaxPooling2D
     ↓
Flatten
     ↓
Dense
128 neuronas
     ↓
Dropout
     ↓
Dense
5 clases

 ## 📦 COMO EJECUTAR LA APLICACION O PROYECTO

El archivo `requirements.txt` contiene las librerías necesarias para ejecutar el proyecto y sus respectivas versiones.

Con el entorno virtual activado, instalar todas las dependencias dentro de la temrinal de vs code en la carpeta del proyecto
ejecutando:

pip install -r requirements.txt