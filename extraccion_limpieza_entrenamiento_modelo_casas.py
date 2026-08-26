# ================================================================
# PROYECTO: Modelo de IA para estimar el precio de una casa
# Dataset: Ames Housing / House Prices desde OpenML
# Modelo: Random Forest Regressor
# Objetivo docente:
#   Que el estudiante NO tenga que pelear con la descarga, limpieza
#   ni entrenamiento del modelo.
#   Solo debe modificar algunos parámetros y observar qué cambia.
# ================================================================

# ------------------------------------------------
# 1. IMPORTAR LIBRERÍAS
# ------------------------------------------------
# pandas: permite trabajar con tablas de datos.
# numpy: permite hacer cálculos numéricos.
# sklearn: contiene herramientas de Machine Learning.
# joblib: permite guardar el modelo entrenado en un archivo .pkl.
# json: permite guardar la lista de sectores en un archivo .json.

import pandas as pd
import numpy as np
import json
import joblib

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ------------------------------------------------
# 2. PARÁMETROS QUE SÍ PUEDEN MODIFICAR LOS ESTUDIANTES
# ------------------------------------------------
# Esta es la zona segura para experimentar.
# Cambiar estos valores permite observar cómo mejora o empeora el modelo.
# No cambien el resto del código hasta entenderlo bien.
# La humanidad ya tiene suficientes errores por tocar cosas sin leer.

PARAMETROS_MODELO = {
    # Cantidad de árboles del bosque.
    # Más árboles puede mejorar el modelo, pero también tarda más.
    "n_estimators": 150,

    # Profundidad máxima de cada árbol.
    # Si es muy alto, el modelo puede memorizar demasiado.
    # Si es muy bajo, el modelo puede quedarse corto.
    "max_depth": 15,

    # Cantidad mínima de casas que debe tener una hoja del árbol.
    # Ayuda a evitar que el modelo aprenda casos demasiado específicos.
    "min_samples_leaf": 2,

    # Semilla para que los resultados sean repetibles.
    "random_state": 42,

    # Usa todos los núcleos disponibles del computador.
    "n_jobs": -1
}

# Porcentaje de datos que se usará para prueba.
# 0.20 significa 20% para prueba y 80% para entrenamiento.
TEST_SIZE = 0.20


# ------------------------------------------------
# 3. DESCARGAR EL DATASET DESDE OPENML
# ------------------------------------------------
# fetch_openml descarga un dataset público.
# Usamos data_id=42165 porque corresponde al dataset House Prices.
# as_frame=True hace que los datos se descarguen como DataFrame de pandas.

print("Descargando dataset desde OpenML...")

dataset = fetch_openml(data_id=42165, as_frame=True)

# El dataset viene separado en:
# - dataset.data: variables de entrada
# - dataset.target: precio de venta
datos = dataset.data.copy()
datos["SalePrice"] = dataset.target

print("Dataset descargado correctamente.")
print("Filas y columnas originales:", datos.shape)


# ------------------------------------------------
# 4. SELECCIONAR SOLO LAS VARIABLES DEL PROYECTO
# ------------------------------------------------
# El proyecto pide estimar el precio usando:
#   1. Sector
#   2. Metros cuadrados
#   3. Años de antigüedad
#
# En el dataset original:
#   Neighborhood = sector o barrio
#   GrLivArea = área habitable en pies cuadrados
#   YearBuilt = año de construcción
#   YrSold = año de venta
#   SalePrice = precio de venta

columnas_necesarias = [
    "Neighborhood",
    "GrLivArea",
    "YearBuilt",
    "YrSold",
    "SalePrice"
]

datos_modelo = datos[columnas_necesarias].copy()

print("\nColumnas seleccionadas:")
print(datos_modelo.head())


# ------------------------------------------------
# 5. LIMPIEZA BÁSICA DE DATOS
# ------------------------------------------------
# Esta limpieza es sencilla y suficiente para el nivel del proyecto.
# Pasos:
#   - Convertir columnas numéricas.
#   - Eliminar filas con datos vacíos.
#   - Crear columnas más fáciles de entender para el usuario.
#   - Eliminar valores imposibles o poco lógicos.

print("\nIniciando limpieza básica...")

# Convertimos columnas numéricas.
# errors="coerce" convierte valores problemáticos en NaN.
# NaN significa dato vacío o no válido.
datos_modelo["GrLivArea"] = pd.to_numeric(datos_modelo["GrLivArea"], errors="coerce")
datos_modelo["YearBuilt"] = pd.to_numeric(datos_modelo["YearBuilt"], errors="coerce")
datos_modelo["YrSold"] = pd.to_numeric(datos_modelo["YrSold"], errors="coerce")
datos_modelo["SalePrice"] = pd.to_numeric(datos_modelo["SalePrice"], errors="coerce")

# Eliminamos filas que tengan algún dato vacío en las columnas importantes.
datos_modelo = datos_modelo.dropna(subset=columnas_necesarias)

# Convertimos el área de pies cuadrados a metros cuadrados.
# 1 pie cuadrado = 0.092903 metros cuadrados.
datos_modelo["metros_cuadrados"] = datos_modelo["GrLivArea"] * 0.092903

# Creamos la antigüedad de la casa.
# Ejemplo:
#   Si se vendió en 2010 y fue construida en 1990,
#   entonces la casa tenía 20 años.
datos_modelo["anios_antiguedad"] = datos_modelo["YrSold"] - datos_modelo["YearBuilt"]

# Renombramos Neighborhood a sector para que el código sea más claro.
datos_modelo = datos_modelo.rename(columns={"Neighborhood": "sector"})

# Nos quedamos solo con las columnas finales del proyecto.
datos_modelo = datos_modelo[
    ["sector", "metros_cuadrados", "anios_antiguedad", "SalePrice"]
].copy()

# Eliminamos datos poco lógicos:
# - casas con área menor o igual a 0
# - casas con antigüedad negativa
# - casas con precio menor o igual a 0
datos_modelo = datos_modelo[
    (datos_modelo["metros_cuadrados"] > 0) &
    (datos_modelo["anios_antiguedad"] >= 0) &
    (datos_modelo["SalePrice"] > 0)
]

print("Limpieza finalizada.")
print("Filas y columnas después de limpiar:", datos_modelo.shape)

print("\nPrimeras filas limpias:")
print(datos_modelo.head())

print("\nSectores disponibles en el dataset:")
print(sorted(datos_modelo["sector"].unique()))


# ------------------------------------------------
# 6. DEFINIR VARIABLES DE ENTRADA X Y VARIABLE OBJETIVO y
# ------------------------------------------------
# X contiene la información que el modelo usará para aprender:
#   - sector
#   - metros_cuadrados
#   - anios_antiguedad
#
# y contiene lo que el modelo debe aprender a predecir:
#   - SalePrice

X = datos_modelo[["sector", "metros_cuadrados", "anios_antiguedad"]]
y = datos_modelo["SalePrice"]

print("\nVariables de entrada X:")
print(X.head())

print("\nVariable objetivo y:")
print(y.head())


# ------------------------------------------------
# 7. DIVIDIR DATOS EN ENTRENAMIENTO Y PRUEBA
# ------------------------------------------------
# Entrenamiento:
#   Datos que el modelo usa para aprender.
#
# Prueba:
#   Datos que el modelo NO vio durante el entrenamiento.
#   Sirven para evaluar si el modelo aprendió o solo memorizó.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=42
)

print("\nCantidad de datos para entrenamiento:", X_train.shape[0])
print("Cantidad de datos para prueba:", X_test.shape[0])


# ------------------------------------------------
# 8. PREPARAR TRANSFORMACIÓN DE VARIABLES
# ------------------------------------------------
# El modelo Random Forest trabaja con números.
# Pero "sector" es texto: por ejemplo "NAmes", "CollgCr", "OldTown".
#
# Para convertir texto a números usamos OneHotEncoder.
# Ejemplo simple:
#   sector = OldTown  -> [0, 1, 0]
#   sector = NAmes    -> [1, 0, 0]
#
# handle_unknown="ignore" evita errores si luego llega un sector no visto.

columnas_categoricas = ["sector"]
columnas_numericas = ["metros_cuadrados", "anios_antiguedad"]

preprocesamiento = ColumnTransformer(
    transformers=[
        ("sector_codificado", OneHotEncoder(handle_unknown="ignore"), columnas_categoricas),
        ("numericas", "passthrough", columnas_numericas)
    ]
)


# ------------------------------------------------
# 9. CREAR EL MODELO RANDOM FOREST
# ------------------------------------------------
# Random Forest es un conjunto de muchos árboles de decisión.
# Cada árbol aprende reglas distintas y luego todos votan/promedian.
#
# Para este caso:
#   - cada árbol propone un precio
#   - el bosque promedia los precios
#   - ese promedio es la predicción final

modelo_random_forest = RandomForestRegressor(**PARAMETROS_MODELO)


# ------------------------------------------------
# 10. CREAR PIPELINE COMPLETO
# ------------------------------------------------
# Pipeline une dos pasos:
#   1. Preprocesar datos
#   2. Entrenar modelo
#
# Esto evita transformar los datos manualmente cada vez.
# También permite guardar todo el proceso en un solo archivo.

modelo = Pipeline(
    steps=[
        ("preprocesamiento", preprocesamiento),
        ("modelo", modelo_random_forest)
    ]
)


# ------------------------------------------------
# 11. ENTRENAR EL MODELO
# ------------------------------------------------
# fit() es donde realmente el modelo aprende.
# El modelo busca patrones entre:
#   sector + metros + antigüedad  -> precio

print("\nEntrenando modelo Random Forest...")

modelo.fit(X_train, y_train)

print("Modelo entrenado correctamente.")


# ------------------------------------------------
# 12. EVALUAR EL MODELO
# ------------------------------------------------
# predict() genera precios estimados para los datos de prueba.
# Luego comparamos esos precios estimados contra los precios reales.

predicciones = modelo.predict(X_test)

mae = mean_absolute_error(y_test, predicciones)
rmse = np.sqrt(mean_squared_error(y_test, predicciones))
r2 = r2_score(y_test, predicciones)

print("\nMÉTRICAS DEL MODELO")
print("-------------------")
print(f"MAE  - Error absoluto medio: ${mae:,.2f}")
print(f"RMSE - Error cuadrático medio raíz: ${rmse:,.2f}")
print(f"R²   - Capacidad explicativa del modelo: {r2:.3f}")

print("\nInterpretación sencilla:")
print(f"En promedio, el modelo se equivoca aproximadamente en ${mae:,.2f}.")
print("Este resultado es educativo, no debe usarse como tasación inmobiliaria real.")


# ------------------------------------------------
# 13. PROBAR UNA PREDICCIÓN MANUAL
# ------------------------------------------------
# Esta prueba simula lo que luego llegará desde Telegram.
# El usuario enviará algo parecido a:
#   'Casa en NAmes, 120 metros cuadrados, 15 años'
#
# Para probar el modelo creamos un DataFrame con esos datos.

ejemplo_casa = pd.DataFrame([
    {
        "sector": "NAmes",
        "metros_cuadrados": 120,
        "anios_antiguedad": 15
    }
])

precio_estimado = modelo.predict(ejemplo_casa)[0]

print("\nPREDICCIÓN DE PRUEBA")
print("--------------------")
print("Datos usados:")
print(ejemplo_casa)
print(f"Precio estimado: ${precio_estimado:,.2f}")


# ------------------------------------------------
# 14. GUARDAR MODELO Y ARCHIVOS NECESARIOS
# ------------------------------------------------
# Guardamos:
#   - modelo_casas.pkl: modelo completo entrenado
#   - sectores_ames.json: lista de sectores válidos
#   - metricas_modelo.json: métricas obtenidas
#
# Estos archivos se usarán después en el bot de Telegram.

joblib.dump(modelo, "modelo_casas.pkl")

sectores = sorted(datos_modelo["sector"].unique().tolist())
with open("sectores_ames.json", "w", encoding="utf-8") as archivo:
    json.dump(sectores, archivo, ensure_ascii=False, indent=4)

metricas = {
    "MAE": mae,
    "RMSE": rmse,
    "R2": r2,
    "filas_limpias": int(datos_modelo.shape[0]),
    "variables_usadas": ["sector", "metros_cuadrados", "anios_antiguedad"],
    "parametros_modelo": PARAMETROS_MODELO
}

with open("metricas_modelo.json", "w", encoding="utf-8") as archivo:
    json.dump(metricas, archivo, ensure_ascii=False, indent=4)

print("\nArchivos generados:")
print("- modelo_casas.pkl")
print("- sectores_ames.json")
print("- metricas_modelo.json")

print("\nEstos archivos deben descargarse desde Colab y colocarse")
print("en la misma carpeta donde estará el bot de Telegram.")


# ------------------------------------------------
# 15. FUNCIÓN FINAL PARA USAR EN EL BOT
# ------------------------------------------------
# Esta función muestra cómo debe consultarse el modelo.
# El bot de Telegram puede llamar a una función igual o parecida.

def estimar_precio_casa(sector, metros_cuadrados, anios_antiguedad):
    """
    Recibe los datos básicos de una casa y devuelve el precio estimado.

    Parámetros:
        sector: texto con el sector del dataset.
        metros_cuadrados: número con el área de la casa.
        anios_antiguedad: número con la edad de la casa.

    Retorna:
        precio estimado en dólares.
    """

    nueva_casa = pd.DataFrame([
        {
            "sector": sector,
            "metros_cuadrados": metros_cuadrados,
            "anios_antiguedad": anios_antiguedad
        }
    ])

    precio = modelo.predict(nueva_casa)[0]
    return precio


# Prueba de la función final.
precio_funcion = estimar_precio_casa(
    sector="NAmes",
    metros_cuadrados=120,
    anios_antiguedad=15
)

print("\nPrueba usando función final:")
print(f"Precio estimado: ${precio_funcion:,.2f}")
