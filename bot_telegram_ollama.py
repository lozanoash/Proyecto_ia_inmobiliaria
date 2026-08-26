"""Bot didáctico: Telegram + Ollama/Mistral + Random Forest.

El bot recibe un mensaje libre, usa Mistral local para extraer:
- sector de Ames
- metros cuadrados
- años de antigüedad

Después usa el modelo Random Forest entrenado en Colab para predecir el precio.
"""

import getpass
import json
import time
from pathlib import Path

import joblib
import pandas as pd
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "mistral"
MODEL_PATH = Path("modelo_casas.pkl")
SECTORS_PATH = Path("sectores_ames.json")


def cargar_recursos():
    """Carga el modelo entrenado y la lista de sectores."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "No encuentro modelo_casas.pkl. Descárgalo desde Colab y colócalo junto a este script."
        )
    if not SECTORS_PATH.exists():
        raise FileNotFoundError(
            "No encuentro sectores_ames.json. Descárgalo desde Colab y colócalo junto a este script."
        )

    modelo = joblib.load(MODEL_PATH)
    with SECTORS_PATH.open("r", encoding="utf-8") as archivo:
        sectores = json.load(archivo)
    return modelo, sectores


def verificar_ollama():
    """Comprueba que Ollama esté levantado en localhost."""
    try:
        respuesta = requests.get("http://localhost:11434/api/tags", timeout=5)
        respuesta.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            "No puedo conectarme con Ollama. Abre Ollama y ejecuta 'ollama pull mistral'."
        ) from exc


def extraer_datos_con_mistral(mensaje: str, sectores: dict) -> dict:
    """Convierte un mensaje libre en datos estructurados usando Mistral local."""
    catalogo = "\n".join(f"- {sector}" for sector in sectores)

    prompt = f"""
Eres un extractor de datos para un sistema educativo de valoración de viviendas de Ames, Iowa.

A partir del mensaje del usuario, identifica exactamente tres datos:
1. sector: devuelve SOLO uno de los códigos permitidos.
2. metros: área habitable en metros cuadrados.
3. anios: antigüedad de la vivienda en años.

Sectores permitidos:
{catalogo}

Reglas:
- Si el usuario escribe el nombre completo del sector, conviértelo a su código.
- Ejemplo: "Old Town" -> "OldTown" y "North Ames" -> "NAmes".
- No inventes datos.
- Si un dato no aparece, usa null.
- Devuelve únicamente JSON válido con esta forma:
  {{"sector": "OldTown", "metros": 120.0, "anios": 25}}

Mensaje del usuario:
{mensaje}
"""

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "format": "json",
        "stream": False,
        "options": {"temperature": 0},
    }

    try:
        respuesta = requests.post(OLLAMA_URL, json=payload, timeout=120)
        respuesta.raise_for_status()
        contenido = respuesta.json()["message"]["content"]
        datos = json.loads(contenido)
    except (requests.RequestException, KeyError, json.JSONDecodeError) as exc:
        raise RuntimeError("Mistral no pudo interpretar el mensaje correctamente.") from exc

    return datos


def validar_datos(datos: dict, sectores: dict):
    """Valida que Mistral haya extraído datos suficientes y coherentes."""
    sector = datos.get("sector")
    metros = datos.get("metros")
    anios = datos.get("anios")

    if sector not in sectores:
        return None

    try:
        metros = float(metros)
        anios = float(anios)
    except (TypeError, ValueError):
        return None

    if metros <= 0 or anios < 0 or anios > 200:
        return None

    return {
        "sector": sector,
        "metros_cuadrados": metros,
        "anios_antiguedad": anios,
    }


def predecir_precio(modelo, datos_modelo: dict) -> float:
    """Usa el pipeline entrenado para calcular el precio estimado."""
    entrada = pd.DataFrame([datos_modelo])
    return float(modelo.predict(entrada)[0])


def enviar_mensaje(token: str, chat_id: int, texto: str):
    """Envía un mensaje de texto al chat de Telegram."""
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    respuesta = requests.post(url, json={"chat_id": chat_id, "text": texto}, timeout=30)
    respuesta.raise_for_status()


def obtener_actualizaciones(token: str, offset=None):
    """Recibe mensajes nuevos usando long polling."""
    url = f"https://api.telegram.org/bot{token}/getUpdates"
    parametros = {"timeout": 30, "allowed_updates": json.dumps(["message"])}
    if offset is not None:
        parametros["offset"] = offset

    respuesta = requests.get(url, params=parametros, timeout=40)
    respuesta.raise_for_status()
    datos = respuesta.json()
    if not datos.get("ok"):
        raise RuntimeError(datos.get("description", "Telegram devolvió un error."))
    return datos.get("result", [])


def procesar_mensaje(modelo, sectores, texto: str) -> str:
    """Pipeline completo: texto -> Mistral -> Random Forest -> precio."""
    datos = extraer_datos_con_mistral(texto, sectores)
    datos_modelo = validar_datos(datos, sectores)

    if datos_modelo is None:
        return "Faltan datos. Escribe sector, metros cuadrados y años de antigüedad."

    precio = predecir_precio(modelo, datos_modelo)
    return f"${precio:,.0f}"


def main():
    print("Cargando modelo...")
    modelo, sectores = cargar_recursos()

    print("Verificando Ollama...")
    verificar_ollama()

    # El token NO debe escribirse dentro del código ni subirse a GitHub.
    token = getpass.getpass("Pega el token de tu bot de Telegram: ").strip()
    if not token:
        raise ValueError("El token no puede estar vacío.")

    print("Bot iniciado. Envía un mensaje desde Telegram. Ctrl+C para detenerlo.")
    offset = None

    try:
        while True:
            try:
                actualizaciones = obtener_actualizaciones(token, offset)

                for actualizacion in actualizaciones:
                    offset = actualizacion["update_id"] + 1
                    mensaje = actualizacion.get("message")
                    if not mensaje or "text" not in mensaje:
                        continue

                    chat_id = mensaje["chat"]["id"]
                    texto = mensaje["text"]
                    print(f"Mensaje recibido: {texto}")

                    try:
                        respuesta = procesar_mensaje(modelo, sectores, texto)
                    except Exception as exc:
                        print(f"Error procesando mensaje: {exc}")
                        respuesta = "No pude procesar el mensaje. Intenta nuevamente."

                    enviar_mensaje(token, chat_id, respuesta)

            except requests.RequestException as exc:
                print(f"Problema de conexión: {exc}. Reintentando...")
                time.sleep(3)

    except KeyboardInterrupt:
        print("\nBot detenido.")


if __name__ == "__main__":
    main()
