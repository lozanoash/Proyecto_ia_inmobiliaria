# Proyecto Integrador: IA Inmobiliaria con Random Forest, Ollama y Telegram

Sistema automatizado de Machine Learning e Inteligencia Artificial conversacional que permite estimar el precio de viviendas a partir de mensajes de texto libres enviados por Telegram, utilizando un modelo predictivo entrenado con datos reales y un modelo de lenguaje local.

---

##  Objetivo del Proyecto
Construir una arquitectura completa de extremo a extremo que demuestre cómo se conectan los datos abiertos, un algoritmo de Machine Learning tradicional (Random Forest), un modelo de lenguaje local (Mistral + Ollama) y una interfaz de mensajería (Telegram) para resolver una tarea de regresión aplicada.

---

##  Arquitectura del Sistema
El flujo de procesamiento de los mensajes sigue esta secuencia exacta:
1. **Telegram:** Recibe el mensaje de texto libre del usuario mediante *long polling*.
2. **Ollama + Mistral:** Interpreta el texto localmente y extrae de forma estructurada tres variables clave: sector, metros cuadrados y años de antigüedad.
3. **Validación (Python):** Comprueba que los datos extraídos sean coherentes y pertenezcan al catálogo permitido[cite: 2].
4. **Random Forest:** Recibe los datos limpios a través de un pipeline preprocesado y predice el precio estimado.
5. **Telegram:** Devuelve únicamente el precio estimado de vuelta al usuario[cite: 1].

---

##  Contenido del Repositorio
* `bot_telegram_ollama.py`: Script principal que gestiona el bot de Telegram, la API de Ollama y las predicciones del modelo[cite: 1].
* `extraccion_limpieza_entrenamiento_modelo_casas.py`: Script encargado de descargar el dataset de OpenML, realizar la limpieza, calcular metros cuadrados y antigüedad, y entrenar el modelo[cite: 1, 3].
* `modelo_casas.pkl`: Archivo binario con el pipeline de Machine Learning entrenado (`RandomForestRegressor` + `ColumnTransformer`)[cite: 1].
* `sectores_ames.json`: Catálogo con los sectores válidos del dataset de Ames, Iowa[cite: 1].
* `requirements_local.txt`: Lista de dependencias y librerías necesarias para la ejecución local[cite: 1].

---

##  Instrucciones Básicas de Ejecución

### 1. Prerrequisitos
* Tener Python instalado.
* Tener [Ollama](https://ollama.com/) instalado en Windows y el modelo Mistral descargado[cite: 1]:
  ```bash
  ollama pull mistral

  2. Configuración del Entorno Virtual
Abre una terminal en la carpeta del proyecto y ejecuta los siguientes comandos:

Bash
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements_local.txt
3. Ejecución del Entrenamiento (Opcional si ya cuentas con el .pkl)
Si deseas reentrenar o generar los archivos locales desde cero:

Bash
python extraccion_limpieza_entrenamiento_modelo_casas.py
4. Ejecución del Bot de Telegram
Arranca el bot ejecutando el script principal[cite: 1]:

Bash
python bot_telegram_ollama.py
La terminal te solicitará ingresar de forma segura el Token provisto por @BotFather[cite: 1].

 Ejemplo de Mensaje Válido
Envía el siguiente comando de prueba en el chat de tu bot en Telegram[cite: 1]:

"Tengo una casa en Old Town de 120 metros cuadrados y 25 años"

Respuesta esperada del bot:

$173,661 (o el precio calculado por tu modelo)

[cite: 1]

 Advertencia Académica
El resultado generado por este sistema es una estimación educativa basada en datos históricos de viviendas en Ames, Iowa (OpenML ID 42165). No representa una tasación profesional ni precios actuales del mercado inmobiliario en Ecuador.

[cite: 1]


---

### Siguiente paso recomendado:
Para cumplir a cabalidad con la rúbrica de entrega que pide el archivo `requirements_local.txt` en el repositorio[cite: 1], recuerda generarlo rápidamente en tu terminal con este comando antes de subir tus archivos a GitHub:

```bash
pip freeze > requirements_local.txt