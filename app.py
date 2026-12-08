
#/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/
#FloraIA - Aplicación Web con Streamlit
#/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/

import streamlit as st
import pandas as pd
import joblib
import os

from google import genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


#/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/
#1. Configuración de la aplicación
#/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/

st.set_page_config(
    page_title="FloraIA",
    page_icon="🌸",
    layout="centered"
)

st.title("🌸 FloraIA")
st.subheader("Asistente inteligente para flores Iris")

st.write(
    "Clasifica especies de flores Iris y consulta información mediante inteligencia."
)

#/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/
#2. Cargar el modelo de clasificación
#/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/

modelo = joblib.load("modelo_iris.pkl")

#/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/
#3. Configurar gemini de forma segura
#/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = None

cliente = genai.Client(api_key=api_key) if api_key else None

modelo_llm = "gemini-3.5-flash-lite"

#/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/
#4. Base de conocimiento de FloraIA
#/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/

fragmentos = [
    """ESPECIE: IRIS SETOSA
    La Iris Setosa es una de las tres especies incluidas en el conjunto de datos Iris. Se caracteriza por presentar pétalos pequeños. En el conjunto de datos utilizado por FloraIA, sus medidas permiten diferenciarla
    de las otras especies.""",

    """ESPECIE: IRIS VERSICOLOR
    La Iris Versicolor es una especie incluida en el conjunto de datos Iris. Sus características físicas presentan medidas intermedias en comparación con Setosa y Virginica. Puede presentar similitudes con Virginica.""",

    """ESPECIE: IRIS VIRGINICA
    La Iris Virginica es una de las tres especies del conjunto de datos Iris. Presenta generalmente pétalos y sépalos de mayores dimensiones dentro del conjunto de datos utilizado.""",

    """INFORMACION GENERAL DEL CONJUNTO IRIS
    El conjunto de datos Iris contiene mediciones de tres especies de flores: Setosa, Versicolor y Virginica.

    Cada registro contiene cuatro características:
    longitud del sépalo, ancho del sépalo,
    longitud del pétalo y ancho del pétalo."""
]

vectorizador = TfidfVectorizer()
matriz_tfidf = vectorizador.fit_transform(fragmentos)

#/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/
#5. Función de recuperación RAG
#/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/


def recuperar_informacion(pregunta):
    pregunta = pregunta.lower()

    especies = ["setosa", "versicolor", "virginica"]

    especies_encontradas = [
        especie for especie in especies
        if especie in pregunta
    ]

    # Recuperar información de todas las especies mencionadas
    if especies_encontradas:
        fragmentos_encontrados = []

        for especie in especies_encontradas:
            for fragmento in fragmentos:
                encabezado = fragmento.strip().split("\n")[0].lower()

                if encabezado == f"especie: iris {especie}":
                    fragmentos_encontrados.append(fragmento)

        return "\n\n".join(fragmentos_encontrados)

    # Identificar preguntas sobre información general
    palabras_generales = [
        "variables", "características", "caracteristicas",
        "columnas", "mediciones", "medidas",
        "conjunto", "dataset", "datos",
        "cuatro", "registros"
    ]

    if any(palabra in pregunta for palabra in palabras_generales):
        for fragmento in fragmentos:
            if "INFORMACION GENERAL DEL CONJUNTO IRIS" in fragmento.upper():
                return fragmento

    # Recuperación mediante similitud TF-IDF
    consulta = vectorizador.transform([pregunta])

    similitudes = cosine_similarity(
        consulta, matriz_tfidf
    ).flatten()

    indice = similitudes.argmax()

    return fragmentos[indice]

#/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/
#6. Función de respuesta RAG + Gemini
#/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/

def responder_con_rag(pregunta):

    if cliente is None:
        return "El servicio de Gemini no está configurado. Verifica la API Key."

    contexto = recuperar_informacion(pregunta)

    prompt = f"""
    Eres FloraIA, un asistente especializado en las especies de flores Iris.

    Responde utilizando únicamente la información proporcionada en el contexto.

    Si la información no es suficiente para responder, indícalo claramente y no inventes datos.

    CONTEXTO:
    {contexto}

    PREGUNTA
    {pregunta}

    RESPUESTA:
    """

    respuesta = cliente.models.generate_content(
        model=modelo_llm,
        contents=prompt
    )

    return respuesta.text or "No se pudo generar una respuesta válida."

#/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/
#7. Crear las secciones de la aplicación
#/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/

pestana_clasificador, pestana_chatbot = st.tabs([
    "🌸 Clasificador de flores",
    "💬 ChatBot de flores"
])

#/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/
#8. Clasificador de flores
#/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/

with pestana_clasificador:

    st.header("🌸 Clasificador de una flor")

    st.write("Ingresa las 4 medidas de la flor en centímetros.")

    longitud_sepalo = st.number_input(
        "Longitud del sépalo (cm)",
        min_value=0.0,
        value=5.1,
        step=0.1, 
        format="%.1f"
    )

    ancho_sepalo = st.number_input(
        "Ancho del sépalo (cm)",
        min_value=0.0,
        value=3.5,
        step=0.1,
        format="%.1f"
    )

    longitud_petalo = st.number_input(
        "Longitud del pétalo (cm)",
        min_value=0.0,
        value=1.4,
        step=0.1,
        format="%.1f"
    )

    ancho_petalo = st.number_input(
        "Ancho del pétalo (cm)",
        min_value=0.0,
        value=0.2,
        step=0.1,
        format="%.1f"
    )

    if st.button("Clasificar flor"):

        nueva_flor = pd.DataFrame(
            [[
                longitud_sepalo,
                ancho_sepalo,
                longitud_petalo,
                ancho_petalo
            ]],
            columns=[
                "sepal length (cm)",
                "sepal width (cm)",
                "petal length (cm)",
                "petal width (cm)"
            ]
        )

        prediccion = modelo.predict(nueva_flor)

        st.success(
            f"Especie identificada: {prediccion[0].capitalize()}"
        )

#/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/
#9. ChatBot RAG + Gemini
#/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/

with pestana_chatbot:

    st.header("ChatBot FloraIA")

    st.write(
        "Realiza pregunta sobre Iris Setosa, Iris Versicolor o iris Virginica."
    )

    if "mensajes_floraia" not in st.session_state:
        st.session_state.mensajes_floraia = []

    for mensaje in st.session_state.mensajes_floraia:

        with st.chat_message(mensaje["role"]):
            st.markdown(mensaje["content"])

    pregunta = st.chat_input("Escribe tu pregunta sobre las flores Iris...")

    if pregunta:

        st.session_state.mensajes_floraia.append({
            "role": "user",
            "content": pregunta
        })

        with st.chat_message("user"):
            st.markdown(pregunta)

        with st.chat_message("assistant"):
            with st.spinner("FloraIA está preparando tu respuesta..."):
                respuesta = responder_con_rag(pregunta)
                st.markdown(respuesta)

        st.session_state.mensajes_floraia.append({
            "role": "assistant",
            "content": respuesta
        })


#/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/
#10. Información del proyecto
#/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/*/

st.divider()

st.caption(
    "FloraIA | Proyecto académico de machine Learning, RAG e inteligencia artificial generativa."
)
