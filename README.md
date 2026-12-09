# 🌸 FloraIA – Clasificación Inteligente de Especies Iris

# 1. Descripción del proyecto: 
FloraIA es una aplicación web académica de inteligencia artificial que permite clasificar flores del conjunto de datos Iris y consultar información sobre sus especies mediante un chatbot basado en Retrieval-Augmented Generation (RAG) y Google Gemini.
El proyecto integra dos componentes principales:
-	Clasificador de especies: utiliza un modelo de Machine Learning supervisado Random Forest para identificar Iris Setosa, Iris Versicolor e Iris Virginica a partir de cuatro características físicas.
-	Chatbot inteligente: utiliza una arquitectura RAG para recuperar información relevante y generar respuestas mediante un modelo de lenguaje de Google Gemini.

La aplicación fue desarrollada con Python y Streamlit, y publicada en Streamlit Community Cloud.

# 2. Objetivos

## Objetivo general:

Desarrollar una aplicación web que integre técnicas de Machine Learning y Generación Aumentada por Recuperación (RAG) para clasificar especies de flores Iris y proporcionar información contextual mediante inteligencia artificial generativa.

## Objetivos específicos:

-	Preparar y depurar el conjunto de datos Iris.
-	Entrenar y evaluar un modelo de clasificación Random Forest.
-	Implementar un sistema de recuperación de información mediante TF-IDF.
-	Integrar Google Gemini para generar respuestas basadas en el contexto recuperado.
-	Desarrollar una interfaz web con Streamlit.
-	Publicar la aplicación y el código fuente en plataformas de acceso público.

# 3. Tecnologías utilizadas

- Python: lenguaje principal de programación.

- Google Colab: entorno de desarrollo y experimentación.

- Pandas: manipulación y limpieza de datos.

- Scikit-learn: preparación de datos, vectorización y aprendizaje automático.

- Random Forest: algoritmo de clasificación.

- TF-IDF y similitud del coseno: recuperación de información para el sistema RAG.

- Google Gemini: generación de respuestas en lenguaje natural.

- Streamlit: desarrollo de la interfaz web.

- Joblib: almacenamiento y carga del modelo entrenado.

- GitHub: almacenamiento y publicación del código fuente.

# 4. Conjunto de datos

Se utilizó el conjunto de datos Iris, compuesto originalmente por 150 registros y tres especies:

-	Iris Setosa.
-	Iris Versicolor.
-	Iris Virginica.
  
Se utilizaron cuatro variables predictoras:

|Variable	         | Descripción
-------------------|--------------------
|sepal length (cm)	|Longitud del sépalo
|sepal width (cm)	  |Ancho del sépalo
|petal length (cm)	|Longitud del pétalo
|petal width (cm)	  |Ancho del pétalo


## Depuración de datos
Durante el preprocesamiento se revisaron los registros duplicados y los valores faltantes.

Después de eliminar un registro duplicado, se obtuvo un conjunto depurado de 149 registros. El resultado se almacenó en iris_limpio.csv.

# 5. Modelo de Machine Learning
Se implementó un modelo de clasificación supervisada utilizando Random Forest Classifier.

## Configuración
-	Algoritmo: Random Forest.
-	Número de árboles: 100.
-	Estado aleatorio: 42.
-	División de datos: 80 % entrenamiento (Train) y 20 % prueba (Test).
-	División estratificada por especie.
  
## Resultados de evaluación

El modelo obtuvo una exactitud (Accuracy) de 93,33 % sobre el conjunto de prueba.


## Matriz de confusión:

| Especie real | Setosa | Versicolor | Virginica |
| :--- | :---: | :---: | :---: |
| **Setosa** | 10 | 0 | 0 |
| **Versicolor** | 0 | 9 | 1 |
| **Virginica** | 0 | 1 | 9 |

El modelo presentó una clasificación correcta de las 10 muestras Setosa, 9 de las 10 muestras Versicolor y 9 de las 10 muestras Virginica. El modelo entrenado se almacena en modelo_iris.pkl.

# 6. Arquitectura del sistema RAG + Gemini
El chatbot FloraIA utiliza Retrieval-Augmented Generation (RAG), una arquitectura que permite recuperar información de una fuente de conocimiento antes de generar una respuesta mediante un modelo de lenguaje.

## El funcionamiento se desarrolla mediante las siguientes etapas:
1.	Consulta del usuario: el usuario formula una pregunta en lenguaje natural.
2.	Recuperación de información: el sistema identifica fragmentos relevantes de la base de conocimiento mediante TF-IDF y similitud del coseno.
3.	Construcción del contexto: se selecciona la información recuperada para contextualizar la consulta.
4.	Generación de respuesta: Google Gemini utiliza el contexto proporcionado para elaborar una respuesta.
5.	Presentación: la respuesta se muestra en la interfaz de FloraIA.

El sistema también contempla respuestas de insuficiencia de información cuando el contexto recuperado no permite responder una pregunta.

## Modelo generativo

Se utilizó gemini-3.5-flash-lite mediante la biblioteca google-genai.

La API Key se gestiona mediante secretos de la Plataforma, no se almacena directamente en el código fuente.

## Flujo general del sistema

```text
Usuario
   |
   v
Interfaz Streamlit
   |
   +----> Clasificador Random Forest
   |             |
   |             v
   |       Especie predicha
   |
   +----> Recuperación TF-IDF
                 |
                 v
          Contexto relevante
                 |
                 v
            Google Gemini
                 |
                 v
         Respuesta al usuario
```
         
# 7. Aplicación web FloraIA
La aplicación dispone de dos funcionalidades principales:

## Clasificador de flores

Permite ingresar las cuatro medidas de una flor y obtener una predicción de su especie mediante el modelo Random Forest entrenado.

## Chatbot inteligente

Permite realizar preguntas sobre las características de las especies Iris. El sistema recupera información de su base de conocimiento y utiliza Gemini para generar respuestas contextualizadas.

# 8. Estructura del repositorio
```text
FloraIA/
│
├── app.py
├── modelo_iris.pkl
├── iris_limpio.csv
├── informacion_flores.txt
├── requirements.txt
├── README.md
│
└── .devcontainer/
```

La API Key de Gemini se gestiona mediante secretos de la plataforma de alojamiento y variables de entorno. No se incluye directamente en el código fuente ni se publica en el repositorio.

# 9. Instalación y ejecución local

## Requisitos previos
-	Python 3.12.
-	Git.
-	Una API Key de Google Gemini.
  
## Clonar el repositorio
git clone https://github.com/sanyury-byte/FloraIA.git
cd FloraIA

## Instalar dependencias

pip install -r requirements.txt

## Configurar la API Key

Para ejecutar localmente, se configura la variable de entorno GEMINI_API_KEY y se utiliza el mecanismo de secretos de Streamlit. No se publica la clave en GitHub.

## Ejecutar la aplicación

streamlit run app.py

La aplicación estará disponible normalmente en http://localhost:8501

# 10. Despliegue
FloraIA se encuentra desplegada en Streamlit Community Cloud y conectada al repositorio público de GitHub.

El despliegue utiliza:

-	Aplicación web: https://floraia.streamlit.app
-	Repositorio: sanyury-byte/FloraIA.
-	Rama: main.
-	Archivo principal: app.py.
-	Versión de Python configurada: 3.12.
-	API Key: configurada mediante Streamlit Secrets.

# 11. Pruebas funcionales
Se realizaron pruebas para verificar los dos componentes principales.

## Clasificador
Se ingresaron medidas correspondientes a una muestra de Iris Setosa y el modelo identificó correctamente la especie.

## Chatbot
Se realizaron consultas sobre Iris Setosa, Iris Versicolor e Iris Virginica.

También se probó una pregunta sobre propiedades medicinales de Iris Virginica. El sistema indicó que no contaba con información suficiente en el contexto para responder.

Estas pruebas permitieron verificar el funcionamiento de la recuperación de información y la generación de respuestas.

# 12. Resultados y conclusiones
FloraIA integra exitosamente un modelo de clasificación supervisada con un sistema de recuperación de información y generación de respuestas.

El modelo Random Forest obtuvo una exactitud del 93,33 % en los datos de prueba, mientras que el chatbot permitió consultar información sobre las especies Iris utilizando una fuente de conocimiento contextual.

El desarrollo permitió aplicar conceptos de preparación de datos, Machine Learning, procesamiento de texto, inteligencia artificial generativa, integración de servicios y despliegue de aplicaciones web.

# 13. Enlaces del proyecto
-	Repositorio GitHub: https://github.com/sanyury-byte/FloraIA
-	Aplicación web: https://floraia.streamlit.app

# 14. Autoría
Proyecto académico desarrollado como parte del proceso de formación en Ingeniería de Sistemas.
