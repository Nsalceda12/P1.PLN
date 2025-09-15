import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.stem import SnowballStemmer  
from nltk.tokenize import word_tokenize, ToktokTokenizer  
from collections import Counter
import string

# DESCARGAS
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

class Preprocesa:
    def __init__(self):
        self.text = ''
        self.stemmer = SnowballStemmer('spanish')
        self.toktok = ToktokTokenizer()  

    def remove_punctuation(self, text):
        # Definir todos los signos de puntuación y caracteres especiales
        forbidden = {
            "?", "¿", "¡", "!", "'", '"', "‘", "’", "“", "”", "<", ">", "(", ")",
            ".", ",", ":", ";", "-", "&", "@", "/", "N/A", "#", "$", "´", "`", "“", "”",
            "“", "”", "‘", "’", "” ", "“", "«", "»", "—", "–", "…", "•"
        }

        # Combinar los signos de puntuación de Python con los caracteres prohibidos
        all_punctuation = set(string.punctuation).union(forbidden)

        # Eliminar todos los signos de puntuación y caracteres especiales
        punctuationfree = "".join([char for char in text if char not in all_punctuation])

        # Reemplazar múltiples espacios en blanco por un solo espacio
        punctuationfree = " ".join(punctuationfree.split())

        return punctuationfree.strip()

    def lower_words(self, text):
        words_lower = text.lower()
        return words_lower

    def quitarAcentos(self, s):
        replacements = (
            ("á", "a"),
            ("é", "e"),
            ("í", "i"),
            ("ó", "o"),
            ("ú", "u"),
            ("ü", "u"),
        )
        for a, b in replacements:
            s = s.replace(a, b).replace(a.upper(), b.upper())
        return s

    def tokenize_text(self, text):
        """Tokeniza el texto en palabras individuales usando ToktokTokenizer"""
        return self.toktok.tokenize(text)

    def apply_stemming(self, tokens):
        """Aplica stemming a una lista de tokens"""
        return [self.stemmer.stem(token) for token in tokens]

    def tokens_to_text(self, tokens):
        """Convierte tokens de vuelta a texto"""
        return " ".join(tokens)

    def remove_stopwords(self, text):
        stop_words = ["y", "en", "de", "para", "con", "el", "la", "los", "las", "un", "una", "unos", "unas",
                      "por", "que", "a", "o", "e", "su", "sus",
                      "a", "actualmente", "adelante", "además", "afirmó", "agregó", "ahora", "ahí", "al", "algo",
                      "alguna", "algunas", "alguno", "algunos", "algún", "alrededor", "ambos", "ampleamos", "ante",
                      "anterior", "antes", "apenas", "aproximadamente", "aquel", "aquellas", "aquellos", "aqui",
                      "aquí", "arriba", "aseguró", "así", "atras", "aunque", "ayer", "añadió", "aún", "bajo",
                      "bastante", "bien", "buen", "buena", "buenas", "bueno", "buenos", "cada", "casi", "cerca",
                      "cierta", "ciertas", "cierto", "ciertos", "cinco", "comentó", "como", "con", "conocer",
                      "conseguimos", "conseguir", "considera", "consideró", "consigo", "consigue", "consiguen",
                      "consigues", "contra", "cosas", "creo", "cual", "cuales", "cualquier", "cuando", "cuanto",
                      "cuatro", "cuenta", "cómo", "da", "dado", "dan", "dar", "de", "debe", "deben", "debido",
                      "decir", "dejó", "del", "demás", "dentro", "desde", "después", "dice", "dicen", "dicho",
                      "dieron", "diferente", "diferentes", "dijeron", "dijo", "dio", "donde", "dos", "durante",
                      "e", "ejemplo", "el", "ella", "ellas", "ello", "ellos", "embargo", "empleais", "emplean",
                      "emplear", "empleas", "empleo", "en", "encima", "encuentra", "entonces", "entre", "era",
                      "erais", "eramos", "eran", "eras", "eres", "es", "esa", "esas", "ese", "eso", "esos", "esta",
                      "estaba", "estabais", "estaban", "estabas", "estad", "estada", "estadas", "estado", "estados",
                      "estais", "estamos", "estan", "estando", "estar", "estaremos", "estará", "estarán", "estarás",
                      "estaré", "estaréis", "estaría", "estaríais", "estaríamos", "estarían", "estarías", "estas",
                      "este", "estemos", "esto", "estos", "estoy", "estuve", "estuviera", "estuvierais", "estuvieran",
                      "estuvieras", "estuvieron", "estuviese", "estuvieseis", "estuviesen", "estuvieses", "estuvimos",
                      "estuviste", "estuvisteis", "tuviéramos", "tuviésemos", "estuvo", "está", "estábamos",
                      "estáis", "están", "estás", "esté", "estéis", "estén", "estés", "ex", "existe", "existen",
                      "explicó", "expresó", "fin", "fue", "fuera", "fuerais", "fueran", "fueras", "fueron", "fuese",
                      "fueseis", "fuesen", "fueses", "fui", "fuimos", "fuiste", "fuisteis", "fuéramos", "fuésemos",
                      "gran", "grandes", "gueno", "ha", "haber", "habida", "habidas", "habido", "habidos", "habiendo",
                      "habremos", "habrá", "habrán", "habrás", "habré", "habréis", "habría", "habríais", "habríamos",
                      "habrían", "habrías", "habéis", "había", "habíais", "habíamos", "habían", "habías", "hace",
                      "haceis", "hacemos", "hacen", "hacer", "hacerlo", "haces", "hacia", "haciendo", "hago", "han",
                      "has", "hasta", "hay", "haya", "hayamos", "hayan", "hayas", "hayáis", "he", "hecho", "hemos",
                      "hicieron", "hizo", "hoy", "hube", "hubiera", "hubierais", "hubieran", "hubieras", "hubieron",
                      "hubiese", "hubieseis", "hubiesen", "hubieses", "hubimos", "hubiste", "hubisteis", "tuviéramos",
                      "tuviésemos", "tuvo", "tuya", "tuyas", "tuyo", "tuyos", "tú", "ultimo", "un", "una", "unas", "uno",
                      "unos", "usa", "usais", "usamos", "usan", "usar", "usas", "uso", "usted", "va", "vais", "valor",
                      "vamos", "van", "varias", "varios", "vaya", "veces", "ver", "verdad", "verdadera", "verdadero",
                      "vez", "vosotras", "vosotros", "voy", "vuestra", "vuestras", "vuestro", "vuestros", "y", "ya",
                      "yo", "él", "éramos", "ésta", "éstas", "éste", "éstos", "última", "últimas", "último", "últimos"]
        text = str(text)
        palabras = text.split()
        stop_words_free = [p for p in palabras if p.lower() not in stop_words]
        return " ".join(stop_words_free)

# Nube de palabras
def hacer_nube_palabras(textos, titulo):
    print(f"\nHaciendo nube de palabras: {titulo}")

    # Juntar todos los textos
    texto_completo = ' '.join(textos)

    if not texto_completo.strip():
        print("No hay texto para hacer la nube")
        return

    # Crear la nube
    nube = WordCloud(
        width=800,
        height=400,
        background_color='white',
        max_words=100
    ).generate(texto_completo)

    # Mostrar la nube
    plt.figure(figsize=(10, 5))
    plt.imshow(nube, interpolation='bilinear')
    plt.title(titulo)
    plt.axis('off')
    plt.show()

# Función para cargar los datos
# ...existing code...
# Función para cargar los datos
def cargar_datos(nombre_archivo):
    print("Cargando datos...")
    try:
        # Use the full path to the file
        df = pd.read_excel(nombre_archivo)
        print(f"Datos cargados: {df.shape[0]} filas, {df.shape[1]} columnas")
        return df
    except Exception as e:
        print(f"Error al cargar: {e}")
        return None
# Función principal
def main():
    print("PROGRAMA DE ANÁLISIS DE QUEJAS Y SUGERENCIAS")
    print("=" * 50)

    # 1. Cargar datos
    df = cargar_datos("dataset_Buzon-RAW.xlsx")
    if df is None:
        return
# ...existing code...

# Función para ver cómo son los datos
def explorar_datos(df):
    print("\n=== EXPLORANDO LOS DATOS ===")
    print("Primeras 5 filas:")
    print(df.head())

    print("\nColumnas disponibles:")
    for columna in df.columns:
        print(f"- {columna}")

    print("\nValores faltantes por columna:")
    print(df.isnull().sum())

# Función principal
def main():
    print("PROGRAMA DE ANÁLISIS DE QUEJAS Y SUGERENCIAS")
    print("=" * 50)

    # 1. Cargar datos
    df = cargar_datos("dataset_Buzon-RAW.xlsx")
    if df is None:
        return

    # 2. Explorar datos
    explorar_datos(df)

    # 3. Buscar la columna de texto (explicitly set the column name)
    columna_texto = "Detalles de la queja, sugerencia o felicitación"  # Force the column name

    print(f"\nColumna de texto encontrada: '{columna_texto}'")

    # Convert the text column to strings
    df[columna_texto] = df[columna_texto].astype(str)

    # 4. Limpiar el texto
    print("\nLimpiando texto...")
    # Create an instance of the Preprocesa class
    preprocessor = Preprocesa()

    # Apply the preprocessing steps using the Preprocesa class
    df['texto_limpio'] = df[columna_texto].apply(preprocessor.remove_punctuation)
    df['texto_limpio'] = df['texto_limpio'].apply(preprocessor.lower_words)
    df['texto_limpio'] = df['texto_limpio'].apply(preprocessor.quitarAcentos)
    df['texto_sin_stopwords'] = df['texto_limpio'].apply(preprocessor.remove_stopwords)

    # 5. Tokenización
    print("Tokenizando texto...")
    df['tokens'] = df['texto_sin_stopwords'].apply(preprocessor.tokenize_text)
    
    # 6. Stemming
    print("Aplicando stemming...")
    df['tokens_stemmed'] = df['tokens'].apply(preprocessor.apply_stemming)
    df['texto_stemmed'] = df['tokens_stemmed'].apply(preprocessor.tokens_to_text)

    # 7. Lemmatizacion
    print("Lemmatizing text...")
    lemmatizer = WordNetLemmatizer()
    df['texto_lematizado'] = df['texto_sin_stopwords'].apply(lemmatizer.lemmatize)

    # 8. Mostrar ejemplos
    print("\nEjemplos de texto procesado:")
    if len(df) > 0:
        print("Original:", df[columna_texto].iloc[0])
        print("Limpio:", df['texto_limpio'].iloc[0])
        print("Sin stopwords:", df['texto_sin_stopwords'].iloc[0])
        print("Tokens:", df['tokens'].iloc[0][:10], "...")  # Mostrar primeros 10 tokens
        print("Stemmed:", df['texto_stemmed'].iloc[0])
        print("Lematizado:", df['texto_lematizado'].iloc[0])
    else:
        print("No hay datos")

    # 9. Hacer nube de palabras para diferentes versiones
    hacer_nube_palabras(df['texto_stemmed'].dropna(), 'Palabras más frecuentes (Stemming)')
    hacer_nube_palabras(df['texto_lematizado'].dropna(), 'Palabras más frecuentes (Lemmatization)')

    # 10. Análisis simple
    print("\nANÁLISIS SIMPLE:")

    # Contar palabras stemmeadas
    todas_palabras_stemmed = []
    for texto in df['texto_stemmed'].dropna():
        todas_palabras_stemmed.extend(texto.split())

    if todas_palabras_stemmed:
        contador_stemmed = Counter(todas_palabras_stemmed)
        palabras_comunes_stemmed = contador_stemmed.most_common(10)

        print("\nPalabras más comunes (Stemming):")
        for palabra, cuenta in palabras_comunes_stemmed:
            print(f"{palabra}: {cuenta} veces")
    else:
        print("No hay palabras stemmeadas para analizar")

    # Contar palabras lematizadas
    todas_palabras_lematizadas = []
    for texto in df['texto_lematizado'].dropna():
        todas_palabras_lematizadas.extend(texto.split())

    if todas_palabras_lematizadas:
        contador_lematizado = Counter(todas_palabras_lematizadas)
        palabras_comunes_lematizado = contador_lematizado.most_common(10)

        print("\nPalabras más comunes (Lemmatization):")
        for palabra, cuenta in palabras_comunes_lematizado:
            print(f"{palabra}: {cuenta} veces")
    else:
        print("No hay palabras lematizadas para analizar")

    # 11. Guardar resultados
    try:
        # Crear una copia sin las columnas de tokens (que son listas) para CSV
        df_para_csv = df.drop(columns=['tokens', 'tokens_stemmed'])
        df_para_csv.to_csv('quejas_procesadas.csv', index=False, encoding='utf-8')
        print("\nDatos guardados en 'quejas_procesadas.csv'")
        
        # Guardar también la versión completa con tokens
        df.to_pickle('quejas_procesadas_completo.pkl')
        print("Datos completos guardados en 'quejas_procesadas_completo.pkl'")
        
    except Exception as e:
        print(f"Error al guardar: {e}")

    print("\nProcesamiento completado")

# Ejecutar el programa
if __name__ == "__main__":
    main()