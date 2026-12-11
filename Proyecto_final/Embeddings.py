"""
PASO 3 - Embeddings: convertir texto en números.


Un modelo de embeddings 
"""
import math
from langchain_ollama import OllamaEmbeddings
from Proyecto_final.Config import MODELO_EMBEDDINGS


class Comparar_Embeddings:
    def __init__(self):
        self.embeddings = OllamaEmbeddings(model=MODELO_EMBEDDINGS)


    def similitud_coseno(self, a, b):
        producto = sum(x * y for x, y in zip(a, b))
        norma_a = math.sqrt(sum(x * x for x in a))
        norma_b = math.sqrt(sum(y * y for y in b))
        return producto / (norma_a * norma_b)


    def comparar(self):
        frases = [
            "El phishing utiliza correos falsos para robar credenciales.",
            "El baiting usa un cebo atractivo como una memoria USB infectada.",
            "El vishing consiste en realizar llamadas telefónicas fraudulentas.",
            "El hackear es bueno.",
        ]
        pregunta = "¿Cómo engañan los atacantes por correo electrónico?"

        vectores = self.embeddings.embed_documents(frases)
        vector_pregunta = self.embeddings.embed_query(pregunta)


        print(f"Cada texto se convierte en un vector de {len(vector_pregunta)} números.")
        print("Primeros 5 valores del vector de la pregunta:")
        print([round(v, 4) for v in vector_pregunta[:5]])


        print(f"\nPregunta: {pregunta}\n")
        print("Similitud con cada frase (de mayor a menor):")


        resultados = [
        (self.similitud_coseno(vector_pregunta, vector), frase)
        for vector, frase in zip(vectores, frases)
        ]


        for similitud, frase in sorted(resultados, reverse=True):
            print(f"  {similitud:.3f}  {frase}")