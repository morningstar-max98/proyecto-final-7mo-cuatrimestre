from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from Proyecto_final.Config import MODELO_CHAT, FRAGMENTOS_POR_PREGUNTA
from Proyecto_final.Buscar import invocar_indice


class ModeloRAG:
    def __init__(self):
        self.modelo = ChatOllama(model=MODELO_CHAT, temperature=0.1)
        self.indice = invocar_indice()

        # El contexto recuperado se inyecta en el mensaje de sistema
        self.plantilla = ChatPromptTemplate.from_messages([
            ("system",
             "Eres un asistente que responde en español. "
             "Responde únicamente con la información del contexto. "
             "Si la respuesta no está en el contexto, di que no la "
             "encuentras en el documento.\n\nContexto:\n{contexto}"),
            ("human", "{pregunta}"),
        ])
        self.cadena = self.plantilla | self.modelo

    def recuperar(self, pregunta):
        return self.indice.similarity_search(pregunta, k=FRAGMENTOS_POR_PREGUNTA)

    def generar_respuesta(self):
        while True:
            pregunta = input("\nUsuario: ").strip()

            if pregunta.lower() == "salir":
                break
            if not pregunta:
                continue

            # Modo de depuración: "contexto <pregunta>" muestra lo que recibe el modelo
            mostrar_contexto = pregunta.lower().startswith("contexto ")
            if mostrar_contexto:
                pregunta = pregunta[len("contexto "):]

            # 1. Recuperar
            fragmentos = self.recuperar(pregunta)
            contexto = "\n\n".join(f.page_content for f in fragmentos)

            if mostrar_contexto:
                print("\n--- Contexto enviado al modelo ---")
                print(contexto)
                print("--- Fin del contexto ---\n")

            # 2 y 3. Generar con el contexto
            try:
                respuesta = self.cadena.invoke({"contexto": contexto, "pregunta": pregunta})
            except Exception as error:
                print(f"Error al consultar el modelo: {error}")
                continue

            print("IA:", respuesta.content)

            # 4. Fuentes (PyPDFLoader numera las páginas desde 0)
            paginas = sorted({f.metadata.get("page", 0) + 1 for f in fragmentos})
            print("Fuentes: páginas", ", ".join(map(str, paginas)))


if __name__ == "__main__":
    ModeloRAG().generar_respuesta()