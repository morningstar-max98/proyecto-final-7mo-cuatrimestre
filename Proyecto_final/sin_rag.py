from Proyecto_final.Config import MODELO_CHAT
from langchain_ollama import ChatOllama


class SinRag:
    def __init__(self):
        self.chat_model = ChatOllama(model=MODELO_CHAT, temperature=0.1)

    def preguntar(self, pregunta):
        respuesta = self.chat_model.invoke(pregunta)
        return respuesta.content

    def iniciar_chat(self):
        print("\n--- Modo SIN RAG (El modelo ignora el documento) ---")
        while True:
            pregunta = input("\nUsuario (o 'salir' para volver al menú): ").strip()
            if pregunta.lower() == "salir":
                break
            if not pregunta:
                continue

            respuesta = self.preguntar(pregunta)
            print("\nRespuesta del modelo SIN acceso al documento:\n")
            print(respuesta)