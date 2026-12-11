import json
from pathlib import Path
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
from Proyecto_final.rag_completo import ModeloRAG

CARPETA_WEB = Path(__file__).parent

print("Cargando modelo e índice RAG de Ingeniería Social...")
asistente_rag = ModeloRAG()


class ManejadorWeb(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self.path = "/interfaz.html"
        return super().do_GET()

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_POST(self):
        if self.path == "/preguntar":
            longitud = int(self.headers.get("Content-Length", 0))
            cuerpo = self.rfile.read(longitud).decode("utf-8")

            try:
                datos = json.loads(cuerpo)
                pregunta = datos.get("pregunta", "").strip()

                if not pregunta:
                    self._responder_json(400, {"error": "La pregunta no puede estar vacía."})
                    return

                fragmentos = asistente_rag.recuperar(pregunta)
                contexto = "\n\n".join(f.page_content for f in fragmentos)
                respuesta = asistente_rag.cadena.invoke({
                    "contexto": contexto,
                    "pregunta": pregunta
                })

                paginas = sorted({f.metadata.get("page", 0) + 1 for f in fragmentos})
                fuentes = ", ".join(map(str, paginas))

                self._responder_json(200, {
                    "respuesta": respuesta.content,
                    "fuentes": fuentes
                })

            except Exception as e:
                self._responder_json(500, {"error": str(e)})
        else:
            self.send_error(404, "Ruta no encontrada")

    def _responder_json(self, codigo, payload):
        respuesta_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(codigo)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(respuesta_bytes)))
        self.end_headers()
        self.wfile.write(respuesta_bytes)


if __name__ == "__main__":
    puerto = 8000
    handler = partial(ManejadorWeb, directory=str(CARPETA_WEB))
    servidor = HTTPServer(("127.0.0.1", puerto), handler)
    print(f"Servidor listo en: http://127.0.0.1:{puerto}")
    servidor.serve_forever()