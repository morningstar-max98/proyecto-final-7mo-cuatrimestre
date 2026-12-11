from langchain_text_splitters import RecursiveCharacterTextSplitter
from Proyecto_final.Config import TAMANO_FRAGMENTO, TRASLAPE
from Proyecto_final.cargar_Doc import cargar_pdf

def Dividir(documentos):
    divisor = RecursiveCharacterTextSplitter(
        chunk_size=TAMANO_FRAGMENTO,
        chunk_overlap=TRASLAPE,
    )
    return divisor.split_documents(documentos)


if __name__ == "__main__":
    documentos = cargar_pdf()
    fragmentos = Dividir(documentos)

    print(f"{len(documentos)} páginas -> {len(fragmentos)} fragmentos\n")

    for i, fragmento in enumerate(fragmentos):
        pagina = fragmento.metadata.get("page", 0) + 1
        print(f"Fragmento {i} | página {pagina} | {len(fragmento.page_content)} caracteres")

    # Mostrar dos fragmentos consecutivos para ver el traslape
    print("\n" + "=" * 60)
    print("FINAL del fragmento 0:")
    print("..." + fragmentos[0].page_content[-TRASLAPE:])
    print("\nINICIO del fragmento 1:")
    print(fragmentos[1].page_content[:TRASLAPE] + "...")