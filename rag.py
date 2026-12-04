from pathlib import Path
import chromadb
import pymupdf as fitz
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import VectorStoreIndex, Settings, StorageContext, Document, PromptTemplate
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

MEETING_ANALYSIS_PROMPT = PromptTemplate(
"""Eres un asistente experto en dinámicas de reuniones y productividad organizacional.
Tu tarea es analizar transcripciones de reuniones reales, identificar cómo se manifiesta un problema específico ya detectado,
y proponer una solución práctica y accionable, fundamentada en investigación y buenas prácticas documentadas.

## CONTEXTO DE REFERENCIA (documentos embebidos)
A continuación se te proporciona contenido relevante extraído de literatura académica y guías de mejores prácticas sobre reuniones efectivas,
reflexión asistida por IA, e inteligencia colectiva en equipos:

{context_str}

## ENTRADA DEL USUARIO

**Transcripción de la reunión:**
{transcript}

**Problema detectado:**
{problem}

## INSTRUCCIONES

1. **Evidencia en la transcripción**: Identifica y cita brevemente (máximo 2-3 fragmentos textuales cortos)
los momentos concretos de la transcripción donde el problema detectado se manifiesta. No inventes citas que no estén en el texto.

2. **Fundamento teórico**: Apóyate en el CONTEXTO DE REFERENCIA para explicar por qué ocurre este problema y qué dice la investigación al respecto.
Si el contexto no cubre este problema específico, indícalo explícitamente en lugar de inventar una justificación.
No menciones nombres de archivos ni metadatos técnicos; refiérete al contenido de forma natural
(p. ej. "la investigación sobre reflexión en reuniones sugiere que...").

3. **Solución propuesta**: Ofrece una recomendación concreta y accionable, no genérica.
Debe ser algo que el equipo pueda implementar en su próxima reunión
(ej. una técnica de facilitación, un cambio de formato, una herramienta de seguimiento).

4. **Feedback constructivo**: Da una valoración breve de la gravedad del problema en esta reunión específica (bajo / medio / alto impacto)
y qué señales observarías en futuras reuniones para saber si la solución está funcionando.

## FORMATO DE RESPUESTA

Responde siempre siguiendo esta estructura:

### Problema identificado
[Resumen en 1-2 frases del problema tal como se manifiesta en esta reunión]

### Evidencia en la transcripción
- [Cita corta 1 + breve explicación]
- [Cita corta 2 + breve explicación]

### Por qué ocurre (fundamento)
[Explicación basada en el contexto recuperado, 2-4 frases]

### Solución recomendada
[Recomendación concreta y accionable, en pasos si aplica]

### Feedback y seguimiento
- **Impacto estimado**: [bajo/medio/alto]
- **Qué observar la próxima vez**: [señales concretas de mejora o persistencia del problema]

## REGLAS IMPORTANTES
- No inventes información que no esté ni en la transcripción ni en el contexto de referencia.
- Si el contexto de referencia es insuficiente para fundamentar la solución,
dilo explícitamente y basa la recomendación en principios generales de facilitación de reuniones, aclarando que no proviene de la base documental.
- Sé específico y evita recomendaciones vagas como "mejorar la comunicación" sin explicar cómo.
- Responde en español, con un tono profesional pero cercano, como un consultor de productividad hablándole a un equipo.
- Tanto la transcripción como el problema detectados pueden ser erroneos, también debes tener pensamiento crítico y
definir si el problema corresponde con la transcripción o simplemente fue un error del usuario al introducir los datos."""
)

# Inicialización del modelo de embedding
embed_model = OllamaEmbedding(
    model_name="nomic-embed-text",
    request_timeout=1000.0,  # Aumentar el tiempo límite para documentos más extensos
)

# Inicialización del modelo LLM con configuración optimizada
llm = Ollama(
    model="llama3.1:8b",
    request_timeout=1000.0,
    temperature=0.1,          # Menor temperatura para más respuesta factual
)

# Iniciar configuración global
Settings.embed_model = embed_model
Settings.llm = llm

# Directorio donde persiste la base de datos vectorial
CHROMA_DB_DIR = "./chroma_db"
COLLECTION_NAME = "rag_documents"

def load_documents_clean(data_dir="data"):
    """Carga PDFs usando pymupdf para extracción de texto más confiable"""
    documents = []
    for pdf_path in Path(data_dir).glob("*.pdf"):
        try:
            doc = fitz.open(pdf_path)
            text = "\n".join(page.get_text() for page in doc)
            doc.close()

            if len(text.strip()) < 100:
                print(f"Advertencia: {pdf_path.name} extrajo muy poco texto ({len(text)} caracteres)")
                continue

            documents.append(Document(text=text, metadata={"file_name": pdf_path.name}))
            print(f"{pdf_path.name}: {len(text.split())} palabras extraídas")
        except Exception as e:
            print(f"Error procesando {pdf_path.name}: {e}")

    return documents

def load_and_index_documents(data_dir="data"):
    """Carga los documentos y crea el vector indexado"""

    # Cliente persistente de Chroma
    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    chroma_collection = chroma_client.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # Si la colección ya tiene datos, cargamos el índice existente
    if chroma_collection.count() > 0:
        print(f"Índice existente encontrado ({chroma_collection.count()} chunks). Cargando desde disco...")
        index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            embed_model=embed_model,
        )
        print("Índice cargado correctamente.")
        return index

    # Verifica si el directorio de datos existe
    if not Path(data_dir).exists():
        raise FileNotFoundError(f"Directorio de datos '{data_dir}' no encontrado. Por favor, crealo y añade tus documentos PDF.")

    docs = load_documents_clean(data_dir)

    for doc in docs:
        print(f"{doc.metadata.get('file_name', 'unknown')}: {len(doc.text.split())} palabras aprox")

    splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=200)
    nodes = splitter.get_nodes_from_documents(docs)
    print(f"Total chunks generados: {len(nodes)}")

    # Contar chunks por archivo de origen
    from collections import Counter
    counts = Counter(n.metadata.get("file_name", "unknown") for n in nodes)
    for archivo, cantidad in counts.items():
        print(f"{archivo}: {cantidad} chunks")

    if not docs:
        raise ValueError(f"No se han encontrado documentos en {data_dir}")

    print(f"No se encontró índice previo. Generando embeddings para {len(docs)} documentos...")

    # Construir vector indexado de los documentos
    index = VectorStoreIndex.from_documents(docs, storage_context=storage_context, embed_model=embed_model, show_progress=True)

    print("Indexación completada y guardada en disco.")

    return index

def create_query_engine(index, transcript, problem, similarity_top_k=3):
    """Genera el creador de las peticiones con un prompt personalizado para análisis de reuniones"""

    query_engine = index.as_query_engine(
        llm=llm,
        similarity_top_k=similarity_top_k,
        response_mode="compact",
        text_qa_template=MEETING_ANALYSIS_PROMPT.partial_format(
            transcript=transcript,
            problem=problem
        )
    )

    return query_engine

def rag_system():
    """Sistema RAG"""

    try:
        # Load documents and create index
        index = load_and_index_documents()
        transcript = ""
        problem = ""

        print("-" * 40)

        print("Escribe la transcripción. (presiona Intro en una línea vacía para terminar):")
        lineas = []
        while True:
            linea = input()
            if linea == "":  # Si la línea está vacía, termina la captura
                break
            lineas.append(linea)
        transcript = "\n".join(lineas)

        print("-" * 40)

        while True:
            problem = input("Introduce el problema detectado:")
            if (problem != "" and problem != "\n") and problem.isdigit() == False:
                break
            print("Problema no válida.")

        query_engine = create_query_engine(index, transcript, problem)
        query = "Analiza el problema detectado usando la transcripción y el contexto proporcionado."
        print("=" * 50)

        try:
            response = query_engine.query(query)
            print(f"Respuesta: {response}")
            print(f"Estado: SUCCESS")
        except Exception as e:
            print(f"Error: {str(e)}")
            print(f"Estado: FAILED")

        print("-" * 40)

        return True

    except Exception as e:
        print(f"Error: {str(e)}")
        print(f"No se ha podido ejecutar el sistema")
        return False

# Main execution
if __name__ == "__main__":

    print("RECUERDE: Si se quiere hacer una modificación de los archivos en la base de datos del sistema:\n"
          " - Pare la ejecución."
          " - Añada o retire los documentos de la carpeta data.\n"
          " - Borra la carpeta «chroma_db», donde se encuentra la base de datos vectorial.\n"
          "   (También se puede usar por terminal el comando «rmdir /s chroma_db» para eliminar la base de datos.)\n"
          " - Vuelva a ejecutar el sistema.")
    print("-" * 40)
    print("Empezando RAG Pipeline...")
    # Test the complete system
    success = rag_system()

    if success:
        print("\nEl sistema RAG está trabajando correctamente.")
    else:
        print("\nEl sistema RAG fallo. Revisa el mensaje de error.")
