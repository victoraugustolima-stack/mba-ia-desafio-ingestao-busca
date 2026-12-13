import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# O plano gratuito do Gemini limita os tokens de embedding por minuto, e o PDF
# inteiro passa desse limite: por isso o envio em lotes, com espera e nova tentativa.
EMBEDDING_BATCH_SIZE = 20
QUOTA_WAIT_SECONDS = 60
MAX_ATTEMPTS = 5


def get_env(name):
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Variável de ambiente {name} não definida. Confira o arquivo .env.")
    return value


def get_embeddings():
    return GoogleGenerativeAIEmbeddings(
        model=get_env("GOOGLE_EMBEDDING_MODEL"),
        google_api_key=get_env("GOOGLE_API_KEY"),
    )


def load_chunks(pdf_path):
    pages = PyPDFLoader(str(pdf_path)).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(pages)


def embed_batch(embeddings, texts):
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return embeddings.embed_documents(texts)
        except Exception as error:
            if "RESOURCE_EXHAUSTED" not in str(error) or attempt == MAX_ATTEMPTS:
                raise
            print(f"Limite de uso da API atingido. Nova tentativa em {QUOTA_WAIT_SECONDS}s...", flush=True)
            time.sleep(QUOTA_WAIT_SECONDS)


def embed_texts(embeddings, texts):
    vectors = []
    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        vectors.extend(embed_batch(embeddings, texts[start : start + EMBEDDING_BATCH_SIZE]))
        print(f"Embeddings: {len(vectors)}/{len(texts)}", flush=True)
    return vectors


def ingest_pdf():
    # Caminhos relativos são resolvidos a partir da raiz do projeto.
    pdf_path = PROJECT_ROOT / get_env("PDF_PATH")
    if not pdf_path.is_file():
        raise RuntimeError(f"PDF não encontrado: {pdf_path}")

    chunks = load_chunks(pdf_path)
    if not chunks:
        raise RuntimeError(f"Nenhum texto foi extraído de {pdf_path}.")
    print(f"{len(chunks)} chunks gerados a partir de {pdf_path.name}. Gerando embeddings...")

    embeddings = get_embeddings()
    texts = [chunk.page_content for chunk in chunks]
    vectors = embed_texts(embeddings, texts)

    # Recria a collection para que reexecutar a ingestão não duplique os chunks.
    # Só acontece depois dos embeddings prontos: se a API falhar, os dados antigos ficam.
    PGVector.from_embeddings(
        text_embeddings=list(zip(texts, vectors)),
        embedding=embeddings,
        metadatas=[chunk.metadata for chunk in chunks],
        collection_name=get_env("PG_VECTOR_COLLECTION_NAME"),
        connection=get_env("DATABASE_URL"),
        pre_delete_collection=True,
    )
    print("Ingestão concluída.")


if __name__ == "__main__":
    try:
        ingest_pdf()
    except Exception as error:
        sys.exit(f"Erro na ingestão: {error}")
