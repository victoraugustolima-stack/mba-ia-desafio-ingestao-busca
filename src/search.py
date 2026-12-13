from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_postgres import PGVector

from ingest import get_embeddings, get_env

TOP_K = 10

PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""

def build_retriever():
    store = PGVector(
        embeddings=get_embeddings(),
        collection_name=get_env("PG_VECTOR_COLLECTION_NAME"),
        connection=get_env("DATABASE_URL"),
    )

    def retrieve_context(question):
        results = store.similarity_search_with_score(question, k=TOP_K)
        if not results:
            raise RuntimeError("Nenhum documento no banco. Execute antes: python src/ingest.py")
        return "\n\n".join(document.page_content for document, _score in results)

    return retrieve_context


def search_prompt(question=None):
    """Monta a chain de busca e resposta. Com `question`, já devolve a resposta."""
    llm = ChatGoogleGenerativeAI(
        model=get_env("GOOGLE_LLM_MODEL"),
        google_api_key=get_env("GOOGLE_API_KEY"),
    )
    chain = (
        {"contexto": RunnableLambda(build_retriever()), "pergunta": RunnablePassthrough()}
        | PromptTemplate.from_template(PROMPT_TEMPLATE)
        | llm
        | StrOutputParser()
    )
    return chain.invoke(question) if question else chain
