# Ingestão e Busca Semântica com LangChain e Postgres

Lê um PDF, grava o conteúdo como vetores em um PostgreSQL com pgVector e responde perguntas pelo terminal **com base apenas no conteúdo do PDF**.

```
PERGUNTA: Qual o faturamento da Empresa SuperTechIABrazil?
RESPOSTA: R$ 10.000.000,00

---

PERGUNTA: Quantos clientes temos em 2024?
RESPOSTA: Não tenho informações necessárias para responder sua pergunta.
```

## Como funciona

1. **Ingestão** (`src/ingest.py`): divide o PDF em chunks de 1000 caracteres com overlap de 150, gera os embeddings e grava tudo no pgVector.
2. **Busca** (`src/search.py`): vetoriza a pergunta, busca os 10 chunks mais relevantes, monta o prompt e chama a LLM.
3. **Chat** (`src/chat.py`): recebe as perguntas no terminal e mostra as respostas.

| Uso | Modelo (Google Gemini) |
|---|---|
| Embeddings | `gemini-embedding-001` (3072 dimensões) |
| LLM | `gemini-3.5-flash-lite` |

## Pré-requisitos

- Python 3.12 ou superior (testado no 3.14)
- Docker e Docker Compose
- Uma API Key do Gemini, criada em <https://aistudio.google.com/apikey>

## Como executar

Execute os comandos na raiz do projeto.

### 1. Criar o ambiente virtual e instalar as dependências

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configurar as variáveis de ambiente

```bash
cp .env.example .env
```

Abra o `.env` e preencha `GOOGLE_API_KEY`. Os demais valores já funcionam com o `docker-compose.yml` do projeto.

| Variável | Descrição |
|---|---|
| `GOOGLE_API_KEY` | Chave da API do Gemini |
| `GOOGLE_EMBEDDING_MODEL` | Modelo de embeddings |
| `GOOGLE_LLM_MODEL` | Modelo que responde às perguntas |
| `DATABASE_URL` | Conexão com o PostgreSQL |
| `PG_VECTOR_COLLECTION_NAME` | Nome da collection no pgVector |
| `PDF_PATH` | Caminho do PDF, relativo à raiz do projeto |

### 3. Subir o banco de dados

```bash
docker compose up -d
```

### 4. Executar a ingestão do PDF

```bash
python src/ingest.py
```

No plano gratuito do Gemini, a ingestão pode levar pouco mais de um minuto: ao atingir o limite de tokens por minuto, o script avisa, espera 60 segundos e continua sozinho.

Executar a ingestão de novo substitui os dados anteriores, sem duplicar.

### 5. Rodar o chat

```bash
python src/chat.py
```

Digite `sair` para encerrar.

## Trocar o modelo de embeddings

Cada modelo pode gerar vetores com uma dimensão diferente. Ao trocar `GOOGLE_EMBEDDING_MODEL`, apague o volume do banco e refaça a ingestão:

```bash
docker compose down -v
docker compose up -d
python src/ingest.py
```

## Limitação conhecida

A LLM recebe somente os 10 chunks mais relevantes. Perguntas que dependem do documento inteiro, como "qual empresa tem o maior faturamento?", podem ter resposta incompleta ou incorreta.

## Estrutura

```
├── docker-compose.yml    # PostgreSQL com pgVector
├── requirements.txt      # Dependências
├── .env.example          # Template das variáveis de ambiente
├── src/
│   ├── ingest.py         # Script de ingestão do PDF
│   ├── search.py         # Script de busca
│   └── chat.py           # CLI para interação com o usuário
├── document.pdf          # PDF para ingestão
└── README.md
```
