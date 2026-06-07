import chromadb
from sentence_transformers import SentenceTransformer

# 1. Modelo de embedding (roda local, sem API key)
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Banco vetorial local (ChromaDB)
client = chromadb.Client()
collection = client.create_collection("financas")

# 3. Indexação — seus documentos
documentos = [
    "O Ibovespa fechou em alta de 1,2% nesta sexta-feira.",
    "A Selic foi mantida em 10,5% pelo Copom na reunião de maio.",
    "Petrobras anunciou dividendos de R$ 0,87 por ação.",
]

embeddings = embedder.encode(documentos).tolist()

collection.add(
    documents=documentos,
    embeddings=embeddings,
    ids=["doc1", "doc2", "doc3"]
)

# 4. Consulta
pergunta = "Petrobras pagou dividendos?"
vetor_pergunta = embedder.encode([pergunta]).tolist()

resultados = collection.query(
    query_embeddings=vetor_pergunta,
    n_results=2  # top-2 mais similares
)

trechos_recuperados = resultados["documents"][0]
print("Trechos encontrados:", trechos_recuperados)

# 5. Prompt aumentado (você enviaria isso para o LLM)
contexto = "\n".join(trechos_recuperados)
prompt = f"""
Responda com base apenas nas informações abaixo:

{contexto}

Pergunta: {pergunta}
"""
print("\nPrompt para o LLM:\n", prompt)