import pandas as pd
from sentence_transformers import SentenceTransformer
import chromadb

# Simula sua planilha de gastos
dados = [
    {"data": "2025-05-01", "categoria": "Alimentação",
        "valor": 45.00, "descricao": "Almoço restaurante"},
    {"data": "2025-05-02", "categoria": "Transporte",
        "valor": 12.50, "descricao": "Uber para o trabalho"},
    {"data": "2025-05-03", "categoria": "Alimentação",
        "valor": 89.90, "descricao": "Supermercado mensal"},
    {"data": "2025-05-05", "categoria": "Lazer",
        "valor": 35.00, "descricao": "Cinema com amigos"},
    {"data": "2025-05-10", "categoria": "Saúde",
        "valor": 120.00, "descricao": "Consulta médica"},
]

df = pd.DataFrame(dados)

# Serialização: cada linha vira uma frase natural
def serializar_linha(row):
    return (
        f"Em {row['data']}, gasto de R${row['valor']:.2f} "
        f"na categoria {row['categoria']}: {row['descricao']}."
    )


df["texto"] = df.apply(serializar_linha, axis=1)
print("Chunks gerados:")
for t in df["texto"]:
    print(f"  {t}")

model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.Client()
collection = client.create_collection("gastos_pessoais")

textos = df["texto"].tolist()
vectors = model.encode(textos).tolist()

collection.add(
    documents=textos,
    embeddings=vectors,
    ids=[f"linha_{i}" for i in range(len(textos))],
    metadatas=df[["data","categoria","valor","descricao"]].to_dict("records")
)

def buscar_gastos(pergunta, top_k=3):
    vetor = model.encode([pergunta]).tolist()
    resultado = collection.query(
        query_embeddings=vetor,
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )
    print(f"\nPergunta: {pergunta}")
    for doc, meta, dist in zip(
        resultado["documents"][0],
        resultado["metadatas"][0],
        resultado["distances"][0]
    ):
        print(f"  [{meta['categoria']}] R${meta['valor']} em {meta['data']} — sim: {1-dist:.2f}")
    return resultado

buscar_gastos("quanto gastei com comida?")
buscar_gastos("qual foi meu maior gasto?")