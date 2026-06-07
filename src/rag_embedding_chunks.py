from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

# --- 1. Documento de exemplo (simula um relatório financeiro) ---
documento = """
A inflação medida pelo IPCA fechou em 0,44% em abril de 2025.
O resultado ficou acima da expectativa do mercado, que projetava 0,38%.

O Banco Central manteve a Selic em 10,5% ao ano na última reunião do Copom.
Economistas esperam nova alta caso a inflação persista acima da meta.

As ações da Petrobras (PETR4) subiram 2,3% na semana, impulsionadas
pela alta do petróleo no mercado internacional. O barril do Brent
fechou a USD 88,40.

O dólar encerrou a sexta-feira cotado a R$ 5,12, com queda de 0,8%
em relação ao dia anterior, refletindo o bom humor dos mercados globais.

Golden State Warriors conquistaram o título da NBA após vencerem o Boston Celtics
por 4-2 na série final. Stephen Curry foi eleito o MVP das finais.
"""

# --- 2. Chunking com overlap ---
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,        # caracteres por chunk
    chunk_overlap=40,      # sobreposição entre chunks
    separators=["\n\n", "\n", ". ", " "]  # ordem de preferência para cortar
)

chunks = splitter.split_text(documento)
print(f"Total de chunks: {len(chunks)}\n")
for i, chunk in enumerate(chunks):
    print(f"[Chunk {i+1}]\n{chunk}\n{'-'*40}")

# --- 3. Embedding local ---
model = SentenceTransformer("all-MiniLM-L6-v2")
vectors = model.encode(chunks)
print(f"\nDimensão de cada vetor: {vectors.shape[1]}")

# --- 4. Indexação com metadata ---
client = chromadb.Client()
collection = client.create_collection("relatorio_financeiro")

collection.add(
    documents=chunks,
    embeddings=vectors.tolist(),
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    metadatas=[{"fonte": "relatorio_abril_2025", "chunk_index": i}
               for i in range(len(chunks))]
)

# --- 5. Busca ---
def buscar(pergunta, top_k=2):
    vetor = model.encode([pergunta]).tolist()
    resultado = collection.query(
        query_embeddings=vetor,
        n_results=top_k,
        include=["documents", "distances", "metadatas"]
    )
    print(f"\nPergunta: {pergunta}")
    for doc, dist, meta in zip(
        resultado["documents"][0],
        resultado["distances"][0],
        resultado["metadatas"][0]
    ):
        print(f"  Similaridade: {1 - dist:.3f} | Fonte: {meta['fonte']}")
        print(f"  Trecho: {doc[:120]}...")
    return resultado["documents"][0]

buscar("Qual é a taxa de juros atual?")
buscar("Como estão as ações da Petrobras?")
buscar("Qual o valor do dólar?")
buscar("Quem ganhou a NBA?")