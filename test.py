from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer


# ====== Setup ======
# Connect to local or remote Qdrant
qdrant = QdrantClient(url="http://localhost:6333")

# Load BGE embedding model
# Tip: use bge-small-en-v1.5 (384-dim) for faster tests, bge-base-en-v1.5 for quality
model_name = "BAAI/bge-base-en-v1.5"
embedder = SentenceTransformer(model_name)

# Create / recreate Qdrant collection
collection_name = "bge_rag_test"
qdrant.recreate_collection(
    collection_name=collection_name,
    vectors_config=models.VectorParams(size=768, distance=models.Distance.COSINE)
)

# ====== Indexing ======
documents = [
    "Qdrant is a high-performance vector database designed for similarity search and RAG systems.",
    "BGE models provide high-quality embeddings for retrieval tasks.",
    "RAG combines retrieval and generation for more accurate answers using external knowledge bases.",
]

# Create embeddings
embeddings = embedder.encode(documents, normalize_embeddings=True).tolist()

# Store in Qdrant
qdrant.upsert(
    collection_name=collection_name,
    points=[
        models.PointStruct(id=i, vector=embeddings[i], payload={"text": documents[i]})
        for i in range(len(documents))
    ]
)

print("✅ Documents indexed successfully with BGE embeddings.")

# ====== Query Phase ======
query = "What is BGE used for?"
query_vector = embedder.encode([query], normalize_embeddings=True)[0].tolist()

# Retrieve top results
results = qdrant.search(
    collection_name=collection_name,
    query_vector=query_vector,
    limit=2
)

context = " ".join([r.payload["text"] for r in results])
print("\n🔍 Retrieved Context:\n", context)

# ====== Generation Phase ======
