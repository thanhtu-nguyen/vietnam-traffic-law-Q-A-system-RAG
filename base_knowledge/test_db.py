import chromadb
from chromadb.utils import embedding_functions

DB_DIR = "traffic_law_db"
COLLECTION_NAME = "traffic_laws"

def main():
    print("🚀 Loading DB...")

    client = chromadb.PersistentClient(path=DB_DIR)

    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="bkai-foundation-models/vietnamese-bi-encoder"
    )

    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=emb_fn
    )

    print("✅ DB loaded")

    query = "Chạy trong hầm đường bộ không sử dụng đèn chiếu sáng gần phạt bao nhiêu tiền?"
    print(f"\n🔎 Query: {query}")

    results = collection.query(
        query_texts=[query],
        n_results=5
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    distances = results["distances"][0]

    for i in range(len(docs)):
        print(f"\n🔹 Result {i+1}")
        print(f"Distance: {distances[i]:.4f}")
        print("Metadata:", metas[i])
        print(docs[i][:500])

if __name__ == "__main__":
    main()