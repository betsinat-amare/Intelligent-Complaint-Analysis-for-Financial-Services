
import chromadb
import os
import numpy as np

class MockEmbeddingFunction:
    def __init__(self, dim=384):
        self.dim = dim
    def embed_documents(self, texts):
        return [np.random.rand(self.dim).tolist() for _ in texts]
    def __call__(self, input):
        return self.embed_documents(input)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# 02 script created it at notebooks/../vector_store -> rag-complaint-chatbot/vector_store
# This script is in rag-complaint-chatbot/notebooks/ (if I run it there)
# .. -> rag-complaint-chatbot
# vector_store -> correct.
VECTOR_STORE_PATH = os.path.join(SCRIPT_DIR, "..", "vector_store")

print(f"Path: {VECTOR_STORE_PATH}")
print(f"Exists: {os.path.exists(VECTOR_STORE_PATH)}")

try:
    client = chromadb.PersistentClient(path=VECTOR_STORE_PATH)
    print("Client created.")
    print("Collections:", client.list_collections())
    
    ef = MockEmbeddingFunction()
    coll = client.get_collection(name="complaints_rag", embedding_function=ef)
    print(f"Collection loaded. Count: {coll.count()}")
except Exception as e:
    print(f"ERROR: {e}")
