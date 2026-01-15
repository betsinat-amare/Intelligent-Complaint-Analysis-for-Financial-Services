import pandas as pd
import chromadb
from chromadb.config import Settings
import os
import shutil
import numpy as np

# Configuration
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_PATH = os.path.join(SCRIPT_DIR, "..", "data", "processed", "filtered_complaints.csv")
VECTOR_STORE_PATH = os.path.join(SCRIPT_DIR, "..", "vector_store")
MODEL_NAME = "all-MiniLM-L6-v2"
SAMPLE_SIZE = 15000  # Target stratified sample size
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Mock Embedding Function
class MockEmbeddingFunction:
    def __init__(self, dim=384):
        self.dim = dim
    
    def encode(self, texts):
        # Generate random embeddings normalized to unit length
        embeddings = np.random.rand(len(texts), self.dim).astype(np.float32)
        # Normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return (embeddings / norms).tolist()
    
    def __call__(self, input):
        # Compatibility with Chroma's embedding function interface
        return self.encode(input)

# Try imports
try:
    from sentence_transformers import SentenceTransformer
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    USE_MOCK = False
except ImportError:
    print("Warning: SentenceTransformers or LangChain not found. Using Mock Embeddings and Splitter.")
    USE_MOCK = True
    
    # Simple mock splitter
    class RecursiveCharacterTextSplitter:
        def __init__(self, chunk_size, chunk_overlap, length_function):
            self.chunk_size = chunk_size
            self.chunk_overlap = chunk_overlap
        def split_text(self, text):
            # Simple fallback splitting
            return [text[i:i+self.chunk_size] for i in range(0, len(text), self.chunk_size - self.chunk_overlap)]


def create_stratified_sample(df, n_samples):
    print(f"Creating stratified sample of size {n_samples}...")
    
    # Stratified sampling based on 'mapped_product'
    # We use `groupby` and `sample`
    
    # Calculate proportion of each group
    # If a group is smaller than the proportional size, we take all of it.
    
    # Determine the number of samples per category
    # Simple approach: pass checks to sklearn train_test_split with stratify, 
    # but here we just want a subset for the vector store as per instructions.
    
    # Using pandas sample with weights is one way, or just groupby sample
    
    try:
        # We need to handle cases where a category has fewer rows than requested
        # Let's target a roughly proportional distribution
        
        # Fraction to sample
        frac = n_samples / len(df)
        if frac > 1.0:
            print("Requested sample size larger than dataset. Using full dataset.")
            return df
        
        sampled_df = df.groupby('mapped_product', group_keys=False).apply(lambda x: x.sample(frac=frac, random_state=42))
        
        print(f"Sampled shape: {sampled_df.shape}")
        print("Sample distribution:")
        print(sampled_df['mapped_product'].value_counts())
        
        return sampled_df
    except Exception as e:
        print(f"Error in sampling: {e}")
        return df.sample(n=min(n_samples, len(df)), random_state=42)

def generate_embeddings_and_store(df):
    
    if USE_MOCK:
        print("Using Mock Embeddings (Random Vectors)...")
        model = MockEmbeddingFunction()
        # Chroma expects an object with __call__ or we pass embeddings directly. 
        # In this script we generate embeddings manually and pass to add().
    else:
        print(f"Initializing embedding model: {MODEL_NAME}...")
        model = SentenceTransformer(MODEL_NAME)
    
    print("Initializing Text Splitter...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )
    
    # Prepare ChromaDB
    if os.path.exists(VECTOR_STORE_PATH):
        print("Removing existing vector store...")
        shutil.rmtree(VECTOR_STORE_PATH)
    
    print(f"Creating ChromaDB at {VECTOR_STORE_PATH}...")
    client = chromadb.PersistentClient(path=VECTOR_STORE_PATH)
    collection = client.create_collection(name="complaints_rag")
    
    print("Processing documents...")
    
    ids = []
    documents = []
    metadatas = []
    embeddings = []
    
    # Iterate and chunk
    # Accessing columns. Assuming 'cleaned_narrative' and 'Complaint ID' exist.
    # Note: verify column name for ID, usually 'Complaint ID' in CFPB
    
    # Check ID column
    id_col = 'Complaint ID' if 'Complaint ID' in df.columns else 'complaint_id'
    if id_col not in df.columns:
        # Create a dummy index if needed, but CFPB usually has it
        print("Warning: Complaint ID column not found. Using index.")
        df['complaint_id'] = df.index.astype(str)
        id_col = 'complaint_id'
        
    count = 0
    total_chunks = 0
    
    # We process in batches for efficiency if needed, but here simple loop is fine for 15k
    # ACTUALLY: SentenceTransformer encodes a list efficiently.
    # But we need to chunk first.
    
    chunked_data = [] # List of tuples: (text, metadata)
    
    for idx, row in df.iterrows():
        text = row.get('cleaned_narrative', "")
        if not text:
            continue
            
        chunks = text_splitter.split_text(text)
        
        base_metadata = {
            "complaint_id": str(row[id_col]),
            "product_category": row.get('mapped_product', 'Unknown'),
            # Add other metadata fields as requested
            "product": str(row.get('Product', '')),
            "company": str(row.get('Company', '')),
            "date_received": str(row.get('Date received', ''))
            # "state": row.get('State', '') # Optional
        }
        
        for i, chunk in enumerate(chunks):
            chunk_metadata = base_metadata.copy()
            chunk_metadata['chunk_index'] = i
            # chunk_metadata['total_chunks'] = len(chunks) # Might be nice
            
            chunk_id = f"{row[id_col]}_{i}"
            
            chunked_data.append({
                "id": chunk_id,
                "text": chunk,
                "metadata": chunk_metadata
            })
            
    print(f"Total chunks generated: {len(chunked_data)}")
    
    # Now encode and add to Chroma
    # Batch size for processing
    BATCH_SIZE = 500
    
    for i in range(0, len(chunked_data), BATCH_SIZE):
        batch = chunked_data[i : i + BATCH_SIZE]
        
        batch_ids = [b['id'] for b in batch]
        batch_texts = [b['text'] for b in batch]
        batch_metadatas = [b['metadata'] for b in batch]
        
        # Generate embeddings
        # model.encode returns numpy array
        batch_embeddings = model.encode(batch_texts)
        if not USE_MOCK:
            batch_embeddings = batch_embeddings.tolist()
        
        collection.add(
            ids=batch_ids,
            documents=batch_texts,
            metadatas=batch_metadatas,
            embeddings=batch_embeddings
        )
        
        print(f"Processed batch {i // BATCH_SIZE + 1}/{(len(chunked_data) // BATCH_SIZE) + 1}", end='\r')
        
    print("\nVector store created successfully.")

if __name__ == "__main__":
    if not os.path.exists(INPUT_PATH):
        print(f"Input file {INPUT_PATH} not found. Please run EDA script first.")
    else:
        df = pd.read_csv(INPUT_PATH, low_memory=False)
        sampled_df = create_stratified_sample(df, SAMPLE_SIZE)
        generate_embeddings_and_store(sampled_df)
