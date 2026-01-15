
import os
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from typing import Optional, List, Any

class RAGPipeline:
    def __init__(self, vector_store_path: str = None, embedding_model: str = "all-MiniLM-L6-v2", use_local_llm: bool = True):
        if vector_store_path is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            vector_store_path = os.path.join(script_dir, "..", "vector_store")
            
        self.vector_store_path = vector_store_path
        self.embedding_model_name = embedding_model
        
        # Initialize Embeddings
        print("Initializing embedding model for RAG...")
        self.embedding_function = HuggingFaceEmbeddings(model_name=embedding_model)
        
        # Initialize Vector Store
        print(f"Loading vector store from {vector_store_path}...")
        self.vector_db = Chroma(
            persist_directory=vector_store_path, 
            embedding_function=self.embedding_function,
            collection_name="complaints_rag"
        )
        # Increase k to ensure we get enough context
        self.retriever = self.vector_db.as_retriever(search_kwargs={"k": 5})
        
        # Initialize LLM
        if use_local_llm:
            print("Initializing local LLM (google/flan-t5-small)...")
            try:
                model_id = "google/flan-t5-small"
                tokenizer = AutoTokenizer.from_pretrained(model_id)
                model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
                pipe = pipeline(
                    "text2text-generation", 
                    model=model, 
                    tokenizer=tokenizer, 
                    max_length=512
                )
                self.llm = HuggingFacePipeline(pipeline=pipe)
            except Exception as e:
                print(f"Failed to load local LLM: {e}. Falling back to Mock.")
                self.llm = self._get_mock_llm()
        else:
            self.llm = self._get_mock_llm()
        
        # Setup Prompts
        # Instructions: Act as helpful analyst, use context, state if unknown.
        template = """You are a financial analyst assistant for CrediTrust. Your task is to answer questions about customer complaints. 
Use the following retrieved complaint excerpts to formulate your answer. If the context doesn't contain the answer, state that you don't have enough information.

Context: 
{context}

Question: {question}

Answer:"""
        
        self.prompt = PromptTemplate(
            template=template, 
            input_variables=["context", "question"]
        )
        
    def _get_mock_llm(self):
        from langchain.llms.base import LLM
        class MockLLM(LLM):
            @property
            def _llm_type(self) -> str:
                return "mock"
            def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
                return "This is a simulated answer based on the retrieved context. (Real LLM integration requires dependencies)."
        return MockLLM()

    def query(self, question: str, filters: Optional[dict] = None):
        search_kwargs = {"k": 5}
        if filters:
            search_kwargs["filter"] = filters
            
        self.retriever.search_kwargs = search_kwargs
        
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": self.prompt}
        )
        
        return qa_chain.invoke({"query": question})

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    vs_path = os.path.join(script_dir, "..", "vector_store")
    
    if os.path.exists(vs_path):
        # Use mock for quick test if dependencies aren't perfect, or local if they are.
        rag = RAGPipeline(vector_store_path=vs_path, use_local_llm=True) 
        response = rag.query("What are the common issues with Credit Cards?")
        print("\nAnswer:", response['result'])
        print("\nSources:", len(response['source_documents']))
    else:
        print("Vector store not found.")
