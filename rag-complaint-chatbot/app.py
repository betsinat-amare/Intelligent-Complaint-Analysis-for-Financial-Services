
import gradio as gr
import sys
import os

# Add src to path
script_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(script_dir, "src")
sys.path.append(src_path)

try:
    from rag_pipeline import RAGPipeline
except ImportError:
    # Handle case where src might not be in path correctly or dependencies missing
    print("Could not import RAGPipeline. Ensure you are running from the root or src is accessible.")
    # Dummy mock for UI testing if import fails
    class RAGPipeline:
        def query(self, q, filters=None):
            return {"result": "Pipeline not loaded.", "source_documents": []}

# Initialize global pipeline to avoid reloading
try:
    vs_path = os.path.join(script_dir, "vector_store")
    pipeline = RAGPipeline(vector_store_path=vs_path)
except Exception as e:
    print(f"Failed to initialize pipeline: {e}")
    pipeline = None

def respond(message, history, product_filter):
    if pipeline is None:
        return "System error: Pipeline not initialized. Please ensure vector store exists."
    
    # Prepare filters
    filters = None
    if product_filter and product_filter != "All":
        filters = {"product_category": product_filter}
        
    response = pipeline.query(message, filters=filters)
    
    answer = response['result']
    sources = response['source_documents']
    
    # Format sources
    formatted_sources = "\n\n**Sources:**\n"
    for i, doc in enumerate(sources):
        meta = doc.metadata
        product = meta.get('product_category', 'N/A')
        formatted_sources += f"{i+1}. [{product}] {doc.page_content[:200]}...\n"
        
    return answer + formatted_sources

# UI Definition
with gr.Blocks(title="CrediTrust Complaint Analysis") as demo:
    gr.Markdown("# CrediTrust Financial: Intelligent Complaint Analysis")
    gr.Markdown("Ask questions about customer complaints and get evidence-backed answers.")
    
    with gr.Row():
        with gr.Column(scale=4):
            chatbot = gr.ChatInterface(
                respond, 
                additional_inputs=[
                    gr.Dropdown(
                        choices=["All", "Credit card", "Personal loan", "Savings account", "Money transfers"], 
                        value="All", 
                        label="Filter by Product"
                    )
                ]
            )

if __name__ == "__main__":
    demo.launch()
