
import sys
import os
import pandas as pd

# Ensure src is in path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(SCRIPT_DIR, "..", "src")
sys.path.append(SRC_DIR)

from rag_pipeline import RAGPipeline

def evaluate_pipeline():
    print("Initializing RAG Pipeline for Evaluation...")
    try:
        rag = RAGPipeline(use_local_llm=True)
    except Exception as e:
        print(f"Error initializing: {e}")
        return

    questions = [
        "What are the most common complaints about Credit Cards?",
        "Why are customers unhappy with Personal Loans?",
        "Do people complain about hidden fees in Savings Accounts?",
        "What are the issues with Money Transfers?",
        "Are there any complaints about customer service rudeness?"
    ]
    
    results = []
    
    print("\nStarting Evaluation...")
    for q in questions:
        print(f"Querying: {q}")
        response = rag.query(q)
        answer = response['result']
        sources = response['source_documents']
        
        # Determine product from source metadata if possible, or just list first source
        source_excerpt = ""
        if sources:
            s = sources[0]
            source_excerpt = f"[{s.metadata.get('product_category')}] {s.page_content[:100]}..."
            
        results.append({
            "Question": q,
            "Generated Answer": answer,
            "Retrieved Source (Top 1)": source_excerpt,
            "Quality Score": "N/A", # To be filled manually
            "Comments": ""
        })
        
    # Save to Markdown
    df = pd.DataFrame(results)
    md_table = df.to_markdown(index=False)
    
    report_path = os.path.join(SCRIPT_DIR, "evaluation_report.md")
    with open(report_path, "w") as f:
        f.write("# RAG Pipeline Evaluation\n\n")
        f.write(md_table)
        
    print(f"\nEvaluation complete. Report saved to {report_path}")
    print(md_table)

if __name__ == "__main__":
    evaluate_pipeline()
