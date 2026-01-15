# Intelligent Complaint Analysis for Financial Services

## Project Overview
This project aims to build a RAG-powered chatbot to analyze customer feedback for CrediTrust Financial. The tool transforms raw, unstructured complaint data into actionable insights for internal stakeholders.

## Structure
- `data/`: Contains raw and processed data.
- `notebooks/`: Jupyter notebooks for EDA and experimentation.
- `src/`: Source code for the application.
- `vector_store/`: Persistent vector database (ChromaDB/FAISS).
- `app.py`: Gradio/Streamlit application entry point.

## Setup
1. **Data Requirement**:
   - Place the full CFPB dataset (CSV) in `data/raw/complaints.csv`.
   - Ensure you have the necessary write permissions.

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the EDA and Vector Store creation:
   ```bash
   python notebooks/01_eda.py
   python notebooks/02_create_vector_store.py
   ```
4. Run the application:
   ```bash
   python app.py
   ```
