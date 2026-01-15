
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re

# Set plot style
sns.set_theme(style="whitegrid")

# Configuration
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(SCRIPT_DIR, "..", "data", "raw", "complaints.csv")
OUTPUT_PATH = os.path.join(SCRIPT_DIR, "..", "data", "processed", "filtered_complaints.csv")
PLOT_DIR = os.path.join(SCRIPT_DIR, "..", "notebooks")

# Ensure plot dir exists
if not os.path.exists(PLOT_DIR):
    os.makedirs(PLOT_DIR)

TARGET_PRODUCTS = [
    "Credit card",
    "Credit card or prepaid card", 
    "Personal loan", 
    "Savings account", 
    "Money transfers", 
    "Money transfer, virtual currency, or money service"
]

def load_data(filepath):
    if not os.path.exists(filepath):
        print(f"Error: File not found at {filepath}")
        return None
    
    print(f"Loading data from {filepath}...")
    try:
        df = pd.read_csv(filepath, low_memory=False)
        print(f"Data loaded successfully. Shape: {df.shape}")
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def perform_eda(df):
    print("\n--- Exploratory Data Analysis ---")
    
    # 1. Distribution of Products
    print("\n1. Top 10 Products by Complaint Volume:")
    product_counts = df['Product'].value_counts()
    print(product_counts.head(10))
    
    try:
        plt.figure(figsize=(12, 6))
        # Convert to list to avoid index issues
        top_products = product_counts.head(10)
        sns.barplot(y=top_products.index.tolist(), x=top_products.values, palette="viridis")
        plt.title("Top 10 Products by Complaint Volume")
        plt.xlabel("Number of Complaints")
        plt.ylabel("Product")
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, "product_distribution.png"))
        print("Saved product_distribution.png")
    except Exception as e:
        print(f"Product plot failed: {e}")

    # 2. Analysis of Narratives
    print("\n2. Narrative Analysis:")
    if 'Consumer complaint narrative' not in df.columns:
        print("Warning: 'Consumer complaint narrative' column not found!")
        return

    num_with_narrative = df['Consumer complaint narrative'].notna().sum()
    num_without_narrative = df['Consumer complaint narrative'].isna().sum()
    
    print(f"Complaints with narrative: {num_with_narrative}")
    print(f"Complaints without narrative: {num_without_narrative}")
    
    narrative_df = df[df['Consumer complaint narrative'].notna()].copy()
    narrative_df['word_count'] = narrative_df['Consumer complaint narrative'].astype(str).apply(lambda x: len(x.split()))
    
    print("\nWord Count Statistics:")
    print(narrative_df['word_count'].describe())
    
    try:
        plt.figure(figsize=(10, 5))
        # Convert to list
        word_counts = narrative_df['word_count'].tolist()
        sns.histplot(word_counts, bins=50, kde=True, color='skyblue')
        plt.title("Distribution of Complaint Narrative Lengths (Word Count)")
        plt.xlabel("Word Count")
        plt.xlim(0, 1000) 
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, "narrative_length_distribution.png"))
        print("Saved narrative_length_distribution.png")
    except Exception as e:
        print(f"Narrative plot failed: {e}")

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'x{2,}', '', text) 
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess_and_filter(df):
    print("\n--- Preprocessing & Filtering ---")
    
    df_clean = df.dropna(subset=['Consumer complaint narrative']).copy()
    print(f"Rows after removing empty narratives: {len(df_clean)}")
    
    def categorize_product(val):
        val_lower = str(val).lower()
        if 'credit card' in val_lower:
            return 'Credit card'
        elif 'personal loan' in val_lower or 'consumer loan' in val_lower or 'payday loan' in val_lower: 
             return 'Personal loan'
        elif 'savings' in val_lower: 
            return 'Savings account'
        elif 'money transfer' in val_lower:
            return 'Money transfers'
        else:
            return 'Other'

    df_clean['mapped_product'] = df_clean['Product'].apply(categorize_product)
    
    msg_columns = df_clean['mapped_product'].value_counts()
    print("\nMapped Product Counts (before filtering 'Other'):")
    print(msg_columns)
    
    df_final = df_clean[df_clean['mapped_product'] != 'Other'].copy()
    print(f"Rows after filtering products: {len(df_final)}")
    
    print("Cleaning text...")
    df_final['cleaned_narrative'] = df_final['Consumer complaint narrative'].apply(clean_text)
    
    # Ensure processed dir exists
    out_dir = os.path.dirname(OUTPUT_PATH)
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    return df_final

if __name__ == "__main__":
    df = load_data(DATA_PATH)
    
    if df is not None:
        try:
            perform_eda(df)
        except Exception as e:
            print(f"EDA failed: {e}")
        
        try:
            processed_df = preprocess_and_filter(df)
            print(f"\nSaving processed data to {OUTPUT_PATH}...")
            processed_df.to_csv(OUTPUT_PATH, index=False)
            print("Done.")
        except Exception as e:
            print(f"Processing failed: {e}")
