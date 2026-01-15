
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

TARGET_PRODUCTS = [
    "Credit card",
    "Credit card or prepaid card", 
    "Personal loan", 
    "Savings account", 
    "Money transfers", 
    "Money transfer, virtual currency, or money service"
]

# Note: The prompt specifies 5 valid products: "Credit Cards", "Personal Loans", "Savings Accounts", "Money Transfers".
# The CFPB dataset has specific naming conventions that might vary. 
# I will print the unique products first to verify mapping.

def load_data(filepath):
    if not os.path.exists(filepath):
        print(f"Error: File not found at {filepath}")
        print("Please place the 'Full CFPB Dataset' in the data/raw/ directory and name it 'complaints.csv'.")
        return None
    
    print(f"Loading data from {filepath}...")
    # Loading a subset of columns to save memory if needed, but for EDA we might want all
    # CFPB columns often include: 'Product', 'Consumer complaint narrative', etc.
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
    
    plt.figure(figsize=(12, 6))
    top_products = product_counts.head(10)
    sns.barplot(y=top_products.index.tolist(), x=top_products.values, palette="viridis")
    plt.title("Top 10 Products by Complaint Volume")
    plt.xlabel("Number of Complaints")
    plt.ylabel("Product")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "product_distribution.png"))
    print("Saved product_distribution.png")

    # 2. Analysis of Narratives
    print("\n2. Narrative Analysis:")
    # Check for 'Consumer complaint narrative' column
    if 'Consumer complaint narrative' not in df.columns:
        print("Warning: 'Consumer complaint narrative' column not found!")
        return

    num_with_narrative = df['Consumer complaint narrative'].notna().sum()
    num_without_narrative = df['Consumer complaint narrative'].isna().sum()
    
    print(f"Complaints with narrative: {num_with_narrative}")
    print(f"Complaints without narrative: {num_without_narrative}")
    
    # Calculate length (word count) for non-empty narratives
    # We work on a copy to avoid SettingWithCopy warnings on the original df if we were modification it
    narrative_df = df[df['Consumer complaint narrative'].notna()].copy()
    narrative_df['word_count'] = narrative_df['Consumer complaint narrative'].astype(str).apply(lambda x: len(x.split()))
    
    print("\nWord Count Statistics:")
    print(narrative_df['word_count'].describe())
    
    plt.figure(figsize=(10, 5))
    sns.histplot(narrative_df['word_count'], bins=50, kde=True, color='skyblue')
    plt.title("Distribution of Complaint Narrative Lengths (Word Count)")
    plt.xlabel("Word Count")
    plt.xlim(0, 1000) # Limiting x-axis for better visibility as there might be outliers
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "narrative_length_distribution.png"))
    print("Saved narrative_length_distribution.png")

def clean_text(text):
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Remove boilerplate "I am writing to file a complaint..." (Example - adjust based on actual data inspection)
    # For now, we'll keep it simple: remove 'x's used for PII redaction by CFPB? 
    # CFPB often uses "XXXX" for redacted info.
    # text = re.sub(r'x{2,}', '', text) # Optional: remove redaction placeholders if they are noise
    
    # Simple whitespace cleanup
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def preprocess_and_filter(df):
    print("\n--- Preprocessing & Filtering ---")
    
    # 1. Filter by Target Products
    # We need to map the varied CFPB product names to our 5 categories
    # Let's define a mapping or simple filtering logic.
    # The prompt says: Credit cards, Personal Loans, Savings Accounts, Money Transfers.
    
    # Inspecting unique products again to be careful
    # Real CFPB values: 'Credit card', 'Credit card or prepaid card', 'Checking or savings account', 'Money transfer, virtual currency, or money service'
    
    # Let's use a keyword matching approach for robustness, or strict list if we knew exact values.
    # Based on standard CFPB data:
    # "Credit Cards": ['Credit card', 'Credit card or prepaid card', 'Prepaid card']
    # "Personal Loans": ['Payday loan, title loan, or personal loan', 'Consumer Loan', 'Payday loan'] - wait, prompt says "Personal Loans" specifically? 
    # Let's try to be as broad as the category implies but accurate. 
    
    # Given the prompt's specific 5 categories, I will try to map loosely:
    
    def map_product(p):
        p = str(p).lower()
        if 'credit card' in p:
            return 'Credit card'
        if 'personal loan' in p: # Often "Payday loan, title loan, or personal loan" logic
             # If exact match is required:
             return 'Personal loan'
        if 'savings' in p:  # "Checking or savings account" or just "Savings account"
            return 'Savings account'
        if 'money transfer' in p:
             return 'Money transfers'
        return None

    # However, to be strict with the prompt "Include only records for the five specified products",
    # I should check if the dataset strictly uses those names or if I need to map.
    # Let's assume the user wants relevant rows.
    
    # Let's try to filter based on the "Product" column containing key phrases.
    # Filter 1: Product matches
    
    target_map = {
        'Credit card': ['Credit card', 'Credit card or prepaid card'],
        'Personal loan': ['Payday loan, title loan, or personal loan', 'Consumer Loan'],
        'Savings account': ['Checking or savings account', 'Bank account or service', 'Savings'],
        'Money transfers': ['Money transfer, virtual currency, or money service', 'Money transfers']
    }
    
    # Flatten acceptable list
    acceptable_products = []
    for k, v in target_map.items():
        acceptable_products.extend(v)
        
    # But wait, the categories in prompt are simpler.
    # Strategy: Filter for rows where Product is in our naive list, OR contains the keywords.
    # Let's stick to a precise filter if possible, but since I haven't seen the data, I'll allow some flexibility in the script 
    # or print what we are dropping.
    
    # Better approach: 
    # 1. Filter out empty narratives first.
    df_clean = df.dropna(subset=['Consumer complaint narrative']).copy()
    print(f"Rows after removing empty narratives: {len(df_clean)}")
    
    # 2. Filter products. 
    # We will normalize the 'Product' column to our 5 categories.
    
    def categorize_product(val):
        val_lower = str(val).lower()
        if 'credit card' in val_lower:
            return 'Credit card'
        elif 'personal loan' in val_lower or 'consumer loan' in val_lower and 'loan' in val_lower: 
             # Refine "Personal loan" logic? 
             # "Payday loan, title loan, or personal loan" is a common CFPB category.
             return 'Personal loan'
        elif 'savings' in val_lower: # "Checking or savings account"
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
    
    # 3. Clean Text
    print("Cleaning text...")
    df_final['cleaned_narrative'] = df_final['Consumer complaint narrative'].apply(clean_text)
    
    return df_final

if __name__ == "__main__":
    df = load_data(DATA_PATH)
    
    if df is not None:
        perform_eda(df)
        
        processed_df = preprocess_and_filter(df)
        
        # Save
        print(f"\nSaving processed data to {OUTPUT_PATH}...")
        processed_df.to_csv(OUTPUT_PATH, index=False)
        print("Done.")
