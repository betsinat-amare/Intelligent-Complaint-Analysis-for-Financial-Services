import pandas as pd
import os
import random
from datetime import datetime, timedelta

# Configuration
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data", "raw")
OUTPUT_FILE = os.path.join(DATA_DIR, "complaints.csv")

def generate_dummy_data(n=100):
    print(f"Generating {n} dummy complaints...")
    
    products = [
        "Credit card or prepaid card",
        "Payday loan, title loan, or personal loan",
        "Checking or savings account",
        "Money transfer, virtual currency, or money service"
    ]
    
    narratives = [
        "I was charged an unexpected fee on my account.",
        "The interest rate applied is higher than what was agreed.",
        "I tried to transfer money but it never arrived.",
        "My card was declined multiple times despite having funds.",
        "Customer service was rude and did not help resolve my issue.",
        "I want to dispute a transaction that I did not authorize.",
        "The app keeps crashing when I try to view my balance.",
        "They closed my account without any prior notice.",
        "I have been waiting for my refund for over a month.",
        "The terms and conditions were confusing and misleading."
    ]
    
    data = []
    for i in range(n):
        row = {
            "Complaint ID": f"ID-{10000+i}",
            "Product": random.choice(products),
            "Consumer complaint narrative": random.choice(narratives) + " " + random.choice(narratives),
            "Company": "CrediTrust Financial",
            "Date received": (datetime.now() - timedelta(days=random.randint(0, 365))).strftime("%Y-%m-%d"),
            "State": "NY"
        }
        data.append(row)
        
    df = pd.DataFrame(data)
    
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Dummy data saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    generate_dummy_data(200)
