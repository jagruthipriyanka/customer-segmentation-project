"""
Customer Data Generator
=======================
Generates a realistic synthetic customer dataset for segmentation analysis.
Features include demographics, purchase behavior, and spending patterns.
"""

import numpy as np
import pandas as pd
import os

def generate_customer_data(n_customers=500, random_state=42):
    """
    Generate synthetic customer data with realistic distributions.
    
    Parameters:
        n_customers (int): Number of customers to generate
        random_state (int): Random seed for reproducibility
    
    Returns:
        pd.DataFrame: Customer dataset
    """
    np.random.seed(random_state)
    
    # --- Customer IDs ---
    customer_ids = [f"CUST-{str(i).zfill(4)}" for i in range(1, n_customers + 1)]
    
    # --- Demographics ---
    ages = np.random.normal(loc=38, scale=12, size=n_customers).astype(int)
    ages = np.clip(ages, 18, 70)
    
    genders = np.random.choice(['Male', 'Female'], size=n_customers, p=[0.48, 0.52])
    
    # --- Income (correlated with age to some degree) ---
    base_income = 20000 + (ages - 18) * 800
    income_noise = np.random.normal(0, 15000, size=n_customers)
    annual_income = (base_income + income_noise).astype(int)
    annual_income = np.clip(annual_income, 15000, 140000)
    
    # --- Create customer archetypes for realistic clusters ---
    # Assign each customer to a hidden archetype
    archetype_probs = [0.30, 0.25, 0.25, 0.20]
    archetypes = np.random.choice(
        ['budget', 'loyal', 'occasional', 'trendsetter'],
        size=n_customers,
        p=archetype_probs
    )
    
    spending_scores = np.zeros(n_customers)
    purchase_frequency = np.zeros(n_customers)
    avg_order_value = np.zeros(n_customers)
    days_since_last = np.zeros(n_customers)
    
    for i in range(n_customers):
        if archetypes[i] == 'budget':
            # Budget-conscious: low spending score, low frequency
            spending_scores[i] = np.random.normal(25, 10)
            purchase_frequency[i] = np.random.normal(8, 4)
            avg_order_value[i] = np.random.normal(30, 12)
            days_since_last[i] = np.random.normal(60, 25)
            
        elif archetypes[i] == 'loyal':
            # High-value loyalists: high everything
            spending_scores[i] = np.random.normal(80, 8)
            purchase_frequency[i] = np.random.normal(35, 8)
            avg_order_value[i] = np.random.normal(120, 30)
            days_since_last[i] = np.random.normal(10, 6)
            
        elif archetypes[i] == 'occasional':
            # Occasional big spenders: low frequency, high order value
            spending_scores[i] = np.random.normal(55, 12)
            purchase_frequency[i] = np.random.normal(6, 3)
            avg_order_value[i] = np.random.normal(200, 50)
            days_since_last[i] = np.random.normal(45, 20)
            
        else:  # trendsetter
            # Young trendsetters: moderate spending, high frequency
            spending_scores[i] = np.random.normal(65, 10)
            purchase_frequency[i] = np.random.normal(25, 7)
            avg_order_value[i] = np.random.normal(60, 20)
            days_since_last[i] = np.random.normal(15, 8)
            # Override age to be younger
            ages[i] = np.random.randint(18, 32)
    
    # Clip values to realistic ranges
    spending_scores = np.clip(spending_scores, 1, 100).astype(int)
    purchase_frequency = np.clip(purchase_frequency, 1, 60).astype(int)
    avg_order_value = np.clip(avg_order_value, 10, 400).round(2)
    days_since_last = np.clip(days_since_last, 1, 120).astype(int)
    
    # --- Total Spend (derived) ---
    total_spend = (purchase_frequency * avg_order_value * np.random.uniform(0.8, 1.2, n_customers)).round(2)
    
    # --- Product Category Preference ---
    categories = ['Electronics', 'Fashion', 'Groceries', 'Home & Garden', 
                   'Sports', 'Beauty', 'Books', 'Toys']
    
    category_prefs = []
    for i in range(n_customers):
        if archetypes[i] == 'budget':
            cat = np.random.choice(['Groceries', 'Home & Garden', 'Books'], p=[0.5, 0.3, 0.2])
        elif archetypes[i] == 'loyal':
            cat = np.random.choice(['Electronics', 'Fashion', 'Beauty'], p=[0.4, 0.35, 0.25])
        elif archetypes[i] == 'occasional':
            cat = np.random.choice(['Electronics', 'Home & Garden', 'Sports'], p=[0.45, 0.3, 0.25])
        else:
            cat = np.random.choice(['Fashion', 'Beauty', 'Electronics', 'Sports'], p=[0.35, 0.3, 0.2, 0.15])
        category_prefs.append(cat)
    
    # --- Build DataFrame ---
    df = pd.DataFrame({
        'CustomerID': customer_ids,
        'Age': ages,
        'Gender': genders,
        'Annual_Income': annual_income,
        'Spending_Score': spending_scores,
        'Purchase_Frequency': purchase_frequency,
        'Avg_Order_Value': avg_order_value,
        'Days_Since_Last_Purchase': days_since_last,
        'Total_Spend': total_spend,
        'Product_Category_Preference': category_prefs
    })
    
    return df


def main():
    """Generate and save customer data."""
    print("=" * 60)
    print("  CUSTOMER DATA GENERATOR")
    print("=" * 60)
    
    # Create data directory
    os.makedirs('data', exist_ok=True)
    
    # Generate data
    print("\n[1/3] Generating synthetic customer data (500 customers)...")
    df = generate_customer_data(n_customers=500)
    
    # Save to CSV
    output_path = os.path.join('data', 'customers.csv')
    df.to_csv(output_path, index=False)
    print(f"[2/3] Data saved to: {output_path}")
    
    # Print summary
    print(f"[3/3] Dataset summary:")
    print(f"  - Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"  - Columns: {', '.join(df.columns.tolist())}")
    print(f"\n  First 5 rows:")
    print(df.head().to_string(index=False))
    
    print(f"\n  Descriptive Statistics:")
    print(df.describe().round(2).to_string())
    
    print(f"\n  Gender Distribution:")
    print(df['Gender'].value_counts().to_string())
    
    print(f"\n  Category Preferences:")
    print(df['Product_Category_Preference'].value_counts().to_string())
    
    print("\n" + "=" * 60)
    print("  Data generation complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()
