import pandas as pd

try:
    df = pd.read_csv("data/products.csv")
    print("Unique Secondary Categories:")
    print(df["secondary_category"].dropna().unique())
    print("\nUnique Tertiary Categories:")
    print(df["tertiary_category"].dropna().unique())
except Exception as e:
    print(e)
