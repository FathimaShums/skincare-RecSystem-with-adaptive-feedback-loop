
import sys, os
import pandas as pd
from utils.data_preprocess import load_data, preprocess_products
from models.rules_engine import SkincareRuleEngine

def debug_real_data():
    print("Loading data...")
    products, reviews = load_data()
    print("Preprocessing products...")
    products = preprocess_products(products)
    
    # Pick a product we know has ingredients (e.g., from the CSV view earlier)
    # Row 57 has "Watermelon Glow PHA + BHA Pore-Tight Toner" which has Salicylic Acid
    target_name = "Watermelon Glow PHA + BHA Pore-Tight Toner"
    target = products[products["product_name"].str.contains("Watermelon Glow PHA", case=False, na=False)].iloc[0]
    
    print(f"\n--- Debugging Product: {target['product_name']} ---")
    print(f"Raw Ingredients: {target['ingredients']}")
    print(f"Clean Ingredients Type: {type(target['ingredients_clean'])}")
    print(f"Clean Ingredients Value: {target['ingredients_clean']}")
    
    engine = SkincareRuleEngine()
    profile = {
        "skin_type": "oily",
        "concerns": ["acne", "pores"],
        "conditions": ["acne_prone"]
    }
    
    print("\n--- Running Evaluation ---")
    res = engine.evaluate(target, profile)
    print(f"Score Modifier: {res['score_modifier']}")
    print(f"Messages: {res['messages']}")
    print(f"Warnings: {res['warnings']}")

    # Check matches manually
    print("\n--- Manual Rule Check ---")
    ing_string = target["ingredients_clean"]
    if hasattr(ing_string, "lower"):
        ing_string = ing_string.lower()
        
    for key in ["salicylic acid", "glycerin", "hyaluronic acid"]:
        found = key in ing_string
        print(f"Checking for key '{key}': {found}")

if __name__ == "__main__":
    debug_real_data()
