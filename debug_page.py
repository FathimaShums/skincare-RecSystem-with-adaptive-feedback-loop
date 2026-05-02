
import streamlit as st
import pandas as pd
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from utils.data_preprocess import load_data, preprocess_products
from models.rules_engine import SkincareRuleEngine

st.set_page_config(layout="wide")
st.title("Debug Data Loading")

def debug_real_data():
    st.write("Loading data...")
    products, reviews = load_data()
    st.write("Preprocessing products...")
    products = preprocess_products(products)
    
    # Pick a product we know has ingredients (e.g., from the CSV view earlier)
    # Row 57 has "Watermelon Glow PHA + BHA Pore-Tight Toner" which has Salicylic Acid
    target_name = "Watermelon Glow PHA + BHA Pore-Tight Toner"
    target = products[products["product_name"].str.contains("Watermelon Glow PHA", case=False, na=False)].iloc[0]
    
    st.header(f"Product: {target['product_name']}")
    st.text(f"Raw Ingredients: {target['ingredients']}")
    st.text(f"Clean Ingredients Type: {type(target['ingredients_clean'])}")
    st.text(f"Clean Ingredients Value: {target['ingredients_clean']}")
    
    engine = SkincareRuleEngine()
    profile = {
        "skin_type": "oily",
        "concerns": ["acne", "pores"],
        "conditions": ["acne_prone"]
    }
    
    st.subheader("Evaluation Result")
    res = engine.evaluate(target, profile)
    st.json(res)

    # Check matches manually
    st.subheader("Manual Rule Check")
    ing_string = target["ingredients_clean"]
    if hasattr(ing_string, "lower"):
        ing_string = ing_string.lower()
        
    checks = {}
    for key in ["salicylic acid", "glycerin", "hyaluronic acid"]:
        checks[key] = key in ing_string
    st.write(checks)

if __name__ == "__main__":
    debug_real_data()
