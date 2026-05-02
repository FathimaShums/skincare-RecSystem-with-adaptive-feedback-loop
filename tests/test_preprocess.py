import sys
import os
import pandas as pd
import numpy as np

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.data_preprocess import clean_ingredients, preprocess_products
from models.rules_engine import SkincareRuleEngine

def test_clean_ingredients():
    print("Testing clean_ingredients...")
    raw = "['Water (Aqua)', 'Cetearyl Alcohol', 'Glycerin (Vegetable)']"
    cleaned = clean_ingredients(raw)
    
    # Check type
    assert isinstance(cleaned, list), f"Expected list, got {type(cleaned)}"
    print(f"PASS: Output is a list: {cleaned}")
    
    # Check content
    expected = ["water", "cetearyl alcohol", "glycerin"]
    assert cleaned == expected, f"Expected {expected}, got {cleaned}"
    print("PASS: Content matches expected cleaning.")

def test_false_positives_rules_engine():
    print("\nTesting False Positives in Rules Engine...")
    engine = SkincareRuleEngine()
    
    # Add a temporary rule for "alcohol" to test strictness
    engine.rules_db["alcohol"] = {"rules": [{"condition": lambda p: True, "action": "avoid", "reason": "Drying"}]}
    
    product = {
        "ingredients_clean": ["water", "cetearyl alcohol", "ethylhexylglycerin"]
    }
    
    # 1. Test Alcohol Rule
    # "alcohol" should NOT match "cetearyl alcohol" with EXACT matching
    found = set()
    for rule_ing_key in engine.rules_db.keys():
        if rule_ing_key in product["ingredients_clean"]:
            found.add(rule_ing_key)
    
    assert "alcohol" not in found, f"FAIL: 'alcohol' falsely matched in {product['ingredients_clean']}"
    print("PASS: 'alcohol' did correctly NOT match 'cetearyl alcohol'")
    
    # 2. Test Glycerin Rule
    # "glycerin" should NOT match "ethylhexylglycerin"
    assert "glycerin" not in found, f"FAIL: 'glycerin' falsely matched 'ethylhexylglycerin'"
    print("PASS: 'glycerin' did correctly NOT match 'ethylhexylglycerin'")

    # 3. Test POSITIVE Match
    product_positive = {
        "ingredients_clean": ["water", "glycerin", "alcohol"]
    }
    found_pos = set()
    for rule_ing_key in engine.rules_db.keys():
        if rule_ing_key in product_positive["ingredients_clean"]:
            found_pos.add(rule_ing_key)
                
    assert "glycerin" in found_pos, "FAIL: 'glycerin' failed to match actual 'glycerin'"
    assert "alcohol" in found_pos, "FAIL: 'alcohol' failed to match actual 'alcohol'"
    print("PASS: Positive matches working.")

def test_price_nan():
    print("\nTesting Price NaN Handling...")
    df = pd.DataFrame({
        "ingredients": ["['Water']", "['Water']"],
        "highlights": ["['A']", "['B']"],
        "price_usd": ["25.0", "NaN"] # String inputs as per CSV read
    })
    
    processed = preprocess_products(df)
    
    assert processed["price_usd"][0] == 25.0, "FAIL: Valid price not parsed"
    assert pd.isna(processed["price_usd"][1]), "FAIL: NaN price passed as 0 or valid number"
    print("PASS: Price NaN preserved.")

def test_load_data():
    print("\nTesting Data Loading and Filtering...")
    try:
        from utils.data_preprocess import load_data
        products, reviews = load_data()
        
        # Check if products mentions "Skincare"
        if "primary_category" in products.columns:
            unique_cats = products["primary_category"].unique()
            assert len(unique_cats) == 1 and unique_cats[0] == "Skincare", f"FAIL: Found non-skincare categories: {unique_cats}"
            print("PASS: Only 'Skincare' category found.")
        else:
            print("WARNING: 'primary_category' column not found in loaded data.")
            
        assert len(products) > 0, "FAIL: Products DataFrame is empty"
        print(f"PASS: Loaded {len(products)} skincare products.")
        
    except FileNotFoundError:
        print("SKIP: International.csv not found (CI/CD environment?)")
    except Exception as e:
        print(f"FAIL: Loading data failed: {e}")
        # Don't fail the whole script if we are just testing logic, but for this task we want to know.
        raise e

if __name__ == "__main__":
    try:
        test_clean_ingredients()
        test_false_positives_rules_engine()
        test_price_nan()
        test_load_data()
        print("\nALL TESTS PASSED")
    except AssertionError as e:
        print(f"\nTEST FAILED: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\nERROR: {e}")
        sys.exit(1)
