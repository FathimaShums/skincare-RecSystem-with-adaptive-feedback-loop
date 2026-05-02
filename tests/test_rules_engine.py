
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.rules_engine import SkincareRuleEngine

def run_tests():
    engine = SkincareRuleEngine()
    
    print("--- Test 1: Dry Skin & Glycerin ---")
    product_p1 = {"product_name": "Hydra Cream", "ingredients_clean": ["water", "glycerin", "carbomer"]}
    profile_p1 = {"skin_type": "dry", "concerns": ["dehydration"], "conditions": []}
    res = engine.evaluate(product_p1, profile_p1)
    print(f"Score Modifier: {res['score_modifier']}")
    print(f"Messages: {res['messages']}")
    assert res["score_modifier"] > 0, "Glycerin should boost score for dry skin"
    print("✅ PASS\n")

    print("--- Test 2: Pregnancy & Retinol (Contraindication) ---")
    product_p2 = {"product_name": "Anti-Aging Serum", "ingredients_clean": ["water", "retinol", "preservative"]}
    profile_p2 = {"skin_type": "dry", "concerns": ["aging"], "conditions": ["pregnancy"]}
    res = engine.evaluate(product_p2, profile_p2)
    print(f"Score Modifier: {res['score_modifier']}")
    print(f"Warnings: {res['warnings']}")
    assert res["score_modifier"] < -100, "Retinol should be strictly penalized for pregnancy"
    print("✅ PASS\n")
    
    print("--- Test 3: Rosacea & Glycolic Acid (Warning) ---")
    product_p3 = {"product_name": "Peel Toner", "ingredients_clean": ["water", "glycolic acid"]}
    profile_p3 = {"skin_type": "sensitive", "concerns": [], "conditions": ["rosacea"]}
    res = engine.evaluate(product_p3, profile_p3)
    print(f"Score Modifier: {res['score_modifier']}")
    print(f"Warnings: {res['warnings']}")
    assert res["score_modifier"] < 0, "Glycolic Acid should be penalized for rosacea"
    print("✅ PASS\n")

    print("--- Test 4: Acne & Salicylic Acid (Strong Match) ---")
    product_p4 = {"product_name": "Acne Foam", "ingredients_clean": ["water", "salicylic acid"]}
    profile_p4 = {"skin_type": "oily", "concerns": ["acne"], "conditions": ["acne_prone"]}
    res = engine.evaluate(product_p4, profile_p4)
    print(f"Score Modifier: {res['score_modifier']}")
    print(f"Messages: {res['messages']}")
    assert res["score_modifier"] >= 2.0, "Salicylic Acid should be strongly boosted for acne"
    print("✅ PASS\n")

if __name__ == "__main__":
    run_tests()
