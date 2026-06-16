
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from models.rules_engine import SkincareRuleEngine

@pytest.fixture
def engine():
    return SkincareRuleEngine()


def test_dry_skin_glycerin_boost(engine):
    """Glycerin should boost score for dry/dehydrated skin."""
    product = {"product_name": "Hydra Cream", "ingredients_clean": ["water", "glycerin", "carbomer"]}
    profile = {"skin_type": "dry", "concerns": ["dehydration"], "conditions": []}
    res = engine.evaluate(product, profile)
    assert res["score_modifier"] > 0, f"Expected boost, got {res['score_modifier']}"


def test_pregnancy_retinol_contraindication(engine):
    """Retinol must be hard-blocked (score < -100) when pregnancy condition is set."""
    product = {"product_name": "Anti-Aging Serum", "ingredients_clean": ["water", "retinol", "preservative"]}
    profile = {"skin_type": "dry", "concerns": ["aging"], "conditions": ["pregnancy"]}
    res = engine.evaluate(product, profile)
    assert res["score_modifier"] < -100, f"Expected contraindication (<-100), got {res['score_modifier']}"
    assert any("CONTRAINDICATED" in w for w in res["warnings"]), "Expected CONTRAINDICATED warning"


def test_rosacea_glycolic_acid_warning(engine):
    """Glycolic Acid should be penalized for rosacea/sensitive skin."""
    product = {"product_name": "Peel Toner", "ingredients_clean": ["water", "glycolic acid"]}
    profile = {"skin_type": "sensitive", "concerns": [], "conditions": ["rosacea"]}
    res = engine.evaluate(product, profile)
    assert res["score_modifier"] < 0, f"Expected penalty, got {res['score_modifier']}"
    assert len(res["warnings"]) > 0, "Expected at least one warning"


def test_acne_salicylic_acid_strong_boost(engine):
    """Salicylic Acid should be strongly boosted for oily/acne-prone skin."""
    product = {"product_name": "Acne Foam", "ingredients_clean": ["water", "salicylic acid"]}
    profile = {"skin_type": "oily", "concerns": ["acne"], "conditions": ["acne_prone"]}
    res = engine.evaluate(product, profile)
    assert res["score_modifier"] >= 2.0, f"Expected strong boost (>=2.0), got {res['score_modifier']}"


# Keep original script runner for manual use
def run_tests():
    eng = SkincareRuleEngine()
    test_dry_skin_glycerin_boost(eng)
    test_pregnancy_retinol_contraindication(eng)
    test_rosacea_glycolic_acid_warning(eng)
    test_acne_salicylic_acid_strong_boost(eng)
    print("All rules engine tests passed ✅")

if __name__ == "__main__":
    run_tests()
