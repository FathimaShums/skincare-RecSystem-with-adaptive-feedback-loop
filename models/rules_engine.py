
import re

class SkincareRuleEngine:
    def __init__(self):
        # Database of ingredient rules as defined in the user request
        self.rules_db = {
            # TIER 1: PRIMARY HYDRATION & BARRIER REPAIR
            "glycerin": {
                "id": "GLY-001",
                "rules": [
                    {"condition": lambda p: p["skin_type"] == "dry", "action": "boost", "reason": "Superior hydration for dry skin"},
                    {"condition": lambda p: p["skin_type"] == "oily", "action": "neutral", "reason": "Safe but high concentrations might be sticky"},
                    {"condition": lambda p: p["skin_type"] == "sensitive", "action": "boost", "reason": "Protects against irritation"},
                    {"condition": lambda p: "dehydration" in p["concerns"], "action": "boost", "reason": "Moisture reservoir"},
                    {"condition": lambda p: "barrier_damage" in p["concerns"], "action": "boost", "reason": "Maintains lipid state"}
                ]
            },
            "sodium hyaluronate": {
                "id": "SH-002",
                "rules": [
                    {"condition": lambda p: p["skin_type"] == "dry", "action": "boost", "reason": "Excellent surface hydrator"},
                    {"condition": lambda p: "dehydration" in p["concerns"], "action": "boost", "reason": "Binds 1000x water"},
                    {"condition": lambda p: "fine_lines" in p["concerns"], "action": "boost", "reason": "Plumps wrinkles"}
                ]
            },
             "hyaluronic acid": { # Alias for coverage
                "id": "SH-002-ALT",
                "rules": [
                    {"condition": lambda p: p["skin_type"] == "dry", "action": "boost", "reason": "Excellent surface hydrator"},
                    {"condition": lambda p: "dehydration" in p["concerns"], "action": "boost", "reason": "Binds 1000x water"},
                ]
            },
            "ceramide": { # Catch-all for Ceramide NP, AP, EOP etc.
                "id": "CER-003",
                "rules": [
                    {"condition": lambda p: p["skin_type"] == "dry", "action": "strong_boost", "reason": "Essential lipid replacement"},
                    {"condition": lambda p: "barrier_damage" in p["concerns"], "action": "strong_boost", "reason": "Critical for barrier reconstruction"},
                    {"condition": lambda p: "sensitive" in p["skin_type"] or "rosacea" in p["conditions"], "action": "boost", "reason": "Reduces reactivity"},
                    {"condition": lambda p: p["skin_type"] == "oily", "action": "neutral", "reason": "Safe if not heavy"}
                ]
            },
            "panthenol": {
                "id": "PAN-004",
                "rules": [
                    {"condition": lambda p: "sensitive" in p["skin_type"] or "rosacea" in p["conditions"], "action": "strong_boost", "reason": "Anti-inflammatory support"},
                    {"condition": lambda p: "barrier_damage" in p["concerns"], "action": "boost", "reason": "Supports lipid synthesis"},
                    {"condition": lambda p: p["skin_type"] == "dry", "action": "boost", "reason": "Humectant"}
                ]
            },
            "squalane": {
                "id": "SQU-005",
                "rules": [
                     {"condition": lambda p: p["skin_type"] == "dry", "action": "boost", "reason": "Prevents TEWL without heaviness"},
                     {"condition": lambda p: "acne_prone" in p["conditions"] or p["skin_type"] == "oily", "action": "safe", "reason": "Fungal acne safe, non-comedogenic"},
                     {"condition": lambda p: "dehydration" in p["concerns"], "action": "boost", "reason": "Emollient"}
                ]
            },

            # TIER 2: CHEMICAL EXFOLIANTS & ACTIVES
            "salicylic acid": {
                "id": "SA-006",
                "rules": [
                    {"condition": lambda p: p["skin_type"] == "oily" or "acne_prone" in p["conditions"], "action": "strong_boost", "reason": "Gold standard for oil/acne"},
                    {"condition": lambda p: "blackheads" in p["concerns"], "action": "strong_boost", "reason": "Decreases blackhead density"},
                    {"condition": lambda p: "rosacea" in p["conditions"] or p["skin_type"] == "sensitive", "action": "avoid", "reason": "Irritation risk"},
                    {"condition": lambda p: "pregnancy" in p["conditions"], "action": "avoid_high_conc", "reason": "Doctors recommend caution >2% (though topical usually safe, rule suggests caution)"}, # Refined to caution
                    {"condition": lambda p: p["skin_type"] == "dry", "action": "caution", "reason": "Can be drying"}
                ]
            },
            "lactic acid": {
                "id": "LA-007",
                "rules": [
                    {"condition": lambda p: p["skin_type"] == "dry", "action": "boost", "reason": "Hydrating exfoliant"},
                    {"condition": lambda p: "texture" in p["concerns"] or "dullness" in p["concerns"], "action": "boost", "reason": "Gentle daily exfoliation"},
                    {"condition": lambda p: "sensitive" in p["skin_type"], "action": "prefer_over_glycolic", "reason": "Gentler than glycolic"},
                    {"condition": lambda p: "rosacea" in p["conditions"], "action": "caution", "reason": "Safer than glycolic but still active"}
                ]
            },
            "glycolic acid": {
                "id": "GA-008",
                "rules": [
                    {"condition": lambda p: "aging" in p["concerns"] or "wrinkles" in p["concerns"], "action": "strong_boost", "reason": "Superior collagen boosting"},
                    {"condition": lambda p: "pigmentation" in p["concerns"], "action": "boost", "reason": "Fades PIH"},
                    {"condition": lambda p: "rosacea" in p["conditions"] or "sensitive" in p["skin_type"], "action": "avoid", "reason": "High irritation potential"}
                ]
            },
            "niacinamide": {
                "id": "NIA-009",
                "rules": [
                    {"condition": lambda p: p["skin_type"] == "oily" or "acne_prone" in p["conditions"], "action": "strong_boost", "reason": "Sebum regulating"},
                    {"condition": lambda p: "barrier_damage" in p["concerns"], "action": "boost", "reason": "Increases ceramide synthesis"},
                    {"condition": lambda p: "redness" in p["concerns"] or "rosacea" in p["conditions"], "action": "boost", "reason": "Anti-inflammatory"},
                    {"condition": lambda p: "pigmentation" in p["concerns"], "action": "boost", "reason": "Inhibits melanosome transfer"}
                ]
            },
            "ascorbic acid": {
                "id": "VC-010",
                "rules": [
                    {"condition": lambda p: "pigmentation" in p["concerns"] or "dullness" in p["concerns"], "action": "strong_boost", "reason": "Inhibits tyrosinase"},
                    {"condition": lambda p: "aging" in p["concerns"], "action": "boost", "reason": "Collagen boosting"},
                    {"condition": lambda p: "sensitive" in p["skin_type"], "action": "caution", "reason": "Tingling possible at high %"}
                ]
            },
            "retinol": {
                "id": "RET-011",
                "rules": [
                    {"condition": lambda p: "aging" in p["concerns"] or "wrinkles" in p["concerns"], "action": "strong_boost", "reason": "Gold standard OTC anti-aging"},
                    {"condition": lambda p: "acne_prone" in p["conditions"], "action": "boost", "reason": "Normalizes keratinization"},
                    {"condition": lambda p: "pregnancy" in p["conditions"], "action": "contraindicate", "reason": "Teratogen risk - ABSOLUTE CONTRAINDICATION"},
                    {"condition": lambda p: "sensitive" in p["skin_type"] or "rosacea" in p["conditions"], "action": "caution", "reason": "Irritation potential"}
                ]
            },
            "bakuchiol": {
                 "id": "BAK-013",
                 "rules": [
                     {"condition": lambda p: "pregnancy" in p["conditions"], "action": "boost", "reason": "Safe retinol alternative"},
                     {"condition": lambda p: "sensitive" in p["skin_type"] and ("aging" in p["concerns"] or "acne" in p["concerns"]), "action": "strong_boost", "reason": "No retinol-like side effects"}
                 ]
            },
             "azelaic acid": {
                "id": "AZ-014",
                "rules": [
                    {"condition": lambda p: "rosacea" in p["conditions"] or "redness" in p["concerns"], "action": "strong_boost", "reason": "Gold standard for rosacea"},
                    {"condition": lambda p: "acne_prone" in p["conditions"], "action": "boost", "reason": "Antibacterial + anti-inflammatory"},
                    {"condition": lambda p: "pigmentation" in p["concerns"], "action": "boost", "reason": "Tyrosinase inhibitor"}
                ]
            },

            # TIER 3: BOTANICALS & OTHERS
            "green tea": {
                "id": "GT-015",
                "rules": [
                    {"condition": lambda p: "acne_prone" in p["conditions"], "action": "boost", "reason": "Reduces sebum & inflammation"},
                    {"condition": lambda p: "rosacea" in p["conditions"], "action": "boost", "reason": "Anti-inflammatory"},
                    {"condition": lambda p: "anti_aging" in p["concerns"], "action": "boost", "reason": "Antioxidant protection"}
                ]
            },
            "tea tree": { # Common acne ingredient
                 "id": "TT-001",
                 "rules": [
                     {"condition": lambda p: "acne_prone" in p["conditions"], "action": "boost", "reason": "Antibacterial"},
                     {"condition": lambda p: "sensitive" in p["skin_type"], "action": "caution", "reason": "Can be irritating"}
                 ]
            },
            "centella": { # Centella Asiatica / Cica
                 "id": "CICA-001",
                 "rules": [
                     {"condition": lambda p: "sensitive" in p["skin_type"] or "redness" in p["concerns"], "action": "strong_boost", "reason": "Soothing & healing"},
                     {"condition": lambda p: "barrier_damage" in p["concerns"], "action": "boost", "reason": "Promotes healing"}
                 ]
            },
            "snail secretion filtrate": {
                 "id": "SNAIL-001",
                 "rules": [
                     {"condition": lambda p: "dehydration" in p["concerns"] or "sensitive" in p["skin_type"], "action": "boost", "reason": "Hydrating & repairing"},
                     {"condition": lambda p: "acne_prone" in p["conditions"], "action": "boost", "reason": "Heals blemishes"}
                 ]
            },
            "sunflower seed oil": { # Non-comedogenic oil
                 "id": "SUN-001",
                 "rules": [
                     {"condition": lambda p: "barrier_damage" in p["concerns"], "action": "boost", "reason": "Rich in linoleic acid (repairing)"},
                     {"condition": lambda p: "acne_prone" in p["conditions"], "action": "safe", "reason": "Generally safe oil"}
                 ]
            }
        }

    def _normalize_ingredients(self, ingredient_list):
        """Normalize ingredient names to match database keys."""
        normalized = []
        for ing in ingredient_list:
            ing_lower = ing.lower()
            matched = False
            for key in self.rules_db.keys():
                if key in ing_lower: # Simple substring match for now (e.g. "ceramide np" matches "ceramide")
                    normalized.append(key)
                    matched = True
                    break # Stop after first match to prioritize specific keys if needed
            if not matched:
                normalized.append(ing_lower)
        return normalized

    def evaluate(self, product, user_profile):
        """
        Evaluate a product against user profile using the rules.
        Returns a dictionary with score_modifier, warnings, and messages.
        """
        score_modifier = 0
        warnings = []
        messages = []
        
        # Unpack user profile for easier access in lambdas
        profile_context = {
            "skin_type": user_profile.get("skin_type", "normal"),
            "concerns": user_profile.get("concerns", []),
            "conditions": user_profile.get("conditions", []) # pregnancy, rosacea, acne_prone, etc.
        }
        
        # Auto-map UI "Acne" concern to internal "acne_prone" condition
        # This ensures rules for "acne_prone" (like Salicylic Acid) are triggered
        if "Acne" in profile_context["concerns"] and "acne_prone" not in profile_context["conditions"]:
            profile_context["conditions"].append("acne_prone")

        # Normalize product ingredients to find matches
        # Input can be a string (joined ingredients) or list
        # data_preprocess.py now returns a list, but we handle both for safety
        product_ingredients = product.get("ingredients_clean", [])
        if isinstance(product_ingredients, str):
             # Legacy fallback or if someone passes raw string
             product_ingredients = [product_ingredients] 
        
        # Iterate through ALL rule keys and check if they exist in the product
        found_ingredients = set()
        
        # Normalize ingredients to ensure we catch variations
        # e.g. "Simmondsia Chinensis (Jojoba) Seed Oil" -> "jojoba oil" (if rule exists)
        normalized_product_ingredients = self._normalize_ingredients(product_ingredients)
        
        for rule_ing_key in self.rules_db.keys():
            # Check normalized list
            if rule_ing_key in normalized_product_ingredients:
                 found_ingredients.add(rule_ing_key)
            # Also check raw list just in case of exact match preference
            elif rule_ing_key in product_ingredients:
                 found_ingredients.add(rule_ing_key)
        
        # DEBUG: Print findings for a specific product or general
        # if "niacinamide" in found_ingredients or "cryo rubber" in product.get("product_name", "").lower():
        #      print(f"[DEBUG] Product: {product.get('product_name')}")
        #      print(f"[DEBUG] Profile: {profile_context}")
        #      print(f"[DEBUG] Ingredients Found: {found_ingredients}")

        for ing_key in found_ingredients:
            rule_data = self.rules_db[ing_key]
            
            for rule in rule_data["rules"]:
                try:
                    if rule["condition"](profile_context):
                        action = rule["action"]
                        reason = rule["reason"]
                        
                        if action == "strong_boost":
                            score_modifier += 2.0
                            messages.append(f"✅ **{ing_key.title()}**: {reason} (Strong Match)")
                        elif action == "boost":
                            score_modifier += 1.0
                            messages.append(f"✓ **{ing_key.title()}**: {reason}")
                        elif action == "prefer_over_glycolic":
                            score_modifier += 0.5 
                            messages.append(f"✓ **{ing_key.title()}**: {reason}")
                        elif action == "caution":
                            score_modifier -= 2.0
                            warnings.append(f"⚠️ **{ing_key.title()}**: {reason} for your profile.")
                        elif action == "avoid":
                            score_modifier -= 5.0
                            warnings.append(f"⛔ **{ing_key.title()}**: Better to avoid ({reason}).")
                        elif action == "avoid_high_conc":
                             score_modifier -= 3.0
                             warnings.append(f"⚠️ **{ing_key.title()}**: Exercise caution ({reason}).")
                        elif action == "contraindicate":
                            score_modifier -= 999.0 # Hard filter
                            warnings.append(f"🚫 **{ing_key.title()}**: CONTRAINDICATED ({reason}).")
                        elif action == "neutral":
                            pass # No score change, but recognized
                        elif action == "safe":
                             score_modifier += 0.2 # Slight nudge for identified safe ingredients
                except Exception as e:
                    print(f"Error evaluating rule for {ing_key}: {e}")

        return {
            "score_modifier": score_modifier,
            "warnings": warnings,
            "messages": messages
        }
