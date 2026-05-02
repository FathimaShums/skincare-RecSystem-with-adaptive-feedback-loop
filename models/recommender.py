import pandas as pd
from models.nlp_utils import extract_benefits
from models.rules_engine import SkincareRuleEngine

# Initialize engine once
rule_engine = SkincareRuleEngine()

def get_adaptive_score(product, user_profile):
    score = 0
    alpha = 0.2
    boosted_ingredients = set()
    for feedback in user_profile.get("feedback_history", []):
        fb_ingredients = feedback.get("ingredients", [])
        for ingredient in product.get("ingredients_clean", []):
            if isinstance(ingredient, str) and ingredient in fb_ingredients:
                # normalize by length of feedback ingredients
                score += (alpha * feedback.get("reward", 0)) / max(1, len(fb_ingredients))
                boosted_ingredients.add(ingredient)
    return score, list(boosted_ingredients)

def simulate_feedback(product, user_profile):
    concerns = [str(c).lower() for c in user_profile.get("concerns", [])]
    if "acne" in concerns:
        ing = product.get("ingredients_clean", [])
        if isinstance(ing, list) and any(i in ing for i in ["salicylic acid", "niacinamide"]):
            return {"improvement": 4, "irritation": 0}
        elif isinstance(ing, str) and any(i in ing for i in ["salicylic acid", "niacinamide"]):
            return {"improvement": 4, "irritation": 0}
    return {"improvement": 2, "irritation": 0}


def score_product(product, user_profile, budget):
    score = 0
    
    # 1. Budget Filter (Hard Constraint)
    if product["price_usd"] > budget:
        return -999, [], []

    # 2. Rule Engine Evaluation (The Core Logic)
    evaluation = rule_engine.evaluate(product, user_profile)
    
    # Apply modifier
    score += evaluation["score_modifier"]
    warnings = evaluation["warnings"]
    messages = evaluation["messages"]
    
    # DEBUG: Print messages if they exist
    if messages and ("niacinamide" in str(messages).lower()):
        print(f"[DEBUG] Messages generated for {product['product_name']}: {messages}")


    # 3. Base Rating Score (0-5 points)
    # Weighted less now that we have smart rules, but still relevant for general quality
    try:
        score += float(product["rating"]) * 0.5
    except:
        pass

    # 4. Legacy "Avoid" List (User specific dislikes outside of medical rules)
    # e.g. user just hates "lavender" smell
    for ing, weight in user_profile.get("avoid", {}).items():
        ing_list = product.get("ingredients_clean", [])
        match = False
        if isinstance(ing_list, list):
             # Check if 'ing' is inside any of the ingredient strings (e.g. "lavender" in "lavender oil")
             match = any(ing in item for item in ing_list)
        elif isinstance(ing_list, str):
             match = ing in ing_list
        
        if match:
            score -= weight

    adaptive_score, boosted_ingredients = get_adaptive_score(product, user_profile)
    score += adaptive_score
    if adaptive_score > 0 and boosted_ingredients:
        # format list beautifully: 'ingredient1, ingredient2 and ingredient3'
        if len(boosted_ingredients) > 1:
            ing_str = ", ".join(boosted_ingredients[:-1]) + f" and {boosted_ingredients[-1]}"
        else:
            ing_str = boosted_ingredients[0]
        messages.append(f"✨ Boosted because it contains **{ing_str}**, which previously showed positive results")

    return score, warnings, messages


def recommend(products, user_profile, budget=100, categories=None):
    """
    products: DataFrame
    user_profile: dict containing 'skin_type', 'concerns', 'conditions', etc.
    budget: float
    categories: list of strings (optional), e.g. ["Cleansers", "Moisturizers"]
    """
    scored = []

    for _, p in products.iterrows():
        # 0. Category Filter
        if categories:
            # We map the generic UI category to what's in the data if needed, 
            # or just rely on exact matches if the UI provides them.
            # Data has: 'Cleansers', 'Moisturizers', 'Sunscreen', 'Eye Care', 'Treatments', 'Masks', 'Lip Balms & Treatments'
            if p["secondary_category"] not in categories:
                continue

        s, warnings, msgs = score_product(p, user_profile, budget)
        
        # Filter out absolute contraindications (deeply negative scores)
        if s > -100: 
            scored.append({
                "name": p["product_name"],
                "score": s,
                "data": p.to_dict(),
                "warnings": warnings,
                "messages": msgs
            })

    # Sort by score descending
    sorted_products = sorted(scored, key=lambda x: x["score"], reverse=True)
    return sorted_products[:10]

def demonstrate_adaptation(products, user_profile, budget=100, categories=None):
    # Iteration 1: initial recommendation
    recs_iter1 = recommend(products, user_profile, budget, categories)
    if not recs_iter1:
        return recs_iter1, []
        
    # Iteration 2: simulate feedback
    top_product = recs_iter1[0]["data"]
    feedback = simulate_feedback(top_product, user_profile)
    reward = (0.7 * feedback["improvement"]) - (0.3 * feedback["irritation"])
    
    if "feedback_history" not in user_profile:
        user_profile["feedback_history"] = []
        
    user_profile["feedback_history"].append({
        "product_id": top_product.get("product_name"),
        "ingredients": top_product.get("ingredients_clean", []),
        "reward": reward
    })
    
    # Iteration 3: updated ranking
    recs_updated = recommend(products, user_profile, budget, categories)
    
    return recs_iter1, recs_updated
