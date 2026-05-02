import re

SKIN_CONCERN_KEYWORDS = {
    "acne": ["acne", "breakout", "blemish"],
    "hydration": ["hydrating", "moisturizing", "dryness"],
    "brightening": ["brightening", "glow", "hyperpigmentation"],
    "sensitivity": ["irritation", "sensitive", "redness"],
}

def extract_benefits(text):
    score = {}
    for k, keywords in SKIN_CONCERN_KEYWORDS.items():
        score[k] = sum(1 for kw in keywords if kw in text)
    return score
