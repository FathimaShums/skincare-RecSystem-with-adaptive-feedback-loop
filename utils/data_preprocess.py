import pandas as pd
import ast
import re

def load_data():
    # Load international products
    products = pd.read_csv("data/international.csv")
    
    # Filter for Skincare products only
    # The 'primary_category' column contains values like 'Skincare', 'Makeup', 'Hair', etc.
    if "primary_category" in products.columns:
        products = products[products["primary_category"] == "Skincare"]
    
    reviews = None
    
    products = encode_product_features(products)
    
    return products, reviews

def clean_ingredients(x):
    """
    Parses a string representation of a list of ingredients into a real list of cleaned strings.
    Example: "['Water', 'Glycerin']" -> ["water", "glycerin"]
    """
    try:
        if isinstance(x, str):
            # Safe eval of the list string
            items = ast.literal_eval(x)
            if isinstance(items, list):
                # Clean each ingredient individually
                cleaned_items = []
                for item in items:
                    # Remove content inside parentheses (e.g. "Water (Aqua)" -> "Water")
                    item = re.sub(r"\(.*?\)", "", item)
                    # Remove special characters but keep spaces/hyphens
                    cleaned = re.sub(r"[^a-zA-Z0-9 \-]", "", item).lower().strip()
                    if cleaned:
                        cleaned_items.append(cleaned)
                return cleaned_items
        return []
    except:
        return []

def preprocess_products(products):
    products["ingredients_clean"] = products["ingredients"].apply(clean_ingredients)

    # normalize highlights
    products["highlights_clean"] = (
        products["highlights"]
        .fillna("[]")
        .apply(lambda x: " ".join(ast.literal_eval(x)).lower() if isinstance(x, str) else "")
    )

    # normalize price
    # Keep NaN as NaN to distinguish from free products
    products["price_usd"] = pd.to_numeric(products["price_usd"], errors="coerce")

    return products

def preprocess_reviews(reviews):
    if reviews is None:
        return None
    reviews["review_text"] = reviews["review_text"].fillna("").str.lower()
    return reviews

def encode_product_features(products_df):
    target_categories = ['moisturizer', 'serum', 'toner', 'cleanser', 'spf', 'treatment', 'mask']
    
    # Mapping raw categories to target
    category_mapping = {
        'moisturizer': 'moisturizer',
        'cream': 'moisturizer',
        'lotion': 'moisturizer',
        'serum': 'serum',
        'ampoule': 'serum',
        'oil': 'serum',
        'toner': 'toner',
        'essence': 'toner',
        'astringent': 'toner',
        'cleanser': 'cleanser',
        'wash': 'cleanser',
        'makeup remover': 'cleanser',
        'sun': 'spf',
        'spf': 'spf',
        'mask': 'mask',
        'treatment': 'treatment',
        'peel': 'treatment',
        'exfoliat': 'treatment',
        'acne': 'treatment',
        'blemish': 'treatment'
    }

    # Ensure ingredients_clean exists
    if 'ingredients_clean' not in products_df.columns:
        if 'ingredients' in products_df.columns:
            products_df['ingredients_clean'] = products_df['ingredients'].apply(clean_ingredients)
        else:
            products_df['ingredients_clean'] = [[]] * len(products_df)

    def calculate_vector(row):
        # 1. Key Active Ingredients Flags
        ing_list = row.get('ingredients_clean', [])
        if not isinstance(ing_list, list):
            ing_list = []
            
        ing_str = " ".join(ing_list).lower()
        
        c_ceramide = 1 if 'ceramide' in ing_str else 0
        c_niacinamide = 1 if 'niacinamide' in ing_str else 0
        c_salicylic = 1 if 'salicylic acid' in ing_str else 0
        c_retinol = 1 if 'retinol' in ing_str else 0
        c_hyaluronic = 1 if 'hyaluronic acid' in ing_str else 0
        c_glycerin = 1 if 'glycerin' in ing_str else 0
        c_benzoyl = 1 if 'benzoyl peroxide' in ing_str else 0
        c_ahabha = 1 if ('aha' in ing_str or 'bha' in ing_str) else 0
        
        ing_vector = [c_ceramide, c_niacinamide, c_salicylic, c_retinol, c_hyaluronic, c_glycerin, c_benzoyl, c_ahabha]
        
        # 2. Category One-Hot
        cat_str = ""
        if 'secondary_category' in row and pd.notna(row['secondary_category']):
            cat_str += str(row['secondary_category']).lower() + " "
        if 'tertiary_category' in row and pd.notna(row['tertiary_category']):
            cat_str += str(row['tertiary_category']).lower()
            
        mapped_cat = None
        for key, value in category_mapping.items():
            if key in cat_str:
                mapped_cat = value
                break
                
        cat_vector = [1 if mapped_cat == cat else 0 for cat in target_categories]
        
        # 3. Price Tier One-Hot
        price_vector = [0, 0, 0]
        price = row.get('price_usd')
        if pd.notna(price):
            try:
                p = float(price)
                if p < 15:
                    price_vector = [1, 0, 0]
                elif 15 <= p <= 40:
                    price_vector = [0, 1, 0]
                elif p > 40:
                    price_vector = [0, 0, 1]
            except:
                pass
                
        return ing_vector + cat_vector + price_vector

    products_df['product_vector'] = products_df.apply(calculate_vector, axis=1)
    return products_df
