import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import numpy as np
import pandas as pd
from utils.data_preprocess import load_data, preprocess_products
from models.feedback_model import UserProfile
from models.feedbal import FeedBAL
from models.rules_engine import SkincareRuleEngine

# Page Config
st.set_page_config(page_title="Skincare Expert", layout="wide")

# 1. Model Persistence: Initialize User Profile, FeedBAL, and RulesEngine
if "profile" not in st.session_state:
    st.session_state["profile"] = UserProfile()
profile = st.session_state["profile"]

if "model" not in st.session_state:
    st.session_state["model"] = FeedBAL(alpha=0.1)
    
if "rules_engine" not in st.session_state:
    st.session_state["rules_engine"] = SkincareRuleEngine()

# Load Data
@st.cache_data
def get_data():
    raw_prods, raw_revs = load_data()
    if "ingredients_clean" not in raw_prods.columns:
        raw_prods = preprocess_products(raw_prods)
    return raw_prods, raw_revs

products, reviews = get_data()

# Sidebar: User Inputs
st.sidebar.header("Your Profile")

skin_type = st.sidebar.selectbox(
    "Skin Type",
    ["Combination", "Oily", "Dry", "Normal", "Sensitive"]
)

concerns = st.sidebar.multiselect(
    "Skin Concerns",
    ["Acne", "Aging", "Dark Spots", "Redness", "Pores", "Texture", "Dryness", "Dullness"],
    default=["Acne"]
)

conditions = st.sidebar.multiselect(
    "Active Conditions / Avoid",
    ["Pregnancy", "Fungal Acne", "Sensitive Skin", "Eczema", "Rosacea", "Vegan"]
)

st.sidebar.divider()

# Sidebar: Filters
st.sidebar.header("Preferences")

budget = st.sidebar.slider("Max Budget ($)", 0, 200, 50, 5)

available_categories = sorted(products["secondary_category"].dropna().unique().tolist())
product_categories = st.sidebar.multiselect(
    "Filter Categories",
    options=available_categories,
    default=available_categories[:3]
)


# Main Content
st.title("🧴 Advanced Skincare Recommender (FeedBAL Edge)")
st.markdown("Based on **Episodic Contextual Bandit Learning** and Medical Safety Layer")

analyze_btn = st.button("Generate Recommendations", type="primary")

# Build full profile
full_profile = profile.profile.copy()
full_profile.update({
    "skin_type": skin_type,
    "concerns": concerns,
    "conditions": conditions
})

# State to hold recommendations seamlessly
if "current_recs" not in st.session_state:
    st.session_state["current_recs"] = []

# 2. The Prediction Bridge
if analyze_btn:
    safe_pool = []
    
    # Run the products through the SkincareRuleEngine first
    for _, p_series in products.iterrows():
        p_dict = p_series.to_dict()
        
        # UI Pre-filters
        if product_categories and p_dict.get("secondary_category") not in product_categories:
            continue
        if p_dict.get("price_usd", 999) > budget:
            continue
            
        eval_res = st.session_state.rules_engine.evaluate(p_dict, full_profile)
        if eval_res["score_modifier"] > -100.0:  # Cleared by rules engine
            p_dict["warnings"] = eval_res["warnings"]
            p_dict["messages"] = eval_res["messages"]
            safe_pool.append(p_dict)
            
    if not safe_pool:
        st.warning("No products found matching your strict criteria. Try increasing budget or removing some contraindications.")
        st.session_state["current_recs"] = []
    else:
        # Pass the 'safe' products to FeedBAL dynamically
        ranked_products = st.session_state.model.rank_safe_products(safe_pool, full_profile)
        st.session_state["current_recs"] = ranked_products

# Display Recommendations
if st.session_state["current_recs"]:
    recs = st.session_state["current_recs"]
    user_vector = st.session_state.model._user_profile_to_vector(full_profile)
    
    st.divider()
    st.subheader("🏆 Primary Recommendation")
    top_prod = recs[0]
    
    name = top_prod.get("product_name", top_prod.get("name", "Unknown"))
    price = top_prod.get("price_usd", "N/A")
    vector = top_prod.get('product_vector', np.zeros(18))
    ucb_score = st.session_state.model.get_ucb_score(name, user_vector, vector)
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown(f"### {name}")
        # Recommendation Confidence Display
        st.caption(f"Price: ${price} | **Recommendation Confidence (UCB): {ucb_score:.3f}**")
        
        for w in top_prod.get("warnings", []):
            st.markdown(f":red[{w}]")
        for m in top_prod.get("messages", []):
            st.markdown(f"{m}")
            
        st.text("Ingredients: " + str(top_prod.get("ingredients_clean", []))[:150] + "...")
        
    # 3. The Feedback Bridge
    with col2:
        st.markdown("### 🔄 Episode Feedback")
        st.markdown("Rank how this product affected your skin to refine your clinical profile.")
        improvement = st.slider("Improvement", 0.0, 1.0, 0.5, key="sl_imp")
        irritation = st.slider("Irritation", 0.0, 1.0, 0.0, key="sl_irr")
        
        if st.button("Submit Feedback", type="primary"):
            # Calculate standard baseline formula
            reward = (0.7 * improvement) - (0.3 * irritation)
            
            # Interaction data map
            interaction = {
                'product_id': name,
                'reward': reward,
                'user_vector': user_vector,
                'product_vector': vector
            }
            
            # Update Episode Call!
            st.session_state.model.update_episode([interaction])
            st.success("Profile updated! The system has learned from your results.")
            
    st.divider()
    
    st.subheader("Other Strong Matches")
    for i, prod in enumerate(recs[1:6]):
        n = prod.get("product_name", prod.get("name", "Unknown"))
        pr = prod.get("price_usd", "N/A")
        vec = prod.get('product_vector', np.zeros(18))
        s = st.session_state.model.get_ucb_score(n, user_vector, vec)
        
        with st.expander(f"{i+2}. {n} (UCB: {s:.3f})"):
            st.caption(f"Price: ${pr}")
            for m in prod.get("messages", []):
                st.markdown(f"{m}")

# 4. Visual Confirmation
st.divider()
with st.expander("Debug: Context Vector (FeedBAL)"):
    u_vec = st.session_state.model._user_profile_to_vector(full_profile)
    st.write("Current 25-Dimension User Context Vector:")
    st.code(str(u_vec))
