import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import numpy as np
import pandas as pd
import ast
from utils.data_preprocess import load_data, preprocess_products
from models.feedback_model import UserProfile
from models.feedbal import FeedBAL
from models.rules_engine import SkincareRuleEngine
from database.db import (get_db_connection, get_or_create_user, save_user_matrices,
                         create_trial, get_active_trial_for_product, get_due_trials,
                         update_trial_feedback, deserialize_matrix)

# Page Config
st.set_page_config(page_title="Skincare Expert", layout="wide")

# --- DB Connection ---
db = get_db_connection()
if db is None:
    st.error("Could not connect to local database — please ensure MongoDB is running on port 27017")
    st.stop()

# --- Login ---
st.title("Login")
username = st.text_input("Username")
if not username:
    st.warning("Please enter a username to continue.")
    st.stop()

user_doc = get_or_create_user(db, username)

# --- Model Initialisation ---
if "current_username" not in st.session_state or st.session_state["current_username"] != username:
    st.session_state["current_username"] = username
    st.session_state["profile"] = UserProfile()

    model = FeedBAL(alpha=0.1)
    if user_doc.get("feedbal_A"):
        model.A = deserialize_matrix(user_doc["feedbal_A"])
    if user_doc.get("feedbal_b"):
        model.b = deserialize_matrix(user_doc["feedbal_b"])
    st.session_state["model"] = model

profile = st.session_state["profile"]

if "rules_engine" not in st.session_state:
    st.session_state["rules_engine"] = SkincareRuleEngine()

# --- Load Data ---
@st.cache_data
def get_data():
    raw_prods, raw_revs = load_data()
    if "ingredients_clean" not in raw_prods.columns:
        raw_prods = preprocess_products(raw_prods)
    return raw_prods, raw_revs

products, reviews = get_data()

# --- Sidebar ---
st.sidebar.header("Your Profile")

skin_types = ["Combination", "Oily", "Dry", "Normal", "Sensitive"]
db_skin_type = user_doc.get("skin_type", "Combination")
skin_type_idx = skin_types.index(db_skin_type) if db_skin_type in skin_types else 0
skin_type = st.sidebar.selectbox("Skin Type", skin_types, index=skin_type_idx)

valid_concerns = ["Acne", "Aging", "Dark Spots", "Redness", "Pores", "Texture", "Dryness", "Dullness"]
db_concerns = [c for c in user_doc.get("concerns", ["Acne"]) if c in valid_concerns]
concerns = st.sidebar.multiselect("Skin Concerns", valid_concerns, default=db_concerns if db_concerns else ["Acne"])

valid_conditions = ["Pregnancy", "Fungal Acne", "Sensitive Skin", "Eczema", "Rosacea", "Vegan"]
db_conditions = [c for c in user_doc.get("conditions", []) if c in valid_conditions]
conditions = st.sidebar.multiselect("Active Conditions / Avoid", valid_conditions, default=db_conditions)

st.sidebar.divider()
st.sidebar.header("Preferences")
budget = st.sidebar.slider("Max Budget ($)", 0, 200, 50, 5)
available_categories = sorted(products["secondary_category"].dropna().unique().tolist())
product_categories = st.sidebar.multiselect("Filter Categories", options=available_categories, default=available_categories[:3])

# --- Build Profile ---
full_profile = profile.profile.copy()
full_profile.update({
    "skin_type": skin_type,
    "concerns": concerns,
    "conditions": conditions
})

# --- Main Title ---
st.title("🧴 Advanced Skincare Recommender (FeedBAL Edge)")
st.markdown("Based on **Episodic Contextual Bandit Learning** and Medical Safety Layer")

analyze_btn = st.button("Generate Recommendations", type="primary")

# --- Helper: get product vector safely ---
def get_product_vector(p_name):
    """Look up a product's 18-dim vector from the dataframe by name."""
    p_data = products[products["product_name"] == p_name]
    if p_data.empty:
        return np.zeros(18)
    p_dict = p_data.iloc[0].to_dict()
    product_vector = p_dict.get("product_vector", np.zeros(18))
    if isinstance(product_vector, str):
        try:
            product_vector = np.array(ast.literal_eval(product_vector))
        except Exception:
            product_vector = np.zeros(18)
    if not isinstance(product_vector, np.ndarray):
        product_vector = np.array(product_vector)
    # Ensure correct shape
    if product_vector.shape != (18,):
        product_vector = np.zeros(18)
    return product_vector

# --- Pending Feedback Prompt ---
due_trials = get_due_trials(db, username)
if due_trials:
    st.info("🔔 **Pending Feedback** — Please review products you have been testing!")
    for trial in due_trials:
        with st.container(border=True):
            st.markdown(f"**{trial['product_name']}** — {trial['brand']}")

            col1, col2, col3 = st.columns([2, 2, 1])
            with col1:
                imp_val = st.select_slider(
                    "Did it improve your skin?",
                    options=["Not at all", "Slightly", "Moderately", "A lot", "Significantly"],
                    value="Moderately",
                    key=f"due_imp_{trial['_id']}"
                )
            with col2:
                irr_val = st.select_slider(
                    "Any irritation?",
                    options=["None", "Mild", "Moderate", "Severe"],
                    value="None",
                    key=f"due_irr_{trial['_id']}"
                )
            with col3:
                st.write("")
                st.write("")
                if st.button("Submit", key=f"due_btn_{trial['_id']}", type="primary"):
                    # --- Reward calculation ---
                    imp_map = {"Not at all": 0.0, "Slightly": 0.25, "Moderately": 0.5, "A lot": 0.75, "Significantly": 1.0}
                    irr_map = {"None": 0.0, "Mild": 0.33, "Moderate": 0.66, "Severe": 1.0}
                    improvement = imp_map[imp_val]
                    irritation = irr_map[irr_val]
                    reward = (0.7 * improvement) - (0.3 * irritation)

                    # --- Get current episode count fresh from DB ---
                    fresh_user = get_or_create_user(db, username)
                    episode_num = fresh_user.get("episode_count", 0) + 1
                    episode_progress = min(episode_num / 12.0, 1.0)

                    # --- Build context vectors ---
                    user_vector = st.session_state["model"]._user_profile_to_vector(full_profile, episode=episode_progress)
                    product_vector = get_product_vector(trial["product_name"])

                    interaction = {
                        "product_id": trial["product_name"],
                        "reward": reward,
                        "user_vector": user_vector,
                        "product_vector": product_vector
                    }

                    # --- Update FeedBAL ---
                    st.session_state["model"].update_episode([interaction])

                    # --- Save matrices to MongoDB immediately after update ---
                    save_user_matrices(
                        db, username,
                        st.session_state["model"].A,
                        st.session_state["model"].b,
                        skin_type, concerns, conditions,
                        episode_num
                    )

                    # --- Mark trial as submitted ---
                    update_trial_feedback(db, trial["_id"], reward)

                    # --- Keep user_profile.json as fallback ---
                    st.session_state["profile"].profile.setdefault("feedback_history", []).append(interaction)
                    st.session_state["profile"].save()

                    # --- Refresh user_doc so episode_count is current ---
                    user_doc = get_or_create_user(db, username)

                    st.success(f"Feedback submitted! Episode {episode_num} complete.")
                    st.rerun()

# --- Recommendations State ---
if "current_recs" not in st.session_state:
    st.session_state["current_recs"] = []

# --- Generate Recommendations ---
if analyze_btn:
    safe_pool = []

    for _, p_series in products.iterrows():
        p_dict = p_series.to_dict()

        if product_categories and p_dict.get("secondary_category") not in product_categories:
            continue
        if p_dict.get("price_usd", 999) > budget:
            continue

        eval_res = st.session_state["rules_engine"].evaluate(p_dict, full_profile)
        if eval_res["score_modifier"] > -100.0:
            p_dict["warnings"] = eval_res["warnings"]
            p_dict["messages"] = eval_res["messages"]
            safe_pool.append(p_dict)

    if not safe_pool:
        st.warning("No products found matching your criteria. Try increasing budget or removing some conditions.")
        st.session_state["current_recs"] = []
    else:
        ranked_products = st.session_state["model"].rank_safe_products(safe_pool, full_profile)
        st.session_state["current_recs"] = ranked_products

# --- Match Label Helper ---
def get_match_label(score):
    if score > 0.8:
        return "🟢 **Strong Match**"
    if score > 0.5:
        return "🟡 **Good Match**"
    return "⚪ **Worth Trying**"

# --- Display Recommendations ---
if st.session_state["current_recs"]:
    recs = st.session_state["current_recs"]

    # Always read fresh episode count from DB for display
    fresh_user = get_or_create_user(db, username)
    episode_num = fresh_user.get("episode_count", 0) + 1
    episode_progress = min(episode_num / 12.0, 1.0)

    user_vector = st.session_state["model"]._user_profile_to_vector(full_profile, episode=episode_progress)

    st.divider()
    st.markdown(f"**Episode {episode_num}** — recommendations are personalising")
    st.progress(episode_progress)

    st.subheader("Recommended Products")
    cols = st.columns(3)

    for i, prod in enumerate(recs[:6]):
        with cols[i % 3]:
            with st.container(border=True):
                name = prod.get("product_name", "Unknown")
                brand = prod.get("brand_name", "Unknown Brand")
                price = prod.get("price_usd", "N/A")
                vector = prod.get("product_vector", np.zeros(18))
                if isinstance(vector, str):
                    try:
                        vector = np.array(ast.literal_eval(vector))
                    except Exception:
                        vector = np.zeros(18)

                s = st.session_state["model"].get_ucb_score(name, user_vector, vector)

                if i == 0:
                    st.markdown("🌟 **Top Pick**")

                st.markdown(f"### {name}")
                st.caption(f"{brand} | ${price}")
                st.markdown(get_match_label(s))

                for msg in prod.get("messages", []):
                    st.markdown(f":green[{msg}]")
                for warn in prod.get("warnings", []):
                    if "⛔" in warn or "🚫" in warn:
                        st.markdown(f":red[{warn}]")
                    else:
                        st.markdown(f":orange[{warn}]")

                st.write("")
                active_trial = get_active_trial_for_product(db, username, name)
                if active_trial:
                    st.button("Currently testing", key=f"test_btn_{i}", disabled=True)
                else:
                    if st.button("I am trying this product", key=f"try_btn_{i}"):
                        create_trial(db, username, name, name, brand)
                        st.success("Trial started! We will ask for your feedback in 28 days.")
                        st.rerun()

# --- Developer Mode ---
st.divider()
dev_mode = st.checkbox("Developer mode")
if dev_mode:
    with st.expander("Debug: Context Vector (FeedBAL)"):
        u_vec = st.session_state["model"]._user_profile_to_vector(full_profile)
        st.write("Current 25-Dimension User Context Vector:")
        st.code(str(u_vec))