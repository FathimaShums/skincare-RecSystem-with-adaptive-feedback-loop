import numpy as np
import pandas as pd
import random
import sys
import os

# Ensure the parent directory is reachable so we can import the modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.feedbal import FeedBAL
from models.rules_engine import SkincareRuleEngine
from utils.data_preprocess import load_data, preprocess_products

class UserTruth:
    """
    Ground Truth Profiles representing the user's hidden biological affinities.
    """
    def __init__(self, skin_type, concern):
        self.skin_type = skin_type
        self.concern = concern
        # 18 dimensions matching the product vector
        self.hidden_weights = np.zeros(18)
        
        # 1. Key Active Ingredients (First 8 elements):
        # [ceramide, niacinamide, salicylic acid, retinol, hyaluronic acid, glycerin, benzoyl peroxide, aha/bha]
        w = [0.0] * 8
        
        # Ceramide
        if skin_type in ["Dry", "Sensitive"]: w[0] = 0.5
        elif skin_type == "Oily": w[0] = -0.1
        
        # Niacinamide
        if skin_type == "Oily": w[1] = 0.6
        if concern in ["Redness", "Dark Spots"]: w[1] += 0.3
        
        # Salicylic acid
        if skin_type == "Oily" or concern == "Acne": w[2] = 0.8
        if skin_type == "Dry": w[2] = -0.4
        
        # Retinol
        if concern == "Aging": w[3] = 0.9
        if skin_type == "Sensitive": w[3] = -0.3
        
        # Hyaluronic acid
        if concern == "Dryness" or skin_type == "Dry": w[4] = 0.7
        else: w[4] = 0.1
        
        # Glycerin
        if skin_type == "Dry": w[5] = 0.6
        if skin_type == "Oily": w[5] = -0.2
        
        # Benzoyl peroxide
        if concern == "Acne": w[6] = 0.8
        if skin_type == "Sensitive": w[6] = -0.5
        
        # AHA/BHA
        if concern == "Texture" or concern == "Dullness": w[7] = 0.6
        
        self.hidden_weights[:8] = w
        
        # 2. Categories (Dimensions 8-14)
        # Sequence: moisturizer, serum, toner, cleanser, spf, treatment, mask
        c_w = [0.0] * 7
        
        if skin_type in ["Dry", "Sensitive"]:
            c_w[0] += 0.3 # Moisturizer
            c_w[1] += 0.2 # Serum
        if skin_type == "Oily":
            c_w[2] += 0.2 # Toner
            c_w[3] += 0.1 # Cleanser
        if concern == "Acne":
            c_w[5] += 0.3 # Treatment
            
        c_w[4] += 0.1 # SPF
        
        self.hidden_weights[8:15] = c_w

def get_simulated_reward(product_vector, user_truth):
    """
    Calculates biological reward realistically with Gaussian noise and bounds it.
    """
    if isinstance(product_vector, list):
        product_vector = np.array(product_vector)
    
    # Calculate dot product
    base_reward = np.dot(product_vector, user_truth.hidden_weights)
    
    # Add Gaussian noise
    noise = np.random.normal(0, 0.05)
    reward = base_reward + noise
    
    # Clip back into specified bounds
    return float(np.clip(reward, -0.3, 0.7))

def evaluate_learning(feedbal_model, n_users=50):
    """
    Simulates users interacting with FeedBAL recommender over 12 episodes.
    """
    products_df, _ = load_data()
    # Defensive check
    if "ingredients_clean" not in products_df.columns:
        products_df = preprocess_products(products_df)
        
    rule_engine = SkincareRuleEngine()
    
    skin_types = ["Combination", "Oily", "Dry", "Normal", "Sensitive"]
    concerns_list = ["Acne", "Aging", "Dark Spots", "Redness", "Texture", "Dryness", "Dullness"]
    
    results = []
    
    print(f"Starting simulation with {n_users} synthetic users over 12 episodes...")
    
    for user_id in range(n_users):
        skin_type = random.choice(skin_types)
        concern = random.choice(concerns_list)
        
        profile = {
            "skin_type": skin_type,
            "concerns": [concern],
            "conditions": []
        }
        
        truth = UserTruth(skin_type, concern)
        
        # 1. Pre-filter creating the "Safe Pool" (Rules Engine bounds)
        safe_pool = []
        for _, p_series in products_df.iterrows():
            p_dict = p_series.to_dict()
            eval_res = rule_engine.evaluate(p_dict, profile)
            if eval_res["score_modifier"] > -100.0:  # Allow neutral and positive safety evaluations
                safe_pool.append(p_dict)
                
        if not safe_pool:
            print(f"Warning: No safe products for {skin_type} / {concern}")
            continue
            
        # 2. Episode Loop
        reward_avg = 0.0
        total_rewards = 0.0
        total_interactions = 0
        
        for episode in range(1, 13):
            norm_episode = episode / 12.0
            # Rank products
            ranked = feedbal_model.rank_safe_products(safe_pool, profile, episode=norm_episode, reward_avg=reward_avg)
            if not ranked:
                break
                
            interactions = []
            
            # Select #1 to #5 ranked items
            for top_product in ranked[:5]:
                vector = top_product.get('product_vector', np.zeros(18))
                
                # Simulated outcome
                reward = get_simulated_reward(vector, truth)
                
                # Interaction
                interactions.append({
                    'product_id': top_product.get('product_name', 'unknown'),
                    'reward': reward,
                    'user_vector': feedbal_model._user_profile_to_vector(profile, episode=norm_episode, reward_avg=reward_avg),
                    'product_vector': vector
                })
            
            # FeedBAL explicit episode update step (passing all 5)
            feedbal_model.update_episode(interactions)
            
            # Update running mean correctly
            total_rewards += sum(item['reward'] for item in interactions)
            total_interactions += len(interactions)
            if total_interactions > 0:
                reward_avg = total_rewards / total_interactions
            
            # Tracking - we log the primary reward for backwards compatibility in external csv
            results.append({
                'user_id': user_id,
                'episode': episode,
                'reward': interactions[0]['reward']
            })
            
        if (user_id + 1) % 10 == 0:
            print(f"Completed user {user_id + 1}/{n_users}")
            
    # Output to CSV
    df = pd.DataFrame(results)
    avg_rewards = df.groupby('episode')['reward'].mean().reset_index()
    
    output_path = os.path.join(os.path.dirname(__file__), "simulation_results.csv")
    avg_rewards.to_csv(output_path, index=False)
    print(f"Simulation saved to {output_path}")
    
    return avg_rewards

if __name__ == "__main__":
    # Create the model using the prompt constraint (alpha handles exploration scale)
    model = FeedBAL(alpha=0.1)
    evaluate_learning(model, n_users=50)
