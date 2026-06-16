import pandas as pd
import numpy as np
import random
import os
import sys
import matplotlib.pyplot as plt
from sklearn.metrics import ndcg_score, mean_squared_error

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.feedbal import FeedBAL
from models.rules_engine import SkincareRuleEngine
from simulation.user_simulator import UserTruth, get_simulated_reward
from utils.data_preprocess import encode_product_features

def load_products_only():
    """Load and preprocess products only — skips the 268 MB reviews.csv unused in evaluation.
    
    Uses encode_product_features() (same as load_data()) to ensure the 18-dim
    product_vector is generated correctly for FeedBAL ranking.
    """
    products_df = pd.read_csv(
        os.path.join(os.path.dirname(__file__), "..", "data", "international.csv"),
        low_memory=False
    )
    if "primary_category" in products_df.columns:
        products_df = products_df[products_df["primary_category"] == "Skincare"]
    products_df = encode_product_features(products_df)
    return products_df

def run_experiment(n_users=50, random_seed=42):
    # Lock seeds to ensure identical user generation across runs for robust scientific comparison
    random.seed(random_seed)
    np.random.seed(random_seed)
    
    # Load products only — reviews.csv is not used in evaluation
    print("Loading products...")
    products_df = load_products_only()
        
    rule_engine = SkincareRuleEngine()
    
    # Initialize both identically
    adaptive_model = FeedBAL(alpha=0.1)
    static_model = FeedBAL(alpha=0.0) # Zero alpha, strictly disabled learning
    
    skin_types = ["Combination", "Oily", "Dry", "Normal", "Sensitive"]
    concerns_list = ["Acne", "Aging", "Dark Spots", "Redness", "Texture", "Dryness", "Dullness"]
    
    results = []
    print(f"Running synchronized controlled experiment with {n_users} users over 12 episodes...")
    
    # Pre-cache product dictionaries once to massively speed up loop
    products_list = [p_series.to_dict() for _, p_series in products_df.iterrows()]
    
    # Cache safe pools by (skin_type, concern) key — many users share the same profile type
    safe_pool_cache = {}
    
    for user_id in range(n_users):
        skin_type = random.choice(skin_types)
        concern = random.choice(concerns_list)
        profile = {"skin_type": skin_type, "concerns": [concern], "conditions": []}
        truth = UserTruth(skin_type, concern)
        
        # Use cached safe pool if already computed for this (skin_type, concern) combo
        cache_key = (skin_type, concern)
        if cache_key not in safe_pool_cache:
            safe_pool = [
                p_dict for p_dict in products_list
                if rule_engine.evaluate(p_dict, profile)["score_modifier"] > -100.0
            ]
            safe_pool_cache[cache_key] = safe_pool
        safe_pool = safe_pool_cache[cache_key]
                
        if not safe_pool:
            continue
            
        reward_avg = 0.0
        total_rewards = 0
        total_interactions = 0
        
        for episode in range(1, 13):
            norm_episode = episode / 12.0
            ad_ranked = adaptive_model.rank_safe_products(safe_pool, profile, episode=norm_episode, reward_avg=reward_avg)
            st_ranked = static_model.rank_safe_products(safe_pool, profile, episode=norm_episode, reward_avg=reward_avg)
            
            if not ad_ranked or not st_ranked:
                break
                
            def get_metrics(ranked, model):
                y_true, y_score, top_5_rewards = [], [], []
                for i, prod in enumerate(ranked):
                    pid = prod.get('product_name', 'unknown')
                    vec = prod.get('product_vector', np.zeros(18))
                    
                    user_vec = model._user_profile_to_vector(profile, episode=norm_episode, reward_avg=reward_avg)
                    # Use a zero-alpha to get raw scalar mapping error consistently without exploration noise
                    pred_score = model.get_ucb_score(pid, user_vec, vec, alpha=0.0)
                    actual_reward = get_simulated_reward(vec, truth)
                    
                    y_score.append(pred_score)
                    y_true.append(actual_reward)
                    if i < 5: top_5_rewards.append(actual_reward)
                        
                precision_5 = sum(1 for r in top_5_rewards if r > 0.3) / len(top_5_rewards)
                
                # Shift y_true to perfectly positive space for NDCG compatibility. Bounds hit -0.3 max.
                y_true_non_negative = [max(0, y + 0.3) for y in y_true]
                ndcg = ndcg_score([y_true_non_negative], [y_score]) if len(y_score) > 1 else 0.0
                
                rmse = np.sqrt(mean_squared_error(y_true, y_score)) 
                
                return y_true[0], precision_5, ndcg, rmse, ranked[:5]
                
            # Compute parallel tracking metrics cleanly
            ad_rew, ad_prec, ad_ndcg, ad_rmse, ad_top_5_ranked = get_metrics(ad_ranked, adaptive_model)
            st_rew, st_prec, st_ndcg, st_rmse, _ = get_metrics(st_ranked, static_model)
            
            results.append({
                'user_id': user_id, 'episode': episode,
                'ad_reward': ad_rew, 'ad_precision': ad_prec, 'ad_ndcg': ad_ndcg, 'ad_rmse': ad_rmse,
                'st_reward': st_rew, 'st_precision': st_prec, 'st_ndcg': st_ndcg, 'st_rmse': st_rmse
            })
            
            # FeedBAL strictly updates memory on Adaptive using top 5 interactions
            interactions = []
            episode_rewards = []
            for rank_idx, prod in enumerate(ad_top_5_ranked):
                pid = prod.get('product_name', 'unknown')
                vec = prod.get('product_vector', np.zeros(18))
                actual_reward = get_simulated_reward(vec, truth)
                episode_rewards.append(actual_reward)
                interactions.append({
                    'product_id': pid, 'reward': actual_reward,
                    'user_vector': adaptive_model._user_profile_to_vector(profile, episode=norm_episode, reward_avg=reward_avg),
                    'product_vector': vec
                })
                
            adaptive_model.update_episode(interactions)
            
            # Update running mean correctly
            total_rewards += sum(episode_rewards)
            total_interactions += len(episode_rewards)
            if total_interactions > 0:
                reward_avg = total_rewards / total_interactions
            
    return pd.DataFrame(results)
    
def run_evaluation():
    df = run_experiment()
    df_agg = df.groupby('episode').mean().reset_index()
    
    # Quality Graphs 
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Subplot A
    ax1.plot(df_agg['episode'], df_agg['ad_reward'], marker='o', label='Adaptive (FeedBAL)', color='magenta')
    ax1.plot(df_agg['episode'], df_agg['st_reward'], marker='x', label='Static Baseline', color='gray', linestyle='--')
    ax1.set_title('Adaptation Curve (Mean Reward)')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Ground Truth Reward')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Subplot B
    ax2.plot(df_agg['episode'], df_agg['ad_precision'], marker='o', label='Adaptive P@5', color='cyan')
    ax2.plot(df_agg['episode'], df_agg['st_precision'], marker='x', label='Static P@5', color='gray', linestyle='--')
    ax2.set_title('Precision@5 (Reward > 0.3)')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Precision Rate')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_dir = os.path.dirname(__file__)
    plt.savefig(os.path.join(output_dir, 'evaluation_figures.png'), dpi=300)
    
    # Scientific Metrics Computation
    cold_start_df = df[df['episode'] <= 3]
    ad_rmse_cold = cold_start_df['ad_rmse'].mean()
    st_rmse_cold = cold_start_df['st_rmse'].mean()
    
    final_ep = df_agg[df_agg['episode'] == 12]
    ad_final = final_ep['ad_reward'].values[0]
    st_final = final_ep['st_reward'].values[0]
    
    # Honest evaluation metric replacements
    improvement = ad_final - st_final
    if abs(st_final) > 0.05:
        pct_improvement = (improvement / abs(st_final)) * 100
        imp_str = f"{pct_improvement:.2f}%"
    else:
        imp_str = "not meaningful — baseline near zero"
    
    summary = f"--- FeedBAL Scientific Evaluation Summary ---\n"
    summary += f"Final Episode (12) Adaptive Reward: {ad_final:.4f}\n"
    summary += f"Final Episode (12) Static Reward: {st_final:.4f}\n"
    summary += f"Absolute Reward Improvement: {improvement:.4f}\n"
    summary += f"Percentage Improvement: {imp_str} (Note: Only reported if baseline > 0.05)\n"
    summary += f"Cold-Start RMSE (Ep 1-3) Adaptive: {ad_rmse_cold:.4f}\n"
    summary += f"Cold-Start RMSE (Ep 1-3) Static: {st_rmse_cold:.4f}\n"
    summary += f"Final NDCG Adaptive: {final_ep['ad_ndcg'].values[0]:.4f}\n"
    summary += f"Final NDCG Static: {final_ep['st_ndcg'].values[0]:.4f}\n"
    
    with open(os.path.join(output_dir, 'metrics_summary.txt'), 'w') as f:
        f.write(summary)
        
    print(summary)
    print("Exported standard artifacts successfully.")

if __name__ == "__main__":
    run_evaluation()
