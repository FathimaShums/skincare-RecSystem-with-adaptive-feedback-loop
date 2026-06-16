"""
evaluate_realistic.py — Per-User Evaluation with 1-Episode Delayed Feedback (Variant C Only)

Variant C: Per-user isolated model, 1-episode delayed feedback (simulates 28-day wait),
           matrices saved to MongoDB after each delayed update.

Usage:
  python evaluation/evaluate_realistic.py
"""

import pandas as pd
import numpy as np
import random
import os
import sys
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import ndcg_score, mean_squared_error

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.feedbal import FeedBAL
from models.rules_engine import SkincareRuleEngine
from simulation.user_simulator import UserTruth, get_simulated_reward
from utils.data_preprocess import encode_product_features
from database.db import (
    get_db_connection, get_or_create_user, save_user_matrices,
    deserialize_matrix, delete_simulation_users
)

OUTPUT_DIR = os.path.dirname(__file__)
SIM_PREFIX  = "sim_eval_"   # prefix for all synthetic user docs in MongoDB
DELAY_LAG   = 1             # 1-episode delayed feedback (simulates 28-day real-world wait)


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_products_only():
    """Load and encode products — skips the 268 MB reviews.csv unused here."""
    df = pd.read_csv(
        os.path.join(OUTPUT_DIR, "..", "data", "international.csv"),
        low_memory=False
    )
    if "primary_category" in df.columns:
        df = df[df["primary_category"] == "Skincare"]
    df = encode_product_features(df)
    return df


# ---------------------------------------------------------------------------
# Episode Helpers
# ---------------------------------------------------------------------------

def _safe_vec(prod):
    """Extract and validate the 18-dim product vector."""
    vec = prod.get("product_vector", np.zeros(18))
    if isinstance(vec, list):
        vec = np.array(vec)
    if not isinstance(vec, np.ndarray) or len(vec) != 18:
        vec = np.zeros(18)
    return vec


def _compute_episode_metrics(ranked, model, profile, truth, norm_episode, reward_avg):
    """
    Compute ranking quality metrics for one episode.

    Returns:
        top_reward   — ground-truth reward of the #1 recommended product
        precision_5  — fraction of top-5 with reward > 0.3
        ndcg         — NDCG over all ranked products
        rmse         — prediction RMSE
        top5_prods   — list of top-5 product dicts (for interaction collection)
    """
    y_true, y_score, top5_rewards = [], [], []

    user_vec = model._user_profile_to_vector(profile, episode=norm_episode, reward_avg=reward_avg)

    for i, prod in enumerate(ranked):
        pid = prod.get("product_name", "unknown")
        vec = _safe_vec(prod)
        pred_score = model.get_ucb_score(pid, user_vec, vec, alpha=0.0)
        actual_reward = get_simulated_reward(vec, truth)
        y_score.append(pred_score)
        y_true.append(actual_reward)
        if i < 5:
            top5_rewards.append(actual_reward)

    precision_5 = sum(1 for r in top5_rewards if r > 0.3) / max(1, len(top5_rewards))
    y_true_nn = [max(0, y + 0.3) for y in y_true]
    ndcg = ndcg_score([y_true_nn], [y_score]) if len(y_score) > 1 else 0.0
    rmse = np.sqrt(mean_squared_error(y_true, y_score))

    return y_true[0], precision_5, ndcg, rmse, ranked[:5]


def _collect_interactions(top5_prods, model, profile, truth, norm_episode, reward_avg):
    """
    Build the interaction list for a FeedBAL.update_episode() call.

    Returns:
        interactions  — list of dicts for update_episode()
        episode_rewards — list of ground-truth rewards (for reward_avg tracking)
    """
    user_vec = model._user_profile_to_vector(profile, episode=norm_episode, reward_avg=reward_avg)
    interactions, episode_rewards = [], []

    for prod in top5_prods:
        pid = prod.get("product_name", "unknown")
        vec = _safe_vec(prod)
        reward = get_simulated_reward(vec, truth)
        episode_rewards.append(reward)
        interactions.append({
            "product_id": pid,
            "reward": reward,
            "user_vector": user_vec,
            "product_vector": vec
        })

    return interactions, episode_rewards


def _update_reward_avg(running_total, running_count, new_rewards):
    running_total += sum(new_rewards)
    running_count += len(new_rewards)
    avg = running_total / running_count if running_count > 0 else 0.0
    return running_total, running_count, avg


# ---------------------------------------------------------------------------
# Main Experiment
# ---------------------------------------------------------------------------

def run_realistic_experiment(n_users=50, random_seed=42, db=None):
    """
    Run Variant C experiment.

    Variant C: Fresh FeedBAL per user, 1-episode delayed feedback.
               Rewards from episode N are queued and applied at episode N+1.
               A/b matrices saved to MongoDB after each batch update.

    Args:
        n_users:     Number of synthetic users to simulate
        random_seed: Seed for reproducibility
        db:          MongoDB database object (or None to skip persistence)

    Returns:
        df_C — DataFrame with per-episode metrics for Variant C
    """
    random.seed(random_seed)
    np.random.seed(random_seed)

    print("Loading products...")
    products_df = load_products_only()
    rule_engine = SkincareRuleEngine()

    skin_types    = ["Combination", "Oily", "Dry", "Normal", "Sensitive"]
    concerns_list = ["Acne", "Aging", "Dark Spots", "Redness", "Texture", "Dryness", "Dullness"]

    products_list = [row.to_dict() for _, row in products_df.iterrows()]
    safe_pool_cache = {}

    results_C = []

    print(f"Running Variant C experiment: {n_users} users × 12 episodes...")

    for user_id in range(n_users):
        skin_type = random.choice(skin_types)
        concern   = random.choice(concerns_list)
        profile   = {"skin_type": skin_type, "concerns": [concern], "conditions": []}
        truth     = UserTruth(skin_type, concern)
        username  = f"{SIM_PREFIX}{user_id}"

        # Build / retrieve cached safe pool
        cache_key = (skin_type, concern)
        if cache_key not in safe_pool_cache:
            safe_pool_cache[cache_key] = [
                p for p in products_list
                if rule_engine.evaluate(p, profile)["score_modifier"] > -100.0
            ]
        safe_pool = safe_pool_cache[cache_key]
        if not safe_pool:
            continue

        # --- Per-user fresh models for C ---
        model_C  = FeedBAL(alpha=0.1)
        static_C = FeedBAL(alpha=0.0)

        # Load existing MongoDB state for this simulated user (if any)
        if db is not None:
            user_doc = get_or_create_user(db, username)
            if user_doc.get("feedbal_A"):
                model_C.A  = deserialize_matrix(user_doc["feedbal_A"])
            if user_doc.get("feedbal_b"):
                model_C.b  = deserialize_matrix(user_doc["feedbal_b"])

        # Delayed feedback buffer for Variant C — 1-episode rolling queue
        pending_queue_C = []   # list of interaction batches (oldest first)

        # Per-user reward tracking
        tr_C = ti_C = ra_C = 0.0

        for episode in range(1, 13):
            ne = episode / 12.0   # normalised episode progress

            # Apply the oldest queued batch if the queue is full
            if len(pending_queue_C) >= DELAY_LAG:
                batch_to_apply = pending_queue_C.pop(0)   # oldest batch
                model_C.update_episode(batch_to_apply)
                # Save updated state to MongoDB
                if db is not None:
                    save_user_matrices(
                        db, username, model_C.A, model_C.b,
                        skin_type, [concern], [], episode
                    )

            # Rank with current model state
            ad_C = model_C.rank_safe_products(safe_pool, profile, episode=ne, reward_avg=ra_C)
            st_C = static_C.rank_safe_products(safe_pool, profile, episode=ne, reward_avg=ra_C)
            if ad_C and st_C:
                c_rew, c_p5, c_ndcg, c_rmse, c_top5 = _compute_episode_metrics(
                    ad_C, model_C, profile, truth, ne, ra_C)
                s_rew_C, s_p5_C, s_ndcg_C, s_rmse_C, _ = _compute_episode_metrics(
                    st_C, static_C, profile, truth, ne, ra_C)
                results_C.append({
                    "user_id": user_id, "episode": episode,
                    "ad_reward": c_rew, "ad_precision": c_p5,
                    "ad_ndcg": c_ndcg, "ad_rmse": c_rmse,
                    "st_reward": s_rew_C, "st_precision": s_p5_C,
                    "st_ndcg": s_ndcg_C, "st_rmse": s_rmse_C,
                })
                # Enqueue this episode's interactions (to be applied in DELAY_LAG episodes)
                ixns_C, ep_rews_C = _collect_interactions(
                    c_top5, model_C, profile, truth, ne, ra_C)
                pending_queue_C.append(ixns_C)
                tr_C, ti_C, ra_C = _update_reward_avg(tr_C, ti_C, ep_rews_C)

        # After all 12 episodes: save Variant C's final state to MongoDB
        if db is not None:
            save_user_matrices(
                db, username, model_C.A, model_C.b,
                skin_type, [concern], [], 12
            )
            print(f"    → MongoDB: saved sim_eval_{user_id} (ep_count=12, {len(model_C.A)} product matrices)")

        if (user_id + 1) % 10 == 0:
            print(f"  Completed {user_id + 1}/{n_users} users")

    return pd.DataFrame(results_C)


# ---------------------------------------------------------------------------
# Plotting & Reporting
# ---------------------------------------------------------------------------

def run_realistic_evaluation(n_users=50, random_seed=42, cleanup_db=False):
    """
    Full pipeline: experiment → 4-panel chart → metrics summary.
    """
    # Connect to MongoDB
    db = get_db_connection()
    if db is None:
        print("⚠️  MongoDB not available — running without persistence (metrics unaffected).")

    df_C = run_realistic_experiment(
        n_users=n_users, random_seed=random_seed, db=db
    )

    agg_C = df_C.groupby("episode").mean().reset_index()
    eps = agg_C["episode"]

    # ---- 4-Panel Figure ------------------------------------------------
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle(
        "FeedBAL Realistic Evaluation — Variant C Only\n"
        "(Per-User + 1-episode Delay)",
        fontsize=13, fontweight="bold", y=0.98
    )
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    colors = {"C": "#69f0ae", "st": "#9e9e9e"}

    # Panel 1 — Mean Reward
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(eps, agg_C["ad_reward"], marker="^", color=colors["C"], label="Variant C (Adaptive)")
    ax1.plot(eps, agg_C["st_reward"], linestyle="--", color=colors["st"], alpha=0.6, label="Static baseline")
    ax1.set_title("Mean Reward per Episode")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Ground Truth Reward")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Panel 2 — Precision@5
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(eps, agg_C["ad_precision"], marker="^", color=colors["C"], label="Variant C (Adaptive)")
    ax2.plot(eps, agg_C["st_precision"], linestyle="--", color=colors["st"], alpha=0.6, label="Static baseline")
    ax2.set_title("Precision@5 (Reward > 0.3)")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Precision Rate")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # Panel 3 — NDCG
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(eps, agg_C["ad_ndcg"], marker="^", color=colors["C"], label="Variant C (Adaptive)")
    ax3.plot(eps, agg_C["st_ndcg"], linestyle="--", color=colors["st"], alpha=0.6, label="Static baseline")
    ax3.set_title("NDCG per Episode")
    ax3.set_xlabel("Episode")
    ax3.set_ylabel("NDCG")
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    # Panel 4 — RMSE
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(eps, agg_C["ad_rmse"], marker="^", color=colors["C"], label="Variant C (Adaptive)")
    ax4.plot(eps, agg_C["st_rmse"], linestyle="--", color=colors["st"], alpha=0.6, label="Static baseline")
    ax4.set_title("RMSE per Episode")
    ax4.set_xlabel("Episode")
    ax4.set_ylabel("RMSE")
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)

    fig.patch.set_facecolor("#1a1a2e")
    for ax in [ax1, ax2, ax3, ax4]:
        ax.set_facecolor("#16213e")
        ax.tick_params(colors="white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444")

    out_fig = os.path.join(OUTPUT_DIR, "evaluation_realistic_figures.png")
    plt.savefig(out_fig, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Chart saved → {out_fig}")

    # ---- Metrics Summary -----------------------------------------------
    def ep12(agg, col):
        row = agg[agg["episode"] == 12]
        return row[col].values[0] if len(row) else float("nan")

    def cold_rmse(df, col="ad_rmse"):
        return df[df["episode"] <= 3][col].mean()

    def pct_imp(ad, st):
        imp = ad - st
        return f"{(imp / abs(st) * 100):.2f}%" if abs(st) > 0.05 else "n/a (baseline ≈ 0)"

    lines = [
        "--- FeedBAL Realistic Evaluation: Variant C Only ---",
        "",
        "VARIANT C  (Per-user + 1-episode delayed feedback)",
        f"  Final Reward (Ep 12): {ep12(agg_C, 'ad_reward'):.4f}  |  Static: {ep12(agg_C, 'st_reward'):.4f}",
        f"  Improvement over static: {pct_imp(ep12(agg_C,'ad_reward'), ep12(agg_C,'st_reward'))}",
        f"  Final NDCG: {ep12(agg_C, 'ad_ndcg'):.4f}  |  Cold-start RMSE: {cold_rmse(df_C):.4f}",
        "",
        "PER-EPISODE PRECISION@5 TRACKING:",
    ]
    for idx, row in agg_C.iterrows():
        ep = int(row['episode'])
        ad_p5 = row['ad_precision']
        st_p5 = row['st_precision']
        lines.append(f"  Episode {ep:2d}:  Adaptive P@5: {ad_p5:.4f}  |  Static P@5: {st_p5:.4f}")

    lines.extend([
        "",
        "NOTE: Persisted user models directly to local MongoDB.",
    ])

    summary_text = "\n".join(lines)
    out_txt = os.path.join(OUTPUT_DIR, "metrics_summary_realistic.txt")
    with open(out_txt, "w") as f:
        f.write(summary_text + "\n")

    print(summary_text)
    print(f"\nSummary saved → {out_txt}")

    # ---- MongoDB Cleanup -----------------------------------------------
    if db is not None and cleanup_db:
        u_del, t_del = delete_simulation_users(db, prefix=SIM_PREFIX)
        print(f"MongoDB cleanup: removed {u_del} user docs, {t_del} trial docs.")

    print("Done ✅")


if __name__ == "__main__":
    run_realistic_evaluation(n_users=50, random_seed=42, cleanup_db=False)
