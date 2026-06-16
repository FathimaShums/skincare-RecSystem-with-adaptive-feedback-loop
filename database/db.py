from pymongo import MongoClient
from pymongo.errors import ConnectionFailure
from datetime import datetime, timedelta
import numpy as np

def get_db_connection():
    """Connect to local MongoDB and return the database object."""
    # 2000ms timeout so it doesn't hang forever if MongoDB is down
    client = MongoClient("mongodb://127.0.0.1:27017/", serverSelectionTimeoutMS=5000)
    try:
        # The ping command is cheap and does not require auth.
        client.admin.command('ping')
    except ConnectionFailure:
        return None
    db = client.skincare_recommender
    
    # Ensure indexes for performance and uniqueness
    db.users.create_index("username", unique=True)
    db.trials.create_index([("username", 1), ("product_id", 1)])
    
    return db

def _is_default(v):
    """Check if a matrix or vector is at its default initialization values."""
    if not isinstance(v, np.ndarray):
        v = np.array(v)
    if len(v.shape) == 2 and v.shape[0] == v.shape[1]:
        # matrix A: Identity matrix size dim x dim + small epsilon for stability
        dim = v.shape[0]
        default_A = np.eye(dim) + np.eye(dim) * 1e-5
        return np.allclose(v, default_A)
    elif len(v.shape) == 1:
        # vector b: zeros vector size dim
        return np.allclose(v, 0.0)
    return False

def serialize_matrix(matrix_dict):
    """Convert dict of numpy arrays to dict of nested lists for MongoDB storage,
    filtering out any matrices/vectors that are still at their default values
    to save space and prevent MongoDB DocumentTooLarge errors.
    """
    serialized = {}
    for k, v in matrix_dict.items():
        if _is_default(v):
            continue
        if isinstance(v, np.ndarray):
            serialized[k] = v.tolist()
        else:
            serialized[k] = v
    return serialized

def deserialize_matrix(matrix_dict):
    """Convert dict of nested lists back to dict of numpy arrays"""
    deserialized = {}
    for k, v in matrix_dict.items():
        if isinstance(v, list):
            deserialized[k] = np.array(v)
        else:
            deserialized[k] = v
    return deserialized

def get_or_create_user(db, username):
    """Fetch user profile or initialize a new one if it doesn't exist."""
    users_collection = db.users
    user = users_collection.find_one({"username": username})
    
    if not user:
        # Create a new user with empty matrices
        user = {
            "username": username,
            "skin_type": "Combination",
            "concerns": ["Acne"],
            "conditions": [],
            "feedbal_A": {},
            "feedbal_b": {},
            "episode_count": 0,
            "mean_reward": 0.0
        }
        users_collection.insert_one(user)
    
    return user

def save_user_matrices(db, username, A, b, skin_type, concerns, conditions, episode_count):
    """Save the updated FeedBAL matrices and profile context to MongoDB."""
    users_collection = db.users
    users_collection.update_one(
        {"username": username},
        {"$set": {
            "feedbal_A": serialize_matrix(A),
            "feedbal_b": serialize_matrix(b),
            "skin_type": skin_type,
            "concerns": concerns,
            "conditions": conditions,
            "episode_count": episode_count
        }}
    )

def create_trial(db, username, product_id, product_name, brand):
    """Record a new trial starting now, due in 28 days."""
    trials_collection = db.trials
    now = datetime.now()
    due = now + timedelta(days=28)
    
    trial = {
        "username": username,
        "product_id": product_id,
        "product_name": product_name,
        "brand": brand,
        "started_at": now,
        "feedback_due_at": due,
        "feedback_submitted": False,
        "reward": None
    }
    trials_collection.insert_one(trial)

def get_active_trial_for_product(db, username, product_id):
    """Check if an active, unsubmitted trial exists for the product."""
    trials_collection = db.trials
    return trials_collection.find_one({
        "username": username,
        "product_id": product_id,
        "feedback_submitted": False
    })

def get_due_trials(db, username):
    """Retrieve trials past their feedback due date."""
    trials_collection = db.trials
    now = datetime.now()
    return list(trials_collection.find({
        "username": username,
        "feedback_submitted": False,
        "feedback_due_at": {"$lte": now}
    }))

def update_trial_feedback(db, trial_id, reward):
    """Mark a trial as submitted and save the reward."""
    trials_collection = db.trials
    trials_collection.update_one(
        {"_id": trial_id},
        {"$set": {
            "feedback_submitted": True,
            "reward": reward
        }}
    )

def delete_simulation_users(db, prefix="sim_eval_"):
    """Remove all synthetic evaluation users written during an experiment run.
    
    Cleans up both the users collection and any trial records created
    for simulated users, keeping the real user database unaffected.
    
    Returns:
        (users_deleted, trials_deleted) counts
    """
    import re
    result_users = db.users.delete_many({"username": {"$regex": f"^{re.escape(prefix)}"}})
    result_trials = db.trials.delete_many({"username": {"$regex": f"^{re.escape(prefix)}"}})
    return result_users.deleted_count, result_trials.deleted_count
