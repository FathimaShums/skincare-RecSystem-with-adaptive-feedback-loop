import numpy as np

class FeedBAL:
    """
    FeedBAL (Episodic Contextual Bandit) logic for product personalization.
    """
    def __init__(self, alpha=0.1):
        self.alpha = alpha
        self.dim = 43 # 25 user dimensions + 18 product dimensions
        self.A = {}
        self.b = {}

    def _init_product(self, product_id):
        """Initializes weight matrix A and vector b for a given product."""
        if product_id not in self.A:
            # Identity matrix size 43x43 + small epsilon for stability
            self.A[product_id] = np.eye(self.dim) + np.eye(self.dim) * 1e-5
            self.b[product_id] = np.zeros(self.dim)

    def get_ucb_score(self, product_id, user_vector, product_vector, alpha=None):
        """
        Calculates the Upper Confidence Bound (UCB) score.
        score = (theta dot context) + alpha * sqrt(context dot inverse(A) dot context)
        """
        if alpha is None:
            alpha = self.alpha
            
        # Fast path: if product is not in self.A, it has never been updated.
        # Its A is the default identity matrix + 1e-5*I, b is all zeros.
        # The pseudo-inverse is exactly (1 / 1.00001) * I.
        # b is zeros, so theta is zeros, mean_reward is 0.0.
        # exploration_term = alpha * sqrt(context dot context / 1.00001)
        if product_id not in self.A:
            context = np.concatenate([user_vector, product_vector])
            exploration_term = alpha * np.sqrt(np.sum(context ** 2) / 1.00001)
            return exploration_term
            
        A = self.A[product_id]
        b = self.b[product_id]
        
        # Concatenate in the correct order: user_vector + product_vector
        context = np.concatenate([user_vector, product_vector])
        
        try:
            A_inv = np.linalg.pinv(A)
        except np.linalg.LinAlgError:
            # Fallback adding larger epsilon to diagonal in unexpected cases
            A_inv = np.linalg.pinv(A + np.eye(self.dim) * 1e-3)
            
        theta = A_inv.dot(b)
        
        # Calculate UCB
        mean_reward = theta.dot(context)
        exploration_term = alpha * np.sqrt(context.dot(A_inv).dot(context))
        
        return mean_reward + exploration_term


    def update_episode(self, feedback_data):
        """
        Updates the bandit model A and b per product based on batched feedback.
        feedback_data: list of dicts with 'product_id', 'reward', 'user_vector', 'product_vector'
        """
        for item in feedback_data:
            product_id = item['product_id']
            reward = item['reward']
            user_vector = item['user_vector']
            product_vector = item['product_vector']
            
            self._init_product(product_id)
            
            context = np.concatenate([user_vector, product_vector]).reshape(-1, 1)
            
            # Update equations
            self.A[product_id] += context.dot(context.T)
            self.b[product_id] += (reward * context).flatten()

    def _user_profile_to_vector(self, user_profile, season="Spring", episode=0, reward_avg=0.0):
        """
        Converts the user profile dictionary into a strict 25-dimension vector.
        """
        skin_types = ["Combination", "Oily", "Dry", "Normal", "Sensitive"]
        concerns = ["Acne", "Aging", "Dark Spots", "Redness", "Pores", "Texture", "Dryness", "Dullness"]
        conditions = ["Pregnancy", "Fungal Acne", "Sensitive Skin", "Eczema", "Rosacea", "Vegan"]
        
        vec = []
        
        # Skin type (5 dimensions)
        current_st = user_profile.get("skin_type", "")
        for st in skin_types:
            vec.append(1.0 if st == current_st else 0.0)
            
        # Concerns (8 dimensions)
        current_concerns = set(user_profile.get("concerns", []))
        for c in concerns:
            vec.append(1.0 if c in current_concerns else 0.0)
            
        # Conditions (6 dimensions)
        current_conditions = set(user_profile.get("conditions", []))
        for c in conditions:
            vec.append(1.0 if c in current_conditions else 0.0)
            
    
        seasons = ["Spring", "Summer", "Autumn", "Winter"]
        for s in seasons:
            vec.append(1.0 if s == season else 0.0)
            
        vec.append(float(episode))
        vec.append(float(reward_avg))
        
        return np.array(vec)

    def rank_safe_products(self, safe_product_list, user_profile, season="Spring", episode=0, reward_avg=0.0):
        """
        Takes products cleared by the Rules Engine, transforms context to 43-dimensions,
        calculates UCB scores, and returns top 10 recommended products.
        """
        user_vector = self._user_profile_to_vector(user_profile, season=season, episode=episode, reward_avg=reward_avg)
        scored_products = []
        
        for p in safe_product_list:
            # Depending on how the safe_product_list is structured, extract product ID and 18-d vector
            product_id = p.get('product_idx', p.get('product_name', p.get('name', 'unknown')))
            
            product_vector = p.get('product_vector', np.zeros(18))
            if isinstance(product_vector, list):
                product_vector = np.array(product_vector)
                
            # Fallback if product vector was not encoded or is not 18d
            if len(product_vector) != 18:
                # pad or slice to make exactly 18
                new_p = np.zeros(18)
                boundary = min(18, len(product_vector))
                new_p[:boundary] = product_vector[:boundary]
                product_vector = new_p
                
            score = self.get_ucb_score(product_id, user_vector, product_vector)
            
            scored_products.append({
                'product': p,
                'score': float(score)
            })
            
        # Sort descending by score
        scored_products.sort(key=lambda x: x['score'], reverse=True)
        
        # Return top 10 safest optimized recommendations
        return [item['product'] for item in scored_products[:10]]
