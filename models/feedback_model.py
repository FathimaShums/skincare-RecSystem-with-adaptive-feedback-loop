import json
import os
import numpy as np

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        # You could also add handling for numpy floats/ints if needed
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return super(NumpyEncoder, self).default(obj)

class UserProfile:
    def __init__(self):
        self.profile_path = "user_profile.json"
        self.profile = {
            "texture_pref": {"gel": 0, "cream": 0},
            "ingredient_pref": {},
            "avoid": {},
            "feedback_history": [],
        }
        self.load()

    def load(self):
        if os.path.exists(self.profile_path):
            with open(self.profile_path, "r") as f:
                self.profile = json.load(f)

    def save(self):
        with open(self.profile_path, "w") as f:
            json.dump(self.profile, f, cls=NumpyEncoder, indent=2)

    # Adaptive methods removed for now to focus on Ontology Layer
