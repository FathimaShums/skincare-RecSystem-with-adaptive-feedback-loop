import json
import os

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
            json.dump(self.profile, f, indent=2)

    # Adaptive methods removed for now to focus on Ontology Layer
