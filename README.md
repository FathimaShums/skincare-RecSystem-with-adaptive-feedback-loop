# 🧴 Skincare Recommender

Welcome to the **Skincare Recommender**! This is an advanced AI-powered application designed to analyze skincare products and provide personalized recommendations based on your unique skin profile, concerns, medical safety rules, and adaptive feedback learning.

## 🌟 Overview

The Skincare Recommender utilizes a dual-layer recommendation framework:
1. **Clinical Safety/Rules Engine**: A rule-based expert system that enforces strict ingredient safety constraints (e.g., automatically filtering out retinoids during pregnancy, or flag warning ingredients like glycolic acid for rosacea/sensitive skin).
2. **FeedBAL (Episodic Contextual Bandit)**: An adaptive learning model that uses Upper Confidence Bound (UCB) calculations on 43-dimension context vectors (25-dim user context + 18-dim product features) to personalize recommendations over multiple episodes.

---

## ✨ Key Features

- **Rule-based Clinical Safety**: Validates ingredients against skin type, concerns, and active conditions (Pregnancy, Rosacea, Eczema, Fungal Acne, Sensitive Skin).
- **Contextual Personalization**: Learns individual user preferences over time using episodic contextual bandits.
- **Realistic Delay Trials**: Users can start trials ("I am trying this product") to simulate real-world usage (e.g., 28-day wait) before providing feedback.
- **MongoDB Persistence**: Local MongoDB integration automatically saves user profiles, trial lists, and bandit weights ($A$ and $b$ matrices) to resume personalization across sessions.
- **Scientific Evaluation Suite**: Extensive offline simulations, ablation studies, and delay-lag evaluations to measure FeedBAL learning speed and accuracy.

---

## 📂 Project Structure

```
skincareRec/
├── app/
│   └── ui_streamlit.py       # Main Streamlit application file (Frontend UI & state)
├── database/
│   └── db.py                 # MongoDB connector, user creation, matrix serialization, and trials tracking
├── data/
│   └── international.csv     # Product ingredient and attribute dataset
├── models/
│   ├── recommender.py        # Legacy score calculation logic
│   ├── rules_engine.py       # Rule-based filtering (medical safety checks)
│   ├── feedback_model.py     # Local JSON backup for user profile
│   ├── feedbal.py            # Core Episodic Contextual Bandit model (FeedBAL)
│   └── nlp_utils.py          # Natural Language Processing utilities
├── simulation/
│   └── user_simulator.py     # User simulators to generate ground-truth rewards for evaluation
├── evaluation/
│   ├── evaluate.py           # Scientific evaluation script comparing FeedBAL to a static baseline
│   ├── evaluate_realistic.py # Variant C simulator with 1-episode delayed feedback & MongoDB state saving
│   ├── evaluate_ablation.py  # Ablation studies (Variants D and E: no temporal context, top-1 updates only)
│   ├── metrics_summary*.txt  # Text files containing summarized evaluation metrics
│   └── evaluation*.png       # Visual charts plotting learning curves, NDCG, and RMSE
├── tests/
│   └── test_rules_engine.py  # Unit and integration tests (Pytest support)
├── requirements.txt          # Python dependencies
├── main.py                   # Helper entry script
└── user_profile.json         # Stores local fallback user profile data
```

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8 or higher.
- **MongoDB**: A running local MongoDB instance on port `27017` is required to save user profiles and model weights.

### 1. Clone the Repository
```bash
git clone <repository-url>
cd skincareRec
```

### 2. Create a Virtual Environment (Recommended)
```bash
# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate

# Windows
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run MongoDB
Ensure MongoDB is running locally. For macOS:
```bash
brew services start mongodb-community
```

---

## 🏃‍♂️ How to Run

To start the application, run the Streamlit server from the root directory:

```bash
streamlit run app/ui_streamlit.py
```

The application will launch in your default web browser (usually at `http://localhost:8501`). Enter a username on the login screen to retrieve your persisted profile and model weights.

---

## 🧪 Scientific Evaluation

The project includes scripts to evaluate model performance under various experimental configurations.

Run the standard evaluation:
```bash
python evaluation/evaluate.py
```

Run the realistic delayed feedback evaluation (persists simulated runs to MongoDB):
```bash
python evaluation/evaluate_realistic.py
```



---

## 🛠️ Tech Stack

- **Frontend**: [Streamlit](https://streamlit.io/)
- **Database**: MongoDB (via `pymongo`)
- **Data & Numeric Processing**: NumPy, Pandas, Scikit-learn
- **Machine Learning**: Episodic Contextual Bandit (FeedBAL)
- **Testing**: Pytest

---
cb014190