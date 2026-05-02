# 🧴 K-Beauty Skincare Recommender

Welcome to the **K-Beauty Skincare Recommender**! This is an advanced AI-powered application designed to analyze skincare products and provide personalized recommendations based on your unique skin profile, concerns, and strict ingredient safety standards.

## 🌟 Overview

The K-Beauty Skincare Recommender goes beyond simple filtering. It uses a combination of data processing, rule-based filtering, and similarity scoring to find the perfect match for your skin. It takes into account:
- **Skin Type:** (e.g., Oily, Dry, Sensitive)
- **Skin Concerns:** (e.g., Acne, Aging, Redness)
- **Special Conditions:** (e.g., Pregnancy, Fungal Acne, Eczema)
- **Budget & Category Preferences**

## ✨ Key Features

- **Personalized Profile Creation**: Define your skin type and specific concerns to tailor recommendations.
- **Ingredient Analysis**: The system analyzes product ingredients against known safety standards and your specific conditions (e.g., flagging ingredients not safe for pregnancy).
- **Smart Filtering**: Filters products by category and budget constraints.
- **Transparency**: Every recommendation currently focuses on ingredient safety. Future updates will include a detailed "Why this matches you" explanation.
- **Interactive UI**: Built with Streamlit for a fast, responsive, and easy-to-use web interface.

## 📂 Project Structure

```
kbeauty_recommender/
├── app/
│   └── ui_streamlit.py       # Main Streamlit application file (Frontend)
├── data/
│   └── ...                   # Data files (products, reviews, etc.)
├── models/
│   ├── recommender.py        # Core recommendation logic
│   ├── rules_engine.py       # Rule-based filtering (e.g., safety checks)
│   ├── feedback_model.py     # User feedback and profile management
│   ├── nlp_utils.py          # Natural Language Processing utilities
│   └── ...
├── utils/
│   └── data_preprocess.py    # Data loading and cleaning functions
├── tests/                    # Unit and integration tests
├── requirements.txt          # Python dependencies
├── main.py                   # Helper entry point script
└── user_profile.json         # Stores user profile data
```

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8 or higher is required.

### 1. Clone the Repository
```bash
git clone <repository-url>
cd kbeauty_recommender
```

### 2. Create a Virtual Environment (Recommended)
```bash
# macOS/Linux
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

## 🏃‍♂️ How to Run

To start the application, run the following command from the root directory:

```bash
streamlit run app/ui_streamlit.py
```

The application will launch in your default web browser (usually at `http://localhost:8501`).

## 🧠 How it Works

1.  **Data Ingestion**: The app loads product data and reviews using `utils/data_preprocess.py`.
2.  **User Input**: You provide your skin details via the sidebar in the Streamlit UI.
3.  **Filtration & Scoring**:
    *   **Rules Engine**: Filters out products containing ingredients that conflict with your "Avoid" list (e.g., allergens, pregnancy-unsafe components).
    *   **Recommender**: Calculates a compatibility score based on your profile and product attributes.
4.  **Result Display**: The top matches are displayed with scores. Detailed conversational explanations for each match are planned for a future release.

## 🛠️ Tech Stack

-   **Frontend**: [Streamlit](https://streamlit.io/)
-   **Data Processing**: Pandas, NumPy
-   **Machine Learning / NLP**: Scikit-learn, NLTK, Regex
-   **Language**: Python 3.x

---
*Created for the Advanced Agentic Coding project.*
