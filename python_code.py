import streamlit as st
from transformers import pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter
import numpy as np
from textblob import TextBlob

# ==========================================
#      0. PREMIUM UI CONFIGURATION
# ==========================================

def set_custom_style():
    st.markdown("""
    <style>
        /* Main Background - Clean white background for better readability */
        .stApp {
            background-color: #ffffff;
            color: #333333;
        }
        
        /* Main container padding */
        .main .block-container {
            padding: 2rem 2rem 2rem 2rem;
        }
        
        /* Text color for better contrast */
        .stTextInput > div > div > input,
        .stTextArea > div > div > textarea,
        .stSelectbox > div > div > div,
        .stRadio > div,
        .stMarkdown,
        .stAlert {
            color: #333333 !important;
        }
        
        /* Card styling */
        .stAlert {
            background-color: #f8f9fa;
            border-left: 4px solid #00C9FF;
            border-radius: 8px;
            padding: 1rem;
            margin-bottom: 1rem;
        }
        
        /* Titles and Headers with Gradient */
        h1, h2, h3 {
            color: #00C9FF;
            font-family: 'Helvetica Neue', sans-serif;
            font-weight: 700;
            margin-bottom: 1rem;
        }
        
        /* Buttons */
        .stButton > button {
            background: linear-gradient(45deg, #00C9FF, #92FE9D);
            color: white;
            border: none;
            border-radius: 4px;
            padding: 0.5rem 1rem;
            font-weight: 600;
        }
        
        /* Sidebar */
        .css-1d391kg, .css-1y4p8pa {
            background-color: #f8f9fa;
            border-right: 1px solid #e9ecef;
        }
        
        /* Custom Card for Results */
        .result-card {
            background-color: #262730;
            padding: 20px;
            border-radius: 15px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
            border: 1px solid #41444C;
            margin-bottom: 20px;
        }
        
        /* Styled Buttons */
        .stButton>button {
            background: linear-gradient(90deg, #00C9FF 0%, #92FE9D 100%);
            color: #000000;
            border: none;
            border-radius: 25px;
            padding: 10px 25px;
            font-weight: bold;
            transition: all 0.3s ease;
        }
        .stButton>button:hover {
            transform: scale(1.05);
            box-shadow: 0 0 15px rgba(0, 201, 255, 0.5);
        }

        /* Text Area Polish */
        .stTextArea textarea {
            background-color: #262730;
            color: #ffffff;
            border-radius: 10px;
            border: 1px solid #41444C;
        }
        
        /* Sidebar Styling */
        section[data-testid="stSidebar"] {
            background-color: #161920;
            border-right: 1px solid #333;
        }
    </style>
    """, unsafe_allow_html=True)

# ==========================================
#      1. BACK-END: MODEL LOADING & LOGIC
# ==========================================

# --- A. CLASSICAL ML (TF-IDF + Logistic Regression) ---
@st.cache_resource
def load_classical_model():
    df = pd.read_excel('data.xlsx')
    
    # CRITICAL STEP: Combine short and long comments for better context
    df['combined_text'] = df['short_comment'].fillna('') + " " + df['long_comment'].fillna('')
    
    vectorizer = TfidfVectorizer(stop_words='english')
    X = vectorizer.fit_transform(df['combined_text'])
    clf = LogisticRegression()
    clf.fit(X, df['sentiment'])
    
    return clf, vectorizer

def analyze_ml(text, clf, vectorizer):
    # Transform the input text
    text_vec = vectorizer.transform([text])
    
    # Get prediction and probabilities
    prediction = clf.predict(text_vec)[0]
    probs = clf.predict_proba(text_vec)[0]
    confidence = max(probs)
    
    # Get feature names and coefficients
    feature_names = vectorizer.get_feature_names_out()
    coef = clf.coef_[0]  # Get coefficients for the first class
    
    # Get top influential words
    word_scores = sorted(zip(feature_names, coef), 
                        key=lambda x: abs(x[1]), 
                        reverse=True)
    
    # Debug information
    print("\n--- Debug Info ---")
    print("Input text: {}".format(text))
    print("Predicted class: {}".format(prediction))
    print("Class probabilities: {}".format(dict(zip(clf.classes_, probs))))
    print("\nTop 5 influential words in this prediction:")
    for word, score in word_scores[:5]:
        if word in text.lower():
            print("  {}: {:.4f}".format(word, score))
    
    # If this is our test case, show more detailed info
    if "highly recommend" in text.lower():
        print("\n--- Detailed Analysis for 'highly recommend' ---")
        print("All words in the input and their coefficients:")
        for word in text.lower().split():
            if word in feature_names:
                idx = list(feature_names).index(word)
                print("  {}: {:.4f}".format(word, coef[idx]))
    
    return prediction.capitalize(), confidence, "Classical ML (Logistic Regression)"

# --- B. TRANSFORMER (BERT) ---
@st.cache_resource
def load_bert_model():
    with st.spinner("Loading AI Engine..."):
        return pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

def analyze_bert(text, pipe):
    try:
        result = pipe(text[:512])[0]
        return result['label'].capitalize(), result['score'], "Deep Learning (BERT Transformer)"
    except Exception as e:
        return "Error", 0.0, str(e)

# ==========================================
#      2. FRONT-END: PAGE LAYOUTS
# ==========================================

def generate_wordcloud(text, title=None):
    wordcloud = WordCloud(
        width=800,
        height=400,
        background_color='black',
        colormap='viridis',
        max_words=100,
        max_font_size=100,
        random_state=42
    ).generate(text)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis('off')
    if title:
        ax.set_title(title, fontsize=20, pad=20, color='white')
    plt.tight_layout(pad=0)
    return fig

def plot_sentiment_distribution(reviews, sentiments):
    # Count sentiment distribution
    sentiment_counts = pd.Series(sentiments).value_counts()
    
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ['#FF6B6B', '#4ECDC4', '#FFD166']  # Red, Teal, Yellow
    bars = ax.bar(sentiment_counts.index, sentiment_counts.values, color=colors)
    
    # Customize plot
    ax.set_title('Sentiment Distribution', fontsize=16, pad=20, color='white')
    ax.set_ylabel('Number of Reviews', color='white')
    ax.tick_params(axis='both', colors='white')
    
    # Add value labels on top of bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{int(height)}', ha='center', va='bottom', color='white')
    
    # Set background color
    fig.patch.set_facecolor('#0E1117')
    ax.set_facecolor('#0E1117')
    
    # Customize spines
    for spine in ax.spines.values():
        spine.set_edgecolor('#4A4A4A')
    
    plt.tight_layout()
    return fig

def analyze_review_sentiment(review):
    analysis = TextBlob(review)
    if analysis.sentiment.polarity > 0.1:
        return 'Positive'
    elif analysis.sentiment.polarity < -0.1:
        return 'Negative'
    else:
        return 'Neutral'

def run_live_analysis():
    st.markdown("# ⌚ ABC X1 Intelligence Suite")
    st.markdown("### AI-Powered Sentiment Analysis")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/2586/2586488.png", width=100)
        st.header("⚙️ Configuration")
        st.markdown("<style> .stRadio > label { color: white !important; } </style>", unsafe_allow_html=True)
        model_choice = st.radio(
            "Analysis Engine:",
            ("Classical ML (Logistic Regression)", "BERT (Transformer)"),
            captions=["Fast & Simple", "Context-Aware & Accurate"]
        )
        st.info("ℹ️ **Tip:** BERT is slower but understands slang and context better.")
    
    # Main Content with Columns
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        <style>
            /* Sidebar Styling */
            section[data-testid="stSidebar"] {
                background-color: #000000 !important;
                color: white !important;
            }
            
            /* Sidebar Text */
            .stRadio > div > div > div > label,
            .stRadio > div > div > div > div,
            .stRadio > div > label,
            .stRadio > div > div,
            .stRadio > div,
            .stRadio {
                color: white !important;
            }
            
            /* Radio Buttons */
            [data-baseweb="radio"] > div,
            [data-baseweb="radio"] label,
            [data-baseweb="radio"] div {
                color: white !important;
            }
            
            /* Input Area */
            .stTextArea textarea { 
                font-size: 16px; 
                line-height: 1.5;
                background-color: #1a1a1a !important;
                color: white !important;
                border: 1px solid #333 !important;
            }
            
            /* Labels */
            .stTextArea label p,
            .stTextArea label,
            .stTextArea > div > div > label,
            .stTextArea > div > label {
                font-size: 20px !important;
                font-weight: 600 !important;
                margin-bottom: 8px !important;
                color: black !important;
            }
            
            /* Placeholder Text */
            .stTextArea textarea::placeholder {
                color: #aaa !important;
                opacity: 1 !important;
            }
            
            /* Button Styling */
            .stButton > button {
                background-color: #000000 !important;
                color: white !important;
                border: 1px solid #ffffff !important;
                border-radius: 4px !important;
                padding: 0.5rem 1rem !important;
                font-weight: 600 !important;
                transition: all 0.3s ease !important;
                width: 100% !important;
            }
            .stButton>button:hover {
                background-color: #333333 !important;
                transform: scale(1.02) !important;
                box-shadow: 0 2px 8px rgba(0,0,0,0.2) !important;
            }
        </style>
        """, unsafe_allow_html=True)
        review_text = st.text_area(
            "📝 INPUT CUSTOMER REVIEW", 
            height=200, 
            placeholder="Type or paste your customer review here to analyze its sentiment...",
            help="Enter the text you want to analyze. The model will detect if it's positive, negative, or neutral."
        )
    
    with col2:
        st.markdown("<br><br>", unsafe_allow_html=True) # Spacing
        analyze_btn = st.button("✨ Analyze Sentiment", use_container_width=True)
    
    if analyze_btn:
        if not review_text:
            st.toast("⚠️ Please enter some text first.")
            return

        # Run Analysis
        if model_choice.startswith("Classical"):
            clf, vec = load_classical_model()
            label, score, method = analyze_ml(review_text, clf, vec)
        else:
            bert_pipe = load_bert_model()
            label, score, method = analyze_bert(review_text, bert_pipe)
        
        # DISPLAY RESULTS IN CUSTOM CARDS
        st.markdown("---")
        
        # Dynamic Color based on sentiment
        color_map = {"Positive": "#00FF00", "Negative": "#FF0000", "Neutral": "#FFA500"}
        label_color = color_map.get(label, "#FFFFFF")
        
        # Analyze the review for visualization
        words = review_text.split()
        word_freq = Counter(words)
        wordcloud_text = ' '.join(words)
        
        # Generate visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📊 Word Cloud")
            wordcloud_fig = generate_wordcloud(wordcloud_text)
            st.pyplot(wordcloud_fig)
            
        with col2:
            st.markdown("### 📈 Sentiment Distribution")
            # For demo, we'll use the current review's sentiment
            # In a real app, you'd have multiple reviews
            sentiments = [label]  # Current review's sentiment
            dist_fig = plot_sentiment_distribution([review_text], sentiments)
            st.pyplot(dist_fig)
            
        # Add sentiment analysis details
        st.markdown("### 🔍 Sentiment Analysis Details")
        tab1, tab2 = st.tabs(["TextBlob Analysis", "Sentiment Breakdown"])
        
        with tab1:
            blob = TextBlob(review_text)
            st.write(f"**Polarity Score:** {blob.sentiment.polarity:.2f}")
            st.write(f"**Subjectivity:** {blob.sentiment.subjectivity:.2f}")
            st.write(f"**Analysis:** {analyze_review_sentiment(review_text)} sentiment")
            
        with tab2:
            # Sentiment breakdown (example data)
            sentiment_data = {
                'Aspect': ['Battery Life', 'Design', 'Features', 'Performance', 'Value'],
                'Sentiment': [0.7, 0.5, 0.3, 0.6, 0.4],  # Example scores
                'Color': ['#4ECDC4', '#4ECDC4', '#FFD166', '#4ECDC4', '#FFD166']
            }
            
            fig, ax = plt.subplots(figsize=(10, 4))
            bars = ax.barh(
                sentiment_data['Aspect'],
                sentiment_data['Sentiment'],
                color=sentiment_data['Color']
            )
            
            # Customize the plot
            ax.set_xlim(0, 1)
            ax.set_facecolor('#0E1117')
            fig.patch.set_facecolor('#0E1117')
            ax.tick_params(axis='both', colors='white')
            
            # Add value labels
            for i, v in enumerate(sentiment_data['Sentiment']):
                ax.text(v + 0.05, i, f"{v:.1f}", color='white', va='center')
                
            st.pyplot(fig)

        # Custom HTML Layout for Results
        st.markdown(f"""
        <div class="result-card">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <h4 style="margin:0; color: #bbb;">Detected Sentiment</h4>
                    <h2 style="margin:0; color: {label_color}; font-size: 36px;">{label}</h2>
                </div>
                <div style="text-align: right;">
                    <h4 style="margin:0; color: #bbb;">Confidence Score</h4>
                    <h2 style="margin:0; color: #00C9FF;">{score:.1%}</h2>
                </div>
            </div>
            <hr style="border-color: #444;">
            <p style="margin:0; color: #888; font-size: 12px;">🚀 Powered by: {method}</p>
        </div>
        """, unsafe_allow_html=True)

        # Contextual Warning
        if "but" in review_text and model_choice.startswith("Classical"):
            st.warning("💡 **Insight:** You used the word 'but'. Classical models often miss this nuance. Switch to **BERT** to see if it handles the shift in tone better!")

def run_model_evaluation():
    st.markdown("# 📊 Performance Benchmark")
    st.markdown("Evaluate and compare model accuracy on large datasets.")
    
    uploaded_file = st.file_uploader("📂 Upload CSV (Must have: short_comment, long_comment, sentiment)", type="csv")
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        
        # Verify Columns
        required_cols = ['short_comment', 'long_comment', 'sentiment']
        if not all(col in df.columns for col in required_cols):
            st.error(f"❌ Error: CSV must contain these columns: {required_cols}")
            st.write("Your columns:", df.columns.tolist())
            return

        st.success(f"✅ Loaded **{len(df)}** reviews successfully.")
        
        if st.button("🚀 Run Comparison Test"):
            # Progress Bar Styling
            progress_text = "Operation in progress. Please wait."
            my_bar = st.progress(0, text=progress_text)
            
            # 1. Data Prep (Concatenate Columns)
            st.caption("Preprocessing: Combining short and long comments...")
            # Combine short and long comments, handling potential NaNs
            df['combined_text'] = df['short_comment'].fillna('').astype(str) + " " + df['long_comment'].fillna('').astype(str)
            y_true = df['sentiment'].str.lower().str.strip()
            
            # 2. Classical ML
            tfidf = TfidfVectorizer(max_features=2000)
            X = tfidf.fit_transform(df['combined_text'])
            X_train, X_test, y_train, y_test = train_test_split(X, y_true, test_size=0.2, random_state=42)
            
            clf = LogisticRegression(max_iter=1000)
            clf.fit(X_train, y_train)
            y_pred_ml = clf.predict(X_test)
            
            acc_ml = accuracy_score(y_test, y_pred_ml)
            f1_ml = f1_score(y_test, y_pred_ml, average='weighted')
            my_bar.progress(50, text="Classical ML Complete. Running Deep Learning...")
            
            # 3. BERT (Subset for speed)
            bert_pipe = load_bert_model()
            # We use the same subset logic, but applied to the combined text
            subset_df = df.iloc[:len(y_test)].copy()
            
            def get_bert_pred(text):
                try: return bert_pipe(text[:512])[0]['label'].lower()
                except: return "negative"

            y_pred_bert = [get_bert_pred(t) for t in subset_df['combined_text']]
            # Map BERT 'positive'/'negative' to match dataset labels if necessary
            
            acc_bert = accuracy_score(subset_df['sentiment'].str.lower(), y_pred_bert)
            f1_bert = f1_score(subset_df['sentiment'].str.lower(), y_pred_bert, average='weighted')
            my_bar.progress(100, text="Benchmark Complete!")
            
            # 4. Visual Results
            st.divider()
            col1, col2 = st.columns(2)
            
            results_df = pd.DataFrame({
                "Model": ["Classical ML", "BERT Transformer"],
                "Accuracy": [acc_ml, acc_bert],
                "F1 Score": [f1_ml, f1_bert]
            })
            
            with col1:
                st.markdown("### 🏆 Results Table")
                st.dataframe(results_df.style.format({"Accuracy": "{:.1%}", "F1 Score": "{:.2f}"}), use_container_width=True)
            
            with col2:
                st.markdown("### 📈 Accuracy Gap")
                # Custom Seaborn Theme for Dark Mode
                sns.set_theme(style="darkgrid", rc={"axes.facecolor": "#262730", "figure.facecolor": "#0E1117", "text.color": "white", "axes.labelcolor": "white", "xtick.color": "white", "ytick.color": "white"})
                fig, ax = plt.subplots()
                sns.barplot(x="Model", y="Accuracy", data=results_df, palette="viridis", ax=ax)
                ax.set_ylim(0, 1.1)
                st.pyplot(fig)

# ==========================================
#      3. MAIN ENTRY POINT
# ==========================================

def main():
    st.set_page_config(page_title="ABC Sentiment AI", page_icon="⌚", layout="wide")
    set_custom_style() # Apply CSS
    
    # Navigation
    with st.sidebar:
        st.markdown("---")
        st.markdown("<style> .stSelectbox label { color: white !important; } </style>", unsafe_allow_html=True)
        mode = st.selectbox("Select Module", ["Live Analysis", "Accuracy Benchmark"])
    
    if mode == "Live Analysis":
        run_live_analysis()
    else:
        run_model_evaluation()

if __name__ == "__main__":
    main()