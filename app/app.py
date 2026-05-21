import os
import joblib
import faiss
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
nltk.download('punkt')
import warnings
warnings.filterwarnings("ignore")

from sentence_transformers import SentenceTransformer
from textblob import TextBlob




# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Enterprise AI Knowledge Assistant",
    page_icon="🤖",
    layout="wide"
)


# =====================================================
# PATH CONFIGURATION
# =====================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(
    BASE_DIR,
    "..",
    "models"
)

DATASET_PATH = os.path.join(
    MODEL_DIR,
    "rag_pipeline_dataset.pkl"
)

EMBEDDINGS_PATH = os.path.join(
    MODEL_DIR,
    "embeddings.pkl"
)

FAISS_PATH = os.path.join(
    MODEL_DIR,
    "faiss_index.index"
)


# =====================================================
# LOAD FILES
# =====================================================
sample_df = joblib.load(DATASET_PATH)

embeddings = joblib.load(EMBEDDINGS_PATH)

index = faiss.read_index(FAISS_PATH)


# =====================================================
# LOAD EMBEDDING MODEL
# =====================================================
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# =====================================================
# TITLE
# =====================================================
st.title(
    "Enterprise AI Knowledge Assistant"
)

st.markdown("""
This AI-powered enterprise assistant uses:

- Retrieval-Augmented Generation (RAG)
- Vector Database (FAISS)
- NLP Semantic Search
- Sentiment Analysis
- Intelligent Ticket Retrieval

The system helps enterprises retrieve historical support knowledge
and generate intelligent contextual support recommendations.
""")


# =====================================================
# SENTIMENT ANALYSIS
# =====================================================
def analyze_query_sentiment(query):

    polarity = TextBlob(query).sentiment.polarity

    if polarity < -0.3:
        return "Angry"

    elif polarity < 0:
        return "Frustrated"

    elif polarity == 0:
        return "Neutral"

    else:
        return "Positive"


# =====================================================
# RETRIEVAL FUNCTION
# =====================================================
def retrieve_similar_tickets(
    query,
    top_k=5
):

    query_embedding = embedding_model.encode(
        [query]
    )

    distances, indices = index.search(
        np.array(query_embedding).astype("float32"),
        top_k
    )

    results = []

    for idx in indices[0]:

        results.append(
            sample_df.iloc[idx]
        )

    return pd.DataFrame(results)


# =====================================================
# INTELLIGENT RAG RESPONSE
# =====================================================
def intelligent_rag_response(query):

    emotion = analyze_query_sentiment(query)

    retrieved_docs = retrieve_similar_tickets(
        query,
        top_k=3
    )

    final_response = ""

    final_response += f"""
Detected Customer Emotion:
{emotion}

"""

    if emotion == "Angry":

        final_response += """
⚠ High-priority customer detected.
Recommend immediate escalation.

"""

    elif emotion == "Frustrated":

        final_response += """
⚠ Customer dissatisfaction detected.
Recommend empathetic support response.

"""

    final_response += "### Relevant Historical Solutions\n"

    for i, row in retrieved_docs.iterrows():

        final_response += f"""
-----------------------------------

Issue:
{row['issue_description']}

Recommended Resolution:
{row['resolution_notes']}

Priority:
{row['priority']}

Category:
{row['category']}

Sentiment:
{row['sentiment']}

"""

    return final_response, retrieved_docs, emotion


# =====================================================
# SIDEBAR
# =====================================================
st.sidebar.header("⚙ AI Assistant Settings")

top_k = st.sidebar.slider(
    "Number of Retrieved Tickets",
    1,
    10,
    3
)


# =====================================================
# CHAT INPUT
# =====================================================
st.subheader("Enterprise AI Chat")

user_query = st.text_area(
    "Enter Customer Issue",
    placeholder="Example: My payment failed and I am very frustrated..."
)


# =====================================================
# GENERATE RESPONSE
# =====================================================
if st.button("Generate AI Response"):

    if user_query.strip() == "":

        st.warning("Please enter a query.")

    else:

        response, retrieved_docs, emotion = intelligent_rag_response(
            user_query
        )

        # =============================================
        # AI RESPONSE
        # =============================================
        st.markdown("---")

        st.subheader("AI Assistant Response")

        st.success(response)


        # =============================================
        # EMOTION ANALYSIS
        # =============================================
        st.markdown("---")

        st.subheader("Sentiment Intelligence")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Detected Emotion",
                emotion
            )

        with col2:

            st.metric(
                "Retrieved Solutions",
                len(retrieved_docs)
            )


        # =============================================
        # RETRIEVED TICKETS
        # =============================================
        st.markdown("---")

        st.subheader("Retrieved Enterprise Knowledge")

        st.dataframe(
            retrieved_docs[[
                "issue_description",
                "resolution_notes",
                "priority",
                "category",
                "sentiment"
            ]],
            use_container_width=True
        )


        # =============================================
        # PRIORITY VISUALIZATION
        # =============================================
        st.markdown("---")

        st.subheader("Priority Distribution")

        fig, ax = plt.subplots(figsize=(6,4))

        retrieved_docs["priority"].value_counts().plot(
            kind="bar",
            ax=ax
        )

        ax.set_title("Retrieved Ticket Priorities")

        st.pyplot(fig)


        # =============================================
        # SENTIMENT VISUALIZATION
        # =============================================
        st.markdown("---")

        st.subheader("Retrieved Ticket Sentiments")

        fig2, ax2 = plt.subplots(figsize=(6,4))

        sns.countplot(
            x=retrieved_docs["sentiment"],
            ax=ax2
        )

        ax2.set_title("Sentiment Distribution")

        st.pyplot(fig2)


        # =============================================
        # BUSINESS INSIGHTS
        # =============================================
        st.markdown("---")

        st.subheader("Enterprise Insights")

        avg_complexity = retrieved_docs[
            "issue_complexity_score"
        ].mean()

        avg_satisfaction = retrieved_docs[
            "customer_satisfaction_score"
        ].mean()

        st.info(f"""
### AI Knowledge Intelligence Summary

The AI assistant analyzed:

- Semantic similarity
- Historical issue patterns
- Customer sentiment
- Ticket priorities
- Resolution intelligence

### Key Insights

- Average Issue Complexity Score:
  {avg_complexity:.2f}

- Average Customer Satisfaction:
  {avg_satisfaction:.2f}

### AI Capabilities

- Retrieval-Augmented Generation (RAG)
- Vector Database Search
- Semantic Knowledge Retrieval
- Sentiment-Aware Intelligence
- Enterprise Decision Support
""")


# =====================================================
# FOOTER
# =====================================================
st.markdown("---")

st.caption(
    "Built with RAG, FAISS, NLP, Sentence Transformers, Streamlit, and Enterprise AI Intelligence"
)