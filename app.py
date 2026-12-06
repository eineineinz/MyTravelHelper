import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="MyTravelHelper", layout="wide")

@st.cache_resource
def load_models():
    sentiment = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )
    zero_shot = pipeline(
        "zero-shot-classification",
        model="typeform/distilbert-base-uncased-mnli"
    )
    ner = pipeline(
        "ner",
        model="dslim/bert-base-NER",
        aggregation_strategy="simple"
    )
    return sentiment, zero_shot, ner

st.title("MyTravelHelper - Travel Text Assistant")
st.caption("Powered by local Hugging Face Transformers & Streamlit")

with st.spinner("Loading Hugging Face models (first run may take a moment)..."):
    sentiment_analyzer, zero_shot, ner_extractor = load_models()

tab1, tab2 = st.tabs(["Travel Review Analyzer", "Travel Request Analyzer"])
with tab1:
    st.subheader("Analyze Travel Reviews (Sentiment, Aspects & Topics)")
    default_review = "The hotel room was super clean and the staff were very friendly, though breakfast was a bit pricey."
    review_text = st.text_area("Enter a travel review:", value=default_review, height=120)

    if st.button("Analyze Review", type="primary"):
        if review_text.strip():
            col1, col2, col3 = st.columns(3)

            # 1. Overall Sentiment
            sent_res = sentiment_analyzer(review_text)[0]
            with col1:
                st.markdown("**Overall Sentiment**")
                st.metric(label=sent_res["label"], value=f"{sent_res['score']:.2%}")
            # 2. Aspect-Based Analysis
            aspects = ["price", "service", "rooms", "food"]
            aspect_res = zero_shot(review_text, candidate_labels=aspects, multi_label=True)
            with col2:
                st.markdown("**Aspect-Based Analysis**")
                for label, score in zip(aspect_res["labels"], aspect_res["scores"]):
                    st.write(f"- **{label.capitalize()}**: {score:.2%}")
                    st.progress(float(score))

            # 3. Topic Detection
            topics = ["accommodation", "dining", "transportation", "sightseeing"]
            topic_res = zero_shot(review_text, candidate_labels=topics, multi_label=True)
            with col3:
                st.markdown("**Detected Topics**")
                for label, score in zip(topic_res["labels"], topic_res["scores"]):
                    if score >= 0.3:
                        st.write(f"- **{label.capitalize()}** ({score:.2%})")
        else:
            st.warning("Please enter some text first.")
with tab2:
    st.subheader("Classify Intent & Extract Entities from User Requests")
    default_query = "Can you recommend a cheap hotel near Ben Thanh Market in Ho Chi Minh City?"
    query_text = st.text_input("Enter a travel request:", value=default_query)

    if st.button("Analyze Request", type="primary"):
        if query_text.strip():
            col1, col2 = st.columns(2)

            # 1. Intent Classification
            intents = ["book_hotel", "find_restaurant", "ask_directions", "plan_itinerary", "check_weather"]
            intent_res = zero_shot(query_text, candidate_labels=intents)
            with col1:
                st.markdown("**Detected Intent**")
                top_intent = intent_res["labels"][0]
                top_score = intent_res["scores"][0]
                st.success(f"**{top_intent}** ({top_score:.2%})")
            # 2. Entity Extraction (NER)
            entities = ner_extractor(query_text)
            with col2:
                st.markdown("**Extracted Entities**")
                if entities:
                    for ent in entities:
                        st.write(f"- **{ent['word']}** → `{ent['entity_group']}` ({ent['score']:.2%})")
                else:
                    st.info("No named entities detected.")
        else:
            st.warning("Please enter a request first.")