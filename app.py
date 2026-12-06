import streamlit as st
import analyzer

st.set_page_config(page_title="MyTravelHelper", layout="wide")


@st.cache_resource
def load_models():
    return analyzer.load_models()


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
            label, score = analyzer.overall_sentiment(review_text, sentiment_analyzer)
            with col1:
                st.markdown("**Overall Sentiment**")
                st.metric(label=label, value=f"{score:.2%}")

            # 2. Aspect-Based Sentiment
            aspect_res = analyzer.aspect_sentiment(review_text, zero_shot, sentiment_analyzer)
            with col2:
                st.markdown("**Aspect-Based Sentiment**")
                if aspect_res:
                    for aspect, items in aspect_res.items():
                        for it in items:
                            icon = "🟢" if it["label"] == "POSITIVE" else "🔴"
                            st.write(f"{icon} **{aspect.capitalize()}**: {it['label']} ({it['score']:.0%})")
                            st.caption(f"\"{it['clause']}\"")
                else:
                    st.info("No aspect (price, service, rooms, food) found in this review.")

            # 3. Topic Detection
            topic_res = analyzer.detect_topics(review_text, zero_shot)
            with col3:
                st.markdown("**Detected Topics**")
                for label, score in topic_res:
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
            intent_res = analyzer.classify_intent(query_text, zero_shot)
            with col1:
                st.markdown("**Detected Intent**")
                top_intent, top_score = intent_res[0]
                st.success(f"**{top_intent}** ({top_score:.2%})")
                with st.expander("All intent scores"):
                    for name, sc in intent_res:
                        st.write(f"- {name}: {sc:.2%}")

            # 2. Entity Extraction (NER)
            entities = analyzer.extract_entities(query_text, ner_extractor)
            with col2:
                st.markdown("**Extracted Entities**")
                if entities:
                    for word, group, sc in entities:
                        st.write(f"- **{word}** → `{group}` ({sc:.2%})")
                else:
                    st.info("No named entities detected.")
        else:
            st.warning("Please enter a request first.")
