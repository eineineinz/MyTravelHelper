# analyzer.py
# Shared text analysis functions for app.py and the notebook

import re
from transformers import pipeline

SENTIMENT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
ZERO_SHOT_MODEL = "typeform/distilbert-base-uncased-mnli"
NER_MODEL = "dslim/bert-base-NER"

ASPECTS = ["price", "service", "rooms", "food"]
TOPICS = ["accommodation", "dining", "transportation", "sightseeing"]

# Keywords to identify aspects in each clause
ASPECT_KEYWORDS = {
    "price": ["price", "pricey", "expensive", "cheap", "cost", "costly", "money", "value",
              "affordable", "overpriced", "budget", "fee", "paid", "pay"],
    "service": ["staff", "service", "reception", "receptionist", "friendly", "rude", "helpful",
                "manager", "waiter", "waitress", "check-in", "check in", "host"],
    "rooms": ["room", "rooms", "bed", "bathroom", "shower", "clean", "dirty", "view",
              "noisy", "quiet", "spacious", "air conditioner", "towel", "suite"],
    "food": ["food", "breakfast", "lunch", "dinner", "meal", "buffet", "restaurant",
             "delicious", "tasty", "dish", "drink", "coffee", "pho"],
}

# Intent: label name -> descriptive phrase for better zero-shot classification
INTENTS = {
    "book_hotel": "hotel booking",
    "find_restaurant": "restaurant",
    "ask_directions": "route and transportation",
    "plan_itinerary": "travel plan",
    "check_weather": "weather forecast",
}

# Aspect names used in the hypothesis template "The ... is positive/negative"
ASPECT_NOUN = {"price": "price", "service": "service", "rooms": "room", "food": "food"}


def load_models():
    sentiment = pipeline("sentiment-analysis", model=SENTIMENT_MODEL)
    zero_shot = pipeline("zero-shot-classification", model=ZERO_SHOT_MODEL)
    # Use "first" to avoid splitting proper nouns like "Ho" + "##i An"
    ner = pipeline("ner", model=NER_MODEL, aggregation_strategy="first")
    return sentiment, zero_shot, ner


def split_clauses(text):
    # Split review into smaller sentences/clauses
    # Only split on "and" when followed by a new subject (the, a, our, etc.)
    pattern = r"[.!?;,]|\bbut\b|\bthough\b|\balthough\b|\bhowever\b|\bwhile\b|\band (?=the|a|an|our|my|it|they)\b"
    parts = re.split(pattern, text, flags=re.I)
    return [p.strip() for p in parts if len(p.strip().split()) >= 2]


def find_aspects(clause):
    # Use keywords to reliably match aspects in the clause
    low = clause.lower()
    return [a for a, words in ASPECT_KEYWORDS.items()
            if any(re.search(r"\b" + re.escape(w) + r"\b", low) for w in words)]


def overall_sentiment(text, sentiment):
    res = sentiment(text)[0]
    return res["label"], res["score"]


def aspect_sentiment(text, zero_shot, sentiment):
    # For each clause: find aspects, then compute sentiment for each aspect
    # Combine zero-shot ("The <aspect> is positive/negative") with SST-2 sentiment
    # since SST-2 can misclassify phrases like "a bit pricey" while zero-shot can miss "small and noisy"
    results = {}
    for clause in split_clauses(text):
        aspects = find_aspects(clause)
        if not aspects:
            continue
        s = sentiment(clause)[0]
        sst_pos = s["score"] if s["label"] == "POSITIVE" else 1 - s["score"]
        for aspect in aspects:
            r = zero_shot(clause, candidate_labels=["positive", "negative"],
                          hypothesis_template="The " + ASPECT_NOUN[aspect] + " is {}.")
            zs_pos = r["scores"][r["labels"].index("positive")]
            pos = 0.6 * zs_pos + 0.4 * sst_pos
            label = "POSITIVE" if pos >= 0.5 else "NEGATIVE"
            score = pos if pos >= 0.5 else 1 - pos
            results.setdefault(aspect, []).append({"clause": clause, "label": label, "score": score})
    return results


def detect_topics(text, zero_shot, threshold=0.3):
    res = zero_shot(text, candidate_labels=TOPICS, multi_label=True)
    return [(l, s) for l, s in zip(res["labels"], res["scores"]) if s >= threshold]


def classify_intent(text, zero_shot):
    desc_to_name = {v: k for k, v in INTENTS.items()}
    res = zero_shot(text, candidate_labels=list(INTENTS.values()))
    return [(desc_to_name[l], s) for l, s in zip(res["labels"], res["scores"])]


def extract_entities(text, ner):
    return [(e["word"], e["entity_group"], float(e["score"])) for e in ner(text)]
