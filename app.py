from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import streamlit as st
from nltk.stem import PorterStemmer
from nltk.tokenize import wordpunct_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


APP_DIR = Path(__file__).resolve().parent
KNOWLEDGE_BASE_PATH = APP_DIR / "knowledge_base.json"
DEFAULT_MATCH_THRESHOLD = 0.22


def load_default_knowledge_base() -> list[dict[str, Any]]:
    with KNOWLEDGE_BASE_PATH.open("r", encoding="utf-8") as source:
        records = json.load(source)
    return validate_records(records)


def validate_records(records: Any) -> list[dict[str, Any]]:
    if not isinstance(records, list) or not records:
        raise ValueError("The knowledge base must be a non-empty JSON list.")

    validated: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"FAQ item {index} must be an object.")
        question = record.get("question")
        answer = record.get("answer")
        aliases = record.get("aliases", [])
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"FAQ item {index} needs a non-empty 'question'.")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"FAQ item {index} needs a non-empty 'answer'.")
        if not isinstance(aliases, list) or any(not isinstance(alias, str) for alias in aliases):
            raise ValueError(f"FAQ item {index} 'aliases' must be a list of strings.")
        validated.append(
            {
                "question": question.strip(),
                "aliases": [alias.strip() for alias in aliases if alias.strip()],
                "answer": answer.strip(),
            }
        )
    return validated


def preprocess(text: str) -> list[str]:
    """Lowercase, tokenize, remove punctuation-only tokens, and stem English words."""
    stemmer = PorterStemmer()
    tokens = wordpunct_tokenize(text.lower())
    return [stemmer.stem(token) for token in tokens if re.search(r"[a-z0-9]", token)]


class FAQMatcher:
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records
        self.variant_to_record: list[int] = []
        variants: list[str] = []
        for record_index, record in enumerate(records):
            for variant in [record["question"], *record["aliases"]]:
                variants.append(variant)
                self.variant_to_record.append(record_index)

        self.vectorizer = TfidfVectorizer(
            tokenizer=preprocess,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
        )
        self.question_vectors = self.vectorizer.fit_transform(variants)

    def match(self, question: str, threshold: float) -> tuple[dict[str, Any] | None, float]:
        cleaned_question = question.strip()
        if not cleaned_question:
            return None, 0.0

        query_vector = self.vectorizer.transform([cleaned_question])
        scores = cosine_similarity(query_vector, self.question_vectors)[0]
        best_variant_index = int(scores.argmax())
        score = float(scores[best_variant_index])
        if score < threshold:
            return None, score
        record_index = self.variant_to_record[best_variant_index]
        return self.records[record_index], score


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container { max-width: 1040px; padding-top: 2.1rem; padding-bottom: 3rem; }
        [data-testid="stHeader"] { background: rgba(11, 18, 32, 0.78); }
        [data-testid="stSidebar"] { border-right: 1px solid rgba(148, 163, 184, 0.13); }
        .eyebrow { color: #65E5C0; font-size: 0.76rem; font-weight: 700; letter-spacing: 0.16em; text-transform: uppercase; }
        .intro { color: #AAB8CA; font-size: 1.04rem; max-width: 760px; line-height: 1.65; }
        .surface-note { background: #121C2D; border: 1px solid rgba(148, 163, 184, 0.16); border-radius: 14px; padding: 1rem 1.1rem; }
        .surface-note p { margin: 0; color: #C8D4E2; line-height: 1.55; }
        .muted { color: #9AA9BC; font-size: 0.9rem; }
        div[data-testid="stChatMessage"] { border: 1px solid rgba(148, 163, 184, 0.12); border-radius: 14px; }
        div[data-testid="stChatInput"] { border-color: rgba(101, 229, 192, 0.38); }
        </style>
        """,
        unsafe_allow_html=True,
    )


def read_uploaded_records(uploaded_file: Any) -> list[dict[str, Any]]:
    try:
        payload = json.loads(uploaded_file.getvalue().decode("utf-8"))
        return validate_records(payload)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"Could not load that FAQ JSON: {error}") from error


def main() -> None:
    st.set_page_config(
        page_title="Device Troubleshooting Assistant",
        page_icon="C",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()

    st.markdown('<div class="eyebrow">CodeAlpha · AI Internship · Task 02</div>', unsafe_allow_html=True)
    st.title("Device troubleshooting assistant")
    st.markdown(
        '<p class="intro">Describe a common problem with a laptop, phone, Wi-Fi connection, or printer. '
        'The assistant cleans and stems the text, then ranks the FAQ entries with TF-IDF and cosine similarity.</p>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.subheader("Knowledge base")
        st.caption("Use the starter FAQs or load your own JSON file.")
        uploaded_file = st.file_uploader("Load FAQ JSON", type=["json"], help="Each entry needs question and answer fields. aliases is optional.")
        threshold = st.slider(
            "Minimum match score",
            min_value=0.0,
            max_value=0.8,
            value=DEFAULT_MATCH_THRESHOLD,
            step=0.01,
            help="Higher values make the assistant more cautious about returning an answer.",
        )
        st.divider()
        st.markdown("**Example questions**")
        st.markdown(
            "- My laptop will not connect to Wi-Fi\n"
            "- My printer says it is offline\n"
            "- My phone will not charge"
        )
        st.caption("Edit `knowledge_base.json` to change the FAQs or add another device type.")

    try:
        records = read_uploaded_records(uploaded_file) if uploaded_file else load_default_knowledge_base()
        matcher = FAQMatcher(records)
    except ValueError as error:
        st.error(str(error))
        st.stop()

    top_left, top_right = st.columns([3, 1])
    with top_left:
        st.markdown(
            '<div class="surface-note"><p><strong>Starter topic:</strong> everyday device troubleshooting. '
            'The sample covers laptops, Wi-Fi, printers, and phones. For swelling batteries, liquid damage, smoke, or burning smells, stop using the device and seek qualified repair.</p></div>',
            unsafe_allow_html=True,
        )
    with top_right:
        st.metric("FAQs loaded", len(records))

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Hi! Describe what is going wrong with your laptop, phone, Wi-Fi, or printer. I can suggest basic checks from the FAQ list.",
            }
        ]

    clear_col, score_col = st.columns([1, 5])
    with clear_col:
        if st.button("Clear conversation", type="secondary"):
            st.session_state.messages = []
            st.rerun()
    with score_col:
        st.markdown('<div class="muted">Answers come only from the loaded FAQ list. A low match gets a fallback instead of a guess.</div>', unsafe_allow_html=True)

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Describe the device problem")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        matched_record, score = matcher.match(prompt, threshold)
        if matched_record is None:
            response = "I couldn't find a close enough FAQ match. Try rephrasing the question, or ask your coordinator for details that are not in the knowledge base."
        else:
            response = f"{matched_record['answer']}\n\n*Matched FAQ: {matched_record['question']} · Similarity score: {score:.2f}*"
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.rerun()


if __name__ == "__main__":
    main()
