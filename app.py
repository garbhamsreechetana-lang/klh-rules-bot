"""Web portal for the Academic Rules Assistant."""
import streamlit as st

import rag

st.set_page_config(page_title="KLH Academic Rules Assistant", page_icon="🎓")
st.title("🎓 Academic Rules Assistant")
st.caption("Answers only from the Y25 B.Tech (AI & DS) regulations, with page citations.")

SAMPLES = [
    "What is the minimum attendance needed for course promotion?",
    "Under absolute grading, what grade does 72% get?",
    "Who is eligible for a betterment exam?",
    "What are the penalties for impersonation in an examination?",
    "Can I change my branch?",
]


@st.cache_resource(show_spinner="Reading the regulations (first load only)...")
def load_index():
    return rag.Index()


def show(message):
    with st.chat_message(message["role"]):
        st.markdown(message["text"])
        for source in message.get("sources", []):
            label = f"📄 {source['section']} · {rag.page_label(source['pages'])}"
            with st.expander(label):
                st.text(source["text"])


try:
    index = load_index()
except Exception as err:
    st.error(f"Could not start: {err}")
    st.stop()

if index.warnings:
    # Do not keep a partly built index: the next visit rebuilds it.
    load_index.clear()
    for warning in index.warnings:
        st.warning(warning)

with st.sidebar:
    st.header("Try a question")
    picked = next((q for q in SAMPLES if st.button(q, use_container_width=True)), None)
    if st.button("Clear chat"):
        st.session_state.history = []

history = st.session_state.setdefault("history", [])
for item in history:
    show(item)

question = st.chat_input("Ask about attendance, grading, registration, exams...") or picked
if question:
    history.append({"role": "user", "text": question})
    show(history[-1])
    with st.spinner("Searching the regulations..."):
        try:
            text, sources = rag.answer(index, question)
        except Exception as err:
            text, sources = f"The AI service is busy. Please try again in a minute.\n\n`{err}`", []
    history.append({"role": "assistant", "text": text, "sources": sources})
    show(history[-1])
