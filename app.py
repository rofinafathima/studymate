import streamlit as st
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from huggingface_hub import InferenceClient
import os
import textwrap
import random
import re
import json

st.set_page_config(page_title="StudyMate", layout="wide")

# ----------------------
# 1) Config
# ----------------------
HF_API_TOKEN = os.getenv("HF_API_TOKEN")  # optional; if using hosted inference
HF_MODEL = "ibm-granite/granite-3.3-2b-instruct"  # changeable
EMBED_MODEL = "all-MiniLM-L6-v2"  # lightweight embedding model

# ----------------------
# 2) Utility functions
# ----------------------
@st.cache_data
def load_embed_model():
    return SentenceTransformer(EMBED_MODEL)

def extract_text_from_pdf_bytes(pdf_bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = []
    for pno in range(doc.page_count):
        page = doc.load_page(pno)
        text = page.get_text("text")
        pages.append((pno + 1, text))
    return pages

def chunk_text(text, max_chars=800, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = max(0, end - overlap)
        if end >= len(text):
            break
    return chunks

def build_faiss_index(embedding_model, texts):
    embeddings = embedding_model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    return index, embeddings

def query_index(embedding_model, index, texts, query, top_k=4):
    q_emb = embedding_model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    distances, idxs = index.search(q_emb, top_k)
    idxs = idxs[0]
    return [(texts[i], float(distances[0][j])) for j, i in enumerate(idxs) if i != -1]

def call_hf_inference_api(prompt, model=HF_MODEL, max_tokens=512, temperature=0.7):
    if HF_API_TOKEN is None:
        raise RuntimeError("HF_API_TOKEN not set. Either set env var or run model locally.")
    client = InferenceClient(token=HF_API_TOKEN)
    resp = client.text_generation(
        model=model,
        prompt=prompt,
        max_new_tokens=max_tokens,
        temperature=temperature,
    )
    return resp

def build_prompt(question, retrieved_chunks):
    header = (
        "You are StudyMate — an assistant that answers student questions using ONLY the provided "
        "source passages. Provide a concise answer and at the end list which passages you used."
    )
    context = "\n\n".join([f"PASSAGE {i+1}:\n{c}" for i, c in enumerate(retrieved_chunks)])
    prompt = f"{header}\n\nCONTEXT:\n{context}\n\nQUESTION: {question}\n\nAnswer based only on CONTEXT."
    return prompt

# ----------------------
# 3) Fallback Quiz Generator with Difficulty
# ----------------------
def fallback_quiz_generator(passages, num_questions=5, difficulty="Easy"):
    quiz = []
    sentences = []
    for p in passages:
        sentences.extend(re.split(r'[.!?]', p))
    sentences = [s.strip() for s in sentences if len(s.strip().split()) > 5]

    for i in range(min(num_questions, len(sentences))):
        q_text = sentences[i]

        if difficulty == "Easy":
            words = q_text.split()
            answer_word = random.choice(words[2:-2]) if len(words) > 5 else words[0]
            question_text = q_text.replace(answer_word, "_____")
            options = [answer_word]

        elif difficulty == "Medium":
            question_text = f"What does this statement mean? \"{q_text}\""
            answer_word = "It means as written"
            options = [answer_word]

        else:
            question_text = f"Why is the following important? \"{q_text}\""
            answer_word = "Because it explains the concept"
            options = [answer_word]

        while len(options) < 4:
            fake_word = random.choice(random.choice(passages).split())
            if fake_word not in options and fake_word.isalpha():
                options.append(fake_word)

        random.shuffle(options)
        correct_letter = "ABCD"[options.index(answer_word)]

        quiz.append({
            "question": question_text,
            "options": [f"A) {options[0]}", f"B) {options[1]}", f"C) {options[2]}", f"D) {options[3]}"],
            "answer": correct_letter
        })

    return quiz

# ----------------------
# 4) Streamlit UI
# ----------------------
st.title("📚 StudyMate — Conversational Q&A + Quiz from your PDFs")

with st.sidebar:
    st.header("Upload PDFs")
    uploaded_files = st.file_uploader("Choose one or more PDF files", type="pdf", accept_multiple_files=True)
    st.write("Embedding model:", EMBED_MODEL)
    st.write("LLM model:", HF_MODEL)

if not uploaded_files:
    st.info("Upload at least one PDF to get started.")
    st.stop()

all_pages = []
for u in uploaded_files:
    pdf_bytes = u.read()
    pages = extract_text_from_pdf_bytes(pdf_bytes)
    for pno, text in pages:
        all_pages.append({"file": u.name, "page": pno, "text": text})

passages = []
provenance = []
for item in all_pages:
    txt = " ".join((item["text"] or "").split())
    chunks = chunk_text(txt, max_chars=800, overlap=150)
    for ch in chunks:
        passages.append(ch)
        provenance.append((item["file"], item["page"]))

st.write(f"Total passages: {len(passages)}")

with st.spinner("Loading embedding model..."):
    embed_model = load_embed_model()

with st.spinner("Building FAISS index..."):
    index, embeddings_matrix = build_faiss_index(embed_model, passages)

# ----------------------
# Q&A Section
# ----------------------
st.subheader("Ask a question about your uploaded PDFs")
question = st.text_input("Type your question here")

if st.button("Get answer") and question.strip():
    with st.spinner("Searching passages..."):
        hits = query_index(embed_model, index, passages, question, top_k=6)
        retrieved_texts = [h[0] for h in hits]

    st.markdown("**Top retrieved passages**")
    for i, txt in enumerate(retrieved_texts):
        st.write(f"Passage {i+1}: {textwrap.shorten(txt, width=600)}")

    prompt = build_prompt(question, retrieved_texts)

    try:
        with st.spinner(f"Generating answer with {HF_MODEL}..."):
            llm_output = call_hf_inference_api(prompt)
        st.subheader("Answer")
        st.write(llm_output)
    except:
        pass  # no error shown

# ----------------------
# Quiz Section
# ----------------------
st.subheader("🎯 Quiz Generator")

quiz_difficulty = st.selectbox("Select difficulty level", ["Easy", "Medium", "Hard"])
num_questions = st.slider("Number of questions", 3, 10, 5)

if st.button("Generate Quiz"):
    with st.spinner("Generating quiz..."):
        context_for_quiz = passages[:10]
        quiz_prompt = f"""
        You are a quiz generator. Based on this material, create {num_questions} {quiz_difficulty} MCQs.
        Format strictly as JSON:
        [
          {{"question": "...", "options": ["A) ...","B) ...","C) ...","D) ..."], "answer": "A"}},
          ...
        ]
        CONTEXT:
        {" ".join(context_for_quiz)}
        """

        quiz_data = None
        try:
            quiz_raw = call_hf_inference_api(quiz_prompt, max_tokens=1000)
            try:
                quiz_data = json.loads(quiz_raw)
            except:
                match = re.search(r'\[.*\]', quiz_raw, re.S)
                if match:
                    quiz_data = json.loads(match.group(0))
        except:
            quiz_data = None

        if not quiz_data:
            quiz_data = fallback_quiz_generator(passages, num_questions, quiz_difficulty)

        st.session_state["quiz"] = quiz_data
        st.session_state["user_answers"] = {}

if "quiz" in st.session_state:
    st.subheader("📝 Your Quiz")
    for i, q in enumerate(st.session_state["quiz"]):
        st.write(f"**Q{i+1}. {q['question']}**")
        choice = st.radio(
            f"Choose your answer for Q{i+1}",
            q["options"],
            key=f"q{i}"
        )
        st.session_state["user_answers"][i] = choice[0]

    if st.button("Submit Quiz"):
        score = 0
        for i, q in enumerate(st.session_state["quiz"]):
            correct = q["answer"]
            user = st.session_state["user_answers"].get(i, "")
            if user == correct:
                score += 1
        st.success(f"Your Score: {score} / {len(st.session_state['quiz'])}")
