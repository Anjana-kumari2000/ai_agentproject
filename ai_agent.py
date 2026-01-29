import streamlit as st
import requests, re, sqlite3, random
import numpy as np
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="AI URL Knowledge Agent", page_icon="🤖")

# ---------------- MODEL ----------------
model = SentenceTransformer("all-MiniLM-L6-v2")

# ---------------- DATABASE ----------------
conn = sqlite3.connect("knowledge.db", check_same_thread=False)
cur = conn.cursor()

cur.execute("""
CREATE TABLE IF NOT EXISTS knowledge (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content TEXT
)
""")
conn.commit()

# ---------------- FUNCTIONS ----------------
def clean_text(text):
    return re.sub(r"\s+", " ", text).strip()

def fetch_text(url):
    r = requests.get(url, timeout=10)
    soup = BeautifulSoup(r.text, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return clean_text(soup.get_text(" "))

def chunk_text(text, size=300):
    words = text.split()
    return [" ".join(words[i:i+size]) for i in range(0, len(words), size)]

def add_url(url):
    text = fetch_text(url)
    chunks = chunk_text(text)
    for c in chunks:
        cur.execute("INSERT INTO knowledge (content) VALUES (?)", (c,))
    conn.commit()
    return len(chunks)

def load_knowledge():
    cur.execute("SELECT content FROM knowledge")
    return [row[0] for row in cur.fetchall()]

def answer_question(question, chunks, embeddings):
    q_embed = model.encode([question])
    scores = cosine_similarity(q_embed, embeddings)
    idx = np.argmax(scores)
    confidence = scores[0][idx]
    if confidence > 0.45:
        return chunks[idx], confidence
    return "❌ Answer not found in knowledge base.", confidence

# -------- QUIZ FUNCTION --------
def generate_quiz_from_chunks(chunks, n=5):
    sentences = []
    for c in chunks:
        sentences.extend(re.split(r"[.!?]", c))

    sentences = [s.strip() for s in sentences if len(s.split()) > 7]

    quiz = []
    for sent in random.sample(sentences, min(n, len(sentences))):
        words = sent.split()
        answer = random.choice(words)

        question = sent.replace(answer, "_____")

        options = set([answer])
        while len(options) < 4:
            options.add(random.choice(words))

        options = list(options)
        random.shuffle(options)

        quiz.append({
            "question": question,
            "options": options,
            "answer": answer
        })

    return quiz

# ---------------- STREAMLIT UI ----------------
st.title("🤖 AI URL Knowledge Agent")

# ---------- ADD URL ----------
st.subheader("🔗 Add Website URL")
url = st.text_input("Enter URL (https://...)")

if st.button("Add URL"):
    try:
        count = add_url(url)
        st.success(f"✅ {count} knowledge chunks added")
    except:
        st.error("❌ Failed to fetch URL")

st.divider()

# ---------- LOAD KNOWLEDGE ----------
chunks = load_knowledge()
embeddings = model.encode(chunks) if chunks else []

# ---------- QUESTION ANSWER ----------
st.subheader("❓ Ask a Question")
question = st.text_input("Type your question")

if st.button("Get Answer"):
    if chunks:
        answer, score = answer_question(question, chunks, embeddings)
        st.write("🧠 **Answer:**", answer)
        st.write("📊 **Confidence:**", round(score, 2))
    else:
        st.warning("⚠️ Add URL first")

st.divider()

# ---------- QUIZ ----------
st.subheader("📝 Quiz Generator")

# session state
if "quiz" not in st.session_state:
    st.session_state.quiz = []
    st.session_state.submitted = False

if st.button("Generate Quiz"):
    if not chunks:
        st.warning("⚠️ No knowledge available")
    else:
        st.session_state.quiz = generate_quiz_from_chunks(chunks)
        st.session_state.submitted = False

quiz = st.session_state.quiz

if quiz:
    st.write("### Answer all questions:")

    for i, q in enumerate(quiz, 1):
        st.write(f"**Q{i}. {q['question']}**")

        st.radio(
            f"Select option for Q{i}",
            q["options"],
            key=f"ans_{i}"
        )

    if st.button("Submit Quiz"):
        st.session_state.submitted = True

# ---------- SHOW RESULTS ----------
if st.session_state.submitted:
    st.divider()
    st.write("## 📊 Quiz Results")

    score = 0
    for i, q in enumerate(quiz, 1):
        user_ans = st.session_state.get(f"ans_{i}")

        if user_ans == q["answer"]:
            st.success(f"Q{i}: ✅ Correct")
            score += 1
        else:
            st.error(f"Q{i}: ❌ Wrong | Correct: **{q['answer']}**")

    st.write(f"### 🏆 Final Score: {score} / {len(quiz)}")
