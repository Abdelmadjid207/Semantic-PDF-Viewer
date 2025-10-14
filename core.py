from flask import Flask, request, jsonify
import fitz
import nltk
import torch
import numpy as np
import tempfile
import os
import sys
import re
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
from threading import Lock
from openai import OpenAI
from dotenv import load_dotenv

app = Flask(__name__)
sys.stdout.reconfigure(encoding="utf-8")
nltk.download("punkt", quiet=True)

# -------------------------------
# Global States
# -------------------------------
embedding_model_name = os.path.join(os.path.dirname(__file__), "models--intfloat--multilingual-e5-base")
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_loaded = False
embedding_progress = 0
embedding_lock = Lock()

print("🚀 Loading embedding model..."); sys.stdout.flush()
_tokenizer = AutoTokenizer.from_pretrained(embedding_model_name)
_model = AutoModel.from_pretrained(embedding_model_name).to(_device)
_model.eval()
model_loaded = True
print("✅ Embedding model ready."); sys.stdout.flush()

# Initialize DeepInfra client for summarization
print("🚀 Connecting to API..."); sys.stdout.flush()
load_dotenv(override=True)
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), base_url="https://openrouter.ai/api/v1")
print("✅ Client ready."); sys.stdout.flush()

sentences = []
embeddings = None
full_text = ""  # store tagged full text for frontend and summarization


# -------------------------------
# Helper functions
# -------------------------------
def process_pdf(pdf_path):
    """Extract text, split into sentences, and generate embeddings."""
    global sentences, embeddings, embedding_progress, full_text
    print(f"📥 Processing PDF: {pdf_path}"); sys.stdout.flush()
    text = ""
    with fitz.open(pdf_path) as doc:
        for page in doc:
            text += page.get_text("text") + "\n"

    text = text.replace("\n\n", ".\n").replace(":\n", ":.\n").replace(": \n", ":.\n")
    sentences = nltk.sent_tokenize(text)
    print(f"🧩 Extracted {len(sentences)} sentences."); sys.stdout.flush()

    full_text = "".join([
        f"<span class='sentence' data-id='{i}'>{sent}</span> "
        for i, sent in enumerate(sentences)
    ])

    all_embeddings = []
    batch_size = 2
    total_batches = max(1, (len(sentences) + batch_size - 1) // batch_size)
    embedding_progress = 0

    for i in range(0, len(sentences), batch_size):
        batch_index = i // batch_size
        with embedding_lock:
            embedding_progress = int((batch_index / total_batches) * 100)

        batch = sentences[i: i + batch_size]
        inputs = _tokenizer(
            batch,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=512
        ).to(_device)
        with torch.no_grad():
            output = _model(**inputs)
            emb = output.last_hidden_state.mean(dim=1).cpu().numpy()
        all_embeddings.append(emb)

    embeddings = np.vstack(all_embeddings) if all_embeddings else np.empty((0, 0))
    embedding_progress = 100

    np.save(os.path.join(tempfile.gettempdir(), "pdf_embeddings.npy"), embeddings)
    with open(os.path.join(tempfile.gettempdir(), "pdf_sentences.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(sentences))

    print("✅ PDF processed successfully."); sys.stdout.flush()
    return [{"id": i, "text": sent} for i, sent in enumerate(sentences)]


def search_sentences(query):
    """Search for semantically similar sentences."""
    global embeddings, sentences
    if embeddings is None or not sentences:
        return {"error": "No PDF has been processed yet."}

    inputs = _tokenizer(
        [query],
        padding=True,
        truncation=True,
        return_tensors="pt",
        max_length=512
    ).to(_device)
    with torch.no_grad():
        query_emb = _model(**inputs).last_hidden_state.mean(dim=1).cpu().numpy()
    sims = cosine_similarity(query_emb, embeddings)[0]

    results = [
        {"id": i, "similarity": round(float(sim) * 100, 2)}
        for i, sim in enumerate(sims)
        if sim >= 0.45
    ]
    results.sort(key=lambda x: x["similarity"], reverse=True)
    return results[:20]


# -------------------------------
# Flask endpoints
# -------------------------------
@app.route("/status")
def get_status():
    return jsonify({
        "model_loaded": model_loaded,
        "embedding_progress": embedding_progress
    })


@app.route("/process_pdf", methods=["POST"])
def handle_pdf():
    data = request.get_json()
    pdf_path = data.get("pdf_path")
    if not pdf_path or not os.path.exists(pdf_path):
        return jsonify({"error": "PDF not found"}), 400

    sentence_list = process_pdf(pdf_path)
    return jsonify({
        "status": "processed",
        "sentences": sentence_list
    })


@app.route("/search", methods=["POST"])
def handle_search():
    data = request.get_json()
    query = data.get("query")
    if not query:
        return jsonify({"error": "Empty query"}), 400
    results = search_sentences(query)
    return jsonify(results)


@app.route("/pdf_text")
def get_pdf_text():
    global full_text
    if not full_text:
        return jsonify({"error": "No PDF processed yet"}), 400
    return jsonify({"full_text": full_text})


# -------------------------------
# Summarization using DeepInfra API
# -------------------------------
@app.route("/summarize", methods=["POST"])
def summarize_pdf():
    """Summarize PDF text using DeepInfra API."""
    global full_text
    if not full_text:
        return jsonify({"error": "No PDF processed yet"}), 400

    data = request.get_json()
    language = data.get("language") or data.get("lang") or "English"
    format_type = data.get("format") or data.get("type") or "paragraph"

    try:
        text_to_summarize = re.sub(r"<.*?>", "", full_text)
        text_to_summarize = text_to_summarize[:4000].strip()

        if format_type.lower() in ("points", "point", "bullets", "bullet"):
            style_hint = "bullet points (short bullets)"
        else:
            style_hint = "a concise paragraph"

        prompt = (
            f"Please summarize the following document in {language}. "
            f"Output the summary as {style_hint}. Keep it brief and clear.\n\n"
            f"{text_to_summarize}"
        )

        response = client.chat.completions.create(
            model="openai/gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=400,
        )

        summary_text = response.choices[0].message.content.strip()

        if format_type.lower() in ("points", "point", "bullets", "bullet"):
            if "\n" in summary_text:
                lines = [ln.strip() for ln in summary_text.splitlines() if ln.strip()]
                bullets = []
                for ln in lines:
                    if ln.startswith("-") or ln.startswith("•"):
                        bullets.append(ln)
                    else:
                        bullets.append(f"- {ln}")
                final_summary = "\n".join(bullets)
            else:
                sents = nltk.sent_tokenize(summary_text)
                bullets = [f"- {s.strip()}" for s in sents if s.strip()]
                final_summary = "\n".join(bullets) if bullets else summary_text
        else:
            final_summary = summary_text

        response_text = f"Summary ({language}, {format_type}):\n\n{final_summary}"
        return jsonify({"summary": response_text})

    except Exception as e:
        print("❌ Error in summarization:", e); sys.stdout.flush()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
