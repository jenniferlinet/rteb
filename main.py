import re
import hashlib
import tempfile
import streamlit as st
import numpy as np
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter

RETRIEVAL_POOL = 20
GITHUB_URL = "https://github.com/jenniferlinet/rteb"
# Higher weight = ranking follows that method more (reranker alone made all 3 identical)
METHOD_SCORE_WEIGHT = {
    "Keyword": 0.88,
    "Semantic": 0.88,
    "Hybrid": 0.60,
}
DEFAULT_HF_LLM = "HuggingFaceH4/zephyr-7b-beta"
SPELLING_ALIASES = {
    "haemoglobin": "hemoglobin",
    "haem": "hem",
    "fibre": "fiber",
    "colour": "color",
}


def _secrets_file_path():
    return os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        ".streamlit",
        "secrets.toml",
    )


def _streamlit_secret(key, default=None):
    env_val = os.environ.get(key)
    if env_val not in (None, ""):
        return env_val
    if not os.path.exists(_secrets_file_path()):
        return default
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default


def _cloud_deploy_mode():
    flag = _streamlit_secret("RTEB_CLOUD", "0")
    return str(flag).lower() in ("1", "true", "yes")


def _embedding_model_name():
    if os.environ.get("EMBEDDING_MODEL"):
        return os.environ["EMBEDDING_MODEL"]
    return (
        "sentence-transformers/all-MiniLM-L6-v2"
        if _cloud_deploy_mode()
        else "all-mpnet-base-v2"
    )


def _reranker_model_name():
    if os.environ.get("RERANKER_MODEL"):
        return os.environ["RERANKER_MODEL"]
    return "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_SUMMARY_SENTENCES = 8
MIN_SENTENCE_CHARS = 28
SUMMARY_QUERY_WORDS = {
    "summary", "summarize", "summarise", "overview", "outline", "describe",
    "topics", "chapters", "content", "contents", "gist", "brief",
}

# -------------------------------------------------------------
# PDF Upload
# -------------------------------------------------------------
st.title("RTEB Retrieval Dashboard")
st.caption(
    "Keyword: term counts + passages · Semantic: chat-style PDF answers · "
    "Hybrid: both · comparison at the end (no passage dump)"
)
uploaded_pdf = st.file_uploader(
    "Upload a PDF document (this session only — refresh clears it)",
    type=["pdf"],
)

col_clear, col_ocr = st.columns([1, 1])
with col_clear:
    clear_doc = st.button("Clear document")
with col_ocr:
    use_ocr = st.checkbox(
        "OCR for scanned pages / images (slower)",
        help="Runs Tesseract on pages with little embedded text.",
    )


def normalize_text(text):
    for old, new in (
        ("\ufb01", "fi"),
        ("\ufb02", "fl"),
        ("ﬁ", "fi"),
        ("ﬂ", "fl"),
    ):
        text = text.replace(old, new)
    return re.sub(r"\s+", " ", text).strip()


def prepare_search_query(query):
    display = normalize_text(query)
    search = display.lower()
    for uk, us in SPELLING_ALIASES.items():
        search = search.replace(uk, us)
    return display, search


def is_summary_query(query):
    _, sq = prepare_search_query(query)
    tokens = set(re.findall(r"[a-z0-9]+", sq))
    return bool(tokens & SUMMARY_QUERY_WORDS) or "whole pdf" in sq or "entire pdf" in sq


def query_terms(search_query):
    stop = {
        "a", "an", "the", "is", "are", "was", "were", "to", "for", "of",
        "in", "on", "at", "and", "or", "do", "does", "did", "i", "my",
        "how", "what", "when", "where", "why", "can", "with", "from",
        "it", "this", "that", "your", "document", "pdf", "give", "please",
        "summary", "summarize", "summarise", "overview", "outline",
    }
    return {
        w
        for w in re.findall(r"[a-z0-9]+", search_query.lower())
        if w not in stop and len(w) > 2
    }


def is_noise_sentence(sent):
    low = sent.lower()
    if "sample questions" in low:
        return True
    if sent.strip().endswith("?") and len(sent) < 120:
        if re.match(r"^(what|define|name|explain|how|why)\b", low):
            return True
    return False


def sentence_candidates_from_passage(text):
    candidates = []
    seen = set()
    for sent in split_sentences(text):
        for piece in (sent,):
            if is_noise_sentence(piece):
                continue
            key = piece.lower()[:120]
            if key not in seen:
                seen.add(key)
                candidates.append(piece)
        for inner in re.findall(r"\(([^)]+)\)", sent):
            clause = normalize_text(inner)
            if len(clause) < MIN_SENTENCE_CHARS or is_noise_sentence(clause):
                continue
            key = clause.lower()[:120]
            if key not in seen:
                seen.add(key)
                candidates.append(clause)
    return candidates


def build_direct_answer(user_query, retrieved_docs):
    _, search_q = prepare_search_query(user_query)
    terms = query_terms(search_q)
    candidates = []
    for doc in retrieved_docs[:3]:
        for sent in sentence_candidates_from_passage(doc["text"]):
            term_hits = sum(1 for t in terms if t in sent.lower())
            if terms and term_hits == 0:
                continue
            candidates.append({"text": sent, "term_hits": term_hits})

    if not candidates and retrieved_docs:
        fallback = sentence_candidates_from_passage(retrieved_docs[0]["text"])
        candidates = [{"text": s, "term_hits": 0} for s in fallback[:3]]

    if not candidates:
        return None, []

    pairs = [(search_q, c["text"]) for c in candidates]
    scores = get_reranker().predict(pairs)
    for cand, score in zip(candidates, scores):
        cand["score"] = float(score) + (0.75 * cand["term_hits"])

    ranked = sorted(candidates, key=lambda c: c["score"], reverse=True)
    top = ranked[:2]
    focus_terms = [t for t in terms if t in " ".join(x["text"].lower() for x in top)]
    if focus_terms:
        subject = focus_terms[0]
        answer = (
            f"**{subject.capitalize()}** — "
            + " ".join(item["text"] for item in top)
        )
    else:
        answer = " ".join(item["text"] for item in top)
    return answer, top


def ocr_page_text(page):
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""

    try:
        pix = page.get_pixmap(dpi=150)
        image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        return pytesseract.image_to_string(image)
    except Exception:
        return ""


def extract_pdf_pages_from_bytes(pdf_bytes, use_ocr=False, source_name="document"):
    """PyMuPDF first (reliable on Linux/cloud), PyPDF fallback, optional OCR."""
    pages = []
    try:
        import fitz

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        for page_num, page in enumerate(doc):
            text = page.get_text("text") or ""
            if use_ocr and len(normalize_text(text)) < 40:
                ocr_text = ocr_page_text(page)
                if len(normalize_text(ocr_text)) > len(normalize_text(text)):
                    text = ocr_text
            pages.append(
                Document(
                    page_content=normalize_text(text),
                    metadata={"page": page_num, "source": source_name},
                )
            )
        doc.close()
    except Exception:
        pages = []

    if not any(doc.page_content for doc in pages):
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(pdf_bytes)
                tmp_path = tmp.name
            loader = PyPDFLoader(tmp_path)
            pages = loader.load()
            for doc in pages:
                doc.page_content = normalize_text(doc.page_content)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    return [doc for doc in pages if doc.page_content]


def build_pdf_chunks(pdf_bytes, use_ocr, source_name="document"):
    if not pdf_bytes:
        return [], "no file"

    raw_docs = extract_pdf_pages_from_bytes(
        pdf_bytes, use_ocr=use_ocr, source_name=source_name
    )
    if not raw_docs:
        return [], "empty extract"

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = text_splitter.split_documents(raw_docs)
    for doc in chunks:
        doc.page_content = normalize_text(doc.page_content)
    chunks = [c for c in chunks if c.page_content]
    engine = "pymupdf+ocr" if use_ocr else "pymupdf/pypdf"
    return chunks, engine


if clear_doc:
    st.session_state.pop("pdf_bytes", None)
    st.session_state.pop("pdf_label", None)
    st.session_state.pop("pdf_upload_hash", None)

if uploaded_pdf is not None:
    file_bytes = bytes(uploaded_pdf.getbuffer())
    upload_hash = hashlib.sha256(file_bytes).hexdigest()
    if st.session_state.get("pdf_upload_hash") != upload_hash:
        st.session_state["pdf_bytes"] = file_bytes
        st.session_state["pdf_label"] = uploaded_pdf.name
        st.session_state["pdf_upload_hash"] = upload_hash
        st.success("PDF loaded for this session.")

pdf_bytes = st.session_state.get("pdf_bytes")
pdf_label = st.session_state.get("pdf_label", "document")
if pdf_bytes:
    with st.spinner("Extracting text from PDF…"):
        pdf_docs, extract_engine = build_pdf_chunks(
            pdf_bytes, use_ocr, source_name=pdf_label
        )
else:
    pdf_docs, extract_engine = [], "no file"

DOC_TEXTS = [doc.page_content for doc in pdf_docs]


# -------------------------------------------------------------
# Embedding + reranker
# -------------------------------------------------------------
@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(model_name=_embedding_model_name())


@st.cache_resource
def load_reranker():
    return CrossEncoder(_reranker_model_name())


def get_embedding_model():
    return load_embedding_model()


def get_reranker():
    return load_reranker()


def get_hf_token():
    return _streamlit_secret("HF_TOKEN", None)


def hf_llm_model_id():
    return _streamlit_secret("HF_LLM_MODEL", DEFAULT_HF_LLM)


def generate_llm_answer(query, passages):
    """Optional grounded answer via Hugging Face Inference API (needs HF_TOKEN)."""
    token = get_hf_token()
    if not token:
        return None

    from huggingface_hub import InferenceClient

    context = "\n\n".join(
        f"Source {i + 1}:\n{p['text'][:950]}"
        for i, p in enumerate(passages[:3])
    )
    prompt = (
        "Answer the question using ONLY the sources below. "
        "If the sources do not contain the answer, say exactly: "
        "The document does not contain enough information.\n\n"
        f"{context}\n\nQuestion: {query}\n\n"
        "Answer in 2–4 clear sentences. Mention source numbers when helpful."
    )
    try:
        client = InferenceClient(token=token)
        response = client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            model=hf_llm_model_id(),
            max_tokens=240,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        return f"Could not generate LLM answer: {exc}"


def minmax_norm(values):
    arr = np.array(values, dtype=float)
    lo, hi = arr.min(), arr.max()
    if hi <= lo:
        return [1.0] * len(arr)
    return ((arr - lo) / (hi - lo)).tolist()


# -------------------------------------------------------------
# Relevance evaluation (cross-encoder — stable vs small LLM)
# -------------------------------------------------------------
def rerank_to_relevance(raw_score):
    """Absolute scale (not relative to peers) for cross-encoder logits."""
    raw = float(raw_score)
    norm = 1 / (1 + np.exp(-raw))
    return int(np.clip(np.round(norm * 4 + 1), 1, 5))


def blended_relevance(raw_score, similarity, weight_similarity=0.35):
    base = rerank_to_relevance(raw_score)
    sim_boost = int(np.clip(np.round(similarity * 5), 0, 5))
    blended = (1 - weight_similarity) * base + weight_similarity * sim_boost
    return int(np.clip(np.round(blended), 1, 5))


def verdict_from_score(score):
    return {
        5: "Highly Relevant",
        4: "Relevant",
        3: "Partially Relevant",
        2: "Weak",
        1: "Irrelevant",
    }[score]


def query_term_overlap(query, passage):
    _, search_q = prepare_search_query(query)
    q = query_terms(search_q)
    p = set(re.findall(r"[a-z0-9]+", passage.lower()))
    return sorted(q & p)


def build_analysis(query, passage, rerank_raw, keyword_sim, semantic_sim, score):
    overlap = query_term_overlap(query, passage)
    overlap_txt = ", ".join(overlap[:6]) if overlap else "few exact word matches"
    strength = (
        "strong" if score >= 4 else "moderate" if score == 3 else "weak"
    )
    return (
        f"This passage is a **{strength}** match for your question. "
        f"Cross-encoder relevance: {rerank_raw:.2f}. "
        f"Semantic similarity: {semantic_sim:.2f}, keyword similarity: {keyword_sim:.2f}. "
        f"Shared terms include: {overlap_txt}."
    )


def evaluate_passage(query, passage, keyword_sim, semantic_sim, method):
    _, search_q = prepare_search_query(query)
    rerank_raw = float(get_reranker().predict([(search_q, passage)])[0])
    if method == "Keyword":
        sim = keyword_sim
    elif method == "Semantic":
        sim = semantic_sim
    else:
        sim = 0.5 * keyword_sim + 0.5 * semantic_sim
    score = blended_relevance(rerank_raw, sim)
    return {
        "llm_score": score,
        "verdict": verdict_from_score(score),
        "reason": build_analysis(
            query, passage, rerank_raw, keyword_sim, semantic_sim, score
        ),
        "rerank_raw": rerank_raw,
        "keyword_sim": float(keyword_sim),
        "semantic_sim": float(semantic_sim),
    }


# -------------------------------------------------------------
# Retrieval helpers
# -------------------------------------------------------------
def compute_similarity_vectors(query, doc_texts):
    _, nq = prepare_search_query(query)
    vectorizer = TfidfVectorizer(stop_words="english")
    doc_vectors = vectorizer.fit_transform(doc_texts)
    q_vec = vectorizer.transform([nq])
    keyword_similarities = cosine_similarity(q_vec, doc_vectors)[0]

    embed = get_embedding_model()
    doc_embeds = embed.embed_documents(doc_texts)
    query_embed = embed.embed_query(nq)
    semantic_similarities = cosine_similarity([query_embed], doc_embeds)[0]

    kw_norm = (keyword_similarities - keyword_similarities.min())
    if keyword_similarities.max() > keyword_similarities.min():
        kw_norm /= keyword_similarities.max() - keyword_similarities.min()
    sem_norm = (semantic_similarities - semantic_similarities.min())
    if semantic_similarities.max() > semantic_similarities.min():
        sem_norm /= semantic_similarities.max() - semantic_similarities.min()

    combined = 0.5 * kw_norm + 0.5 * sem_norm
    return keyword_similarities, semantic_similarities, combined


def candidate_indices(method, keyword_sim, semantic_sim, combined, pool_size):
    if method == "Keyword":
        scores = keyword_sim
    elif method == "Semantic":
        scores = semantic_sim
    else:
        scores = combined
    pool_size = min(pool_size, len(scores))
    return np.argsort(scores)[::-1][:pool_size], scores


def build_retrieval_results(method, query, keyword_sim, semantic_sim, combined, top_k):
    _, search_q = prepare_search_query(query)
    pool_size = min(RETRIEVAL_POOL, len(DOC_TEXTS))
    indices, score_vector = candidate_indices(
        method, keyword_sim, semantic_sim, combined, pool_size
    )
    index_list = [int(i) for i in indices]
    pairs = [(search_q, DOC_TEXTS[i]) for i in index_list]
    rerank_scores = [float(s) for s in get_reranker().predict(pairs)]
    rerank_norm = dict(zip(index_list, minmax_norm(rerank_scores)))
    method_norm = dict(
        zip(index_list, minmax_norm([score_vector[i] for i in index_list]))
    )
    blend = METHOD_SCORE_WEIGHT[method]

    def rank_score(idx):
        return blend * method_norm[idx] + (1 - blend) * rerank_norm[idx]

    ranked_indices = sorted(index_list, key=rank_score, reverse=True)[:top_k]
    rerank_map = dict(zip(index_list, rerank_scores))

    results = []
    for idx in ranked_indices:
        rerank_raw = rerank_map[idx]
        passage = DOC_TEXTS[idx]
        evaluation = evaluate_passage(
            query,
            passage,
            float(keyword_sim[idx]),
            float(semantic_sim[idx]),
            method,
        )
        results.append({
            "text": passage,
            "similarity": float(score_vector[idx]),
            "rerank_raw": rerank_raw,
            **evaluation,
        })
    return results


def count_keywords_in_pdf(terms, doc_texts):
    full = " ".join(doc_texts).lower()
    counts = {}
    for term in sorted(terms):
        pattern = re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE)
        counts[term] = len(pattern.findall(full))
    return counts


def fix_pdf_punctuation(text):
    return re.sub(r"\s*\?\s*", " — ", normalize_text(text))


def summarize_chunk(chunk_text):
    """One bullet: chapter title + one non-duplicated summary sentence."""
    text = fix_pdf_punctuation(chunk_text)
    chap = re.search(r"Chapter\s+(\d+):\s*([^—\n.]{3,70})", text, re.IGNORECASE)
    if not chap:
        sents = sentence_candidates_from_passage(text)
        if sents:
            return "Section", sents[0][:280]
        return None

    num = chap.group(1)
    title = normalize_text(chap.group(2).split("—")[0].strip())
    label = f"Chapter {num}: {title}"

    prefix_re = re.compile(
        rf"^Grade\s+10\s+Biology.*?Chapter\s+{num}\s*:\s*[^.]+\s*",
        re.IGNORECASE,
    )

    for sent in sentence_candidates_from_passage(text):
        sent_clean = prefix_re.sub("", sent).strip()
        sent_clean = re.sub(r"^" + re.escape(title) + r"\s*", "", sent_clean).strip()
        if len(sent_clean) < MIN_SENTENCE_CHARS:
            continue
        if sent_clean.lower().startswith(title.lower()[:20]):
            continue
        return label, sent_clean

    tail = text[chap.end() :].split("Sample questions")[0].strip()
    tail = prefix_re.sub("", tail).strip()
    if len(tail) >= MIN_SENTENCE_CHARS:
        return label, tail[:320] + ("…" if len(tail) > 320 else "")
    return label, None


def doc_texts_lead(text):
    parsed = summarize_chunk(text)
    if parsed:
        return parsed[0]
    sents = split_sentences(text)
    return sents[0][:120] if sents else text[:120]


def document_summary_answer(doc_texts, max_points=MAX_SUMMARY_SENTENCES):
    bullets = []
    seen = set()
    for chunk in doc_texts:
        parsed = summarize_chunk(chunk)
        if not parsed:
            continue
        label, body = parsed
        if label in seen:
            continue
        seen.add(label)
        if body:
            bullets.append(f"**{label}** — {body}")
        else:
            bullets.append(f"**{label}**")
        if len(bullets) >= max_points:
            break
    return bullets


def chatbot_style_answer(query, retrieved_docs, doc_texts):
    if is_summary_query(query):
        bullets = document_summary_answer(doc_texts)
        if bullets:
            intro = (
                "Here is a concise overview of your PDF based on its chapters "
                "and main sections:"
            )
            return intro + "\n\n" + "\n\n".join(f"• {b}" for b in bullets)
        return "I could not extract enough structure to summarize this PDF."

    _, search_q = prepare_search_query(query)
    answer, _ = build_direct_answer(query, retrieved_docs)
    if answer:
        return (
            f"**Question:** {query}\n\n"
            f"**From your document:** {answer}\n\n"
            "_This reply uses only text from your PDF (extractive, not invented)._"
        )

    hf = generate_llm_answer(query, retrieved_docs)
    if hf and not str(hf).startswith("Could not"):
        return hf

    if retrieved_docs:
        top = sentence_candidates_from_passage(retrieved_docs[0]["text"])[:2]
        if top:
            return (
                f"**Question:** {query}\n\n"
                + " ".join(top)
            )
    return (
        "I couldn't find a clear answer in the PDF for that question. "
        "Try naming a chapter topic or an exact term from the file."
    )


def summarize_method_stats(method, results, top_k, keyword_sim, semantic_sim, query):
    if not results:
        return {
            "Method": method,
            "avg_similarity": 0.0,
            "avg_relevance": 0.0,
            "strong_hits": 0,
            "top_k": top_k,
        }
    if method == "Keyword":
        sims = [r["keyword_sim"] for r in results]
    elif method == "Semantic":
        sims = [r["semantic_sim"] for r in results]
    else:
        sims = [(r["keyword_sim"] + r["semantic_sim"]) / 2 for r in results]

    if is_summary_query(query):
        avg_sim = float(np.mean(sims))
        relevance = round(1 + avg_sim * 4, 2)
        strong = sum(1 for s in sims if s >= 0.25)
    else:
        rel = [r["llm_score"] for r in results]
        relevance = round(float(np.mean(rel)), 2)
        strong = sum(1 for s in rel if s >= 4)

    return {
        "Method": method,
        "avg_similarity": round(float(np.mean(sims)), 3),
        "avg_relevance": relevance,
        "strong_hits": strong,
        "top_k": top_k,
        "top_similarity": round(float(max(sims)), 3),
    }


def recommend_method(query, stats_rows):
    winner = max(
        stats_rows,
        key=lambda r: (r["avg_relevance"], r["avg_similarity"], r["strong_hits"]),
    )
    terms = query_terms(prepare_search_query(query)[1])
    summary = is_summary_query(query)

    reasons = {
        "Keyword": (
            "Best when your question uses **exact words** you expect in the file "
            "(names, codes, definitions)."
        ),
        "Semantic": (
            "Best when you ask in **natural language** or want a **chat-style** "
            "answer grounded in the PDF."
        ),
        "Hybrid": (
            "Best when you want **both** lexical match and meaning combined."
        ),
    }

    if summary:
        why = (
            f"**{winner['Method']}** ranked highest for this **summary-style** "
            f"question (avg relevance {winner['avg_relevance']}/5, "
            f"avg similarity {winner['avg_similarity']}). "
            "Semantic/Hybrid usually handle broad 'summarize the PDF' requests better; "
            "Keyword helps if you named specific terms."
        )
    elif terms and winner["Method"] == "Keyword":
        why = (
            f"**Keyword** wins because your query terms ({', '.join(sorted(terms))}) "
            f"match the document lexically (avg similarity {winner['avg_similarity']}, "
            f"relevance {winner['avg_relevance']}/5)."
        )
    elif winner["Method"] == "Semantic":
        why = (
            f"**Semantic** wins on meaning for this phrasing "
            f"(avg similarity {winner['avg_similarity']}, "
            f"relevance {winner['avg_relevance']}/5)."
        )
    else:
        why = (
            f"**Hybrid** balances keyword and semantic signals "
            f"(avg similarity {winner['avg_similarity']}, "
            f"relevance {winner['avg_relevance']}/5)."
        )

    return winner, reasons[winner["Method"]], why


def render_method_comparison(stats_rows, query):
    st.subheader("Which method is best for this query?")
    winner, tagline, why = recommend_method(query, stats_rows)

    for row in stats_rows:
        badge = " 🏆" if row["Method"] == winner["Method"] else ""
        st.markdown(
            f"**{row['Method']}**{badge} · "
            f"avg similarity **{row['avg_similarity']}** · "
            f"avg relevance **{row['avg_relevance']}/5** · "
            f"strong hits **{row['strong_hits']}/{row['top_k']}**"
        )

    st.success(f"**Recommended:** {winner['Method']} — {tagline}")
    st.info(why)


def render_keyword_panel(query, results, doc_texts):
    _, search_q = prepare_search_query(query)
    terms = query_terms(search_q)
    if not terms and not is_summary_query(query):
        st.warning(
            "No searchable keywords in your question. "
            "Use specific nouns (e.g. *hemoglobin*, *photosynthesis*)."
        )
        terms = set()

    st.subheader("Keyword search")
    if terms:
        counts = count_keywords_in_pdf(terms, doc_texts)
        st.markdown("**Term counts in the full PDF**")
        for term, cnt in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
            st.markdown(f"- `{term}`: **{cnt}** occurrence(s)")
    elif is_summary_query(query):
        st.caption(
            "Summary request — showing passages with the strongest TF-IDF density."
        )

    st.markdown("**Relevant passages**")
    for i, doc in enumerate(results, 1):
        overlap = query_term_overlap(query, doc["text"])
        st.markdown(f"**Passage {i}**")
        st.write(doc["text"])
        st.caption(
            f"TF-IDF similarity: **{doc['similarity']:.3f}** · "
            f"Relevance: **{doc['llm_score']}/5** · "
            f"Matched terms: {', '.join(overlap) if overlap else '—'}"
        )


def render_semantic_panel(query, results, doc_texts):
    st.subheader("Semantic (chat-style) answer")
    st.chat_message("assistant").markdown(
        chatbot_style_answer(query, results, doc_texts)
    )
    with st.expander("Source passages used"):
        for i, doc in enumerate(results, 1):
            st.markdown(f"**Passage {i}** — semantic sim **{doc['semantic_sim']:.3f}**, "
                        f"relevance **{doc['llm_score']}/5**")
            st.write(doc["text"])


def render_hybrid_panel(query, results, doc_texts):
    _, search_q = prepare_search_query(query)
    terms = query_terms(search_q)
    st.subheader("Hybrid answer")
    if terms:
        counts = count_keywords_in_pdf(terms, doc_texts)
        bits = [f"`{k}` ×{v}" for k, v in counts.items() if v > 0]
        if bits:
            st.markdown("**Keyword signal:** " + ", ".join(bits))
    st.chat_message("assistant").markdown(
        chatbot_style_answer(query, results, doc_texts)
    )
    with st.expander("Source passages used"):
        for i, doc in enumerate(results, 1):
            kw, sem = doc["keyword_sim"], doc["semantic_sim"]
            st.markdown(
                f"**Passage {i}** — keyword **{kw:.3f}**, semantic **{sem:.3f}**, "
                f"relevance **{doc['llm_score']}/5**"
            )
            st.write(doc["text"])


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    sentences = []
    for part in parts:
        sent = normalize_text(part)
        if len(sent) >= MIN_SENTENCE_CHARS:
            sentences.append(sent)
    return sentences


def extractive_answer_summary(query, retrieved_docs, max_sentences=MAX_SUMMARY_SENTENCES):
    _, search_q = prepare_search_query(query)
    candidates = []
    seen = set()

    for passage_rank, doc in enumerate(retrieved_docs):
        for sentence_idx, sent in enumerate(
            sentence_candidates_from_passage(doc["text"])
        ):
            dedupe_key = sent.lower()[:100]
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            candidates.append({
                "passage_rank": passage_rank,
                "sentence_idx": sentence_idx,
                "text": sent,
            })

    if not candidates:
        return "", []

    pairs = [(search_q, c["text"]) for c in candidates]
    scores = get_reranker().predict(pairs)
    for candidate, score in zip(candidates, scores):
        candidate["score"] = float(score)

    max_score = max(c["score"] for c in candidates)
    score_floor = max_score - 1.25
    strong = [c for c in candidates if c["score"] >= score_floor]
    if not strong:
        strong = sorted(candidates, key=lambda c: c["score"], reverse=True)[
            :max_sentences
        ]

    selected = sorted(strong, key=lambda c: c["score"], reverse=True)[:max_sentences]
    selected.sort(key=lambda c: (c["passage_rank"], c["sentence_idx"]))
    summary = " ".join(c["text"] for c in selected)
    return summary, selected


def render_passage_card(doc, index):
    icon = (
        "✅" if doc["llm_score"] >= 4
        else "⚠️" if doc["llm_score"] == 3
        else "❌"
    )
    st.markdown(f"### {icon} Passage {index}")
    st.write(doc["text"])
    st.markdown(f"- **Retrieval score:** {doc['similarity']:.2f}")
    st.markdown(f"- **Relevance score:** **{doc['llm_score']}/5**")
    st.markdown(f"- **Verdict:** {doc['verdict']}")
    st.markdown(f"- **Analysis:** {doc['reason']}")


# -------------------------------------------------------------
# UI
# -------------------------------------------------------------
has_pdf = bool(pdf_bytes)
if has_pdf and DOC_TEXTS:
    total_chars = sum(len(t) for t in DOC_TEXTS)
    page_nums = [
        (getattr(d, "metadata", {}) or {}).get("page", 0) for d in pdf_docs
    ]
    page_count = max(page_nums) + 1 if page_nums else 0
    st.caption(
        f"Document indexed: **{page_count}** PDF page(s) · "
        f"**{len(DOC_TEXTS)}** searchable chunks · "
        f"**{total_chars:,}** characters extracted · engine: **{extract_engine}**"
    )
elif has_pdf:
    st.caption(f"Session document: **{pdf_label}** (cleared on browser refresh).")

query = st.text_input("Enter your query:")
retrieval_method = st.radio(
    "Select retrieval method for detailed results:",
    ["Keyword", "Semantic", "Hybrid"],
)
top_k = st.slider("Select number of top documents (k):", 1, 10, 3)

with st.expander("Tips for better results"):
    st.markdown(
        """
- **Keyword** — counts how often your terms appear + top TF-IDF passages.
- **Semantic** — natural-language answer from the PDF (chat-style).
- **Hybrid** — keyword counts + chat-style answer.
- For *summarize the PDF*, use **Semantic** or **Hybrid**.
- Optional **HF_TOKEN** improves AI phrasing only.
- **Images / charts / flowcharts** are not fully understood yet — see note below.
        """
    )

with st.expander("Images, graphs, and flowcharts in PDFs"):
    st.markdown(
        """
This app reads **embedded text** in the PDF. **OCR** (checkbox above) can read
**printed words inside scanned pages or simple diagrams**, but it does **not**
reliably interpret **flowchart arrows, chart axes, plots, or unlabeled figures**.

For questions about a diagram, either:
- use a PDF that includes a **text caption** for the figure, or
- ask about **words printed on** the image (OCR may pick them up).

Full **vision** understanding (like reading a biology flowchart) would need a
**multimodal model** — not included in this version.
        """
    )

if not has_pdf:
    st.info(
        "Upload a PDF to start. Nothing is stored on the server after refresh."
    )
    st.stop()

if not DOC_TEXTS:
    st.warning("PDF loaded, but text extraction failed.")
    st.markdown(
        """
**Try this:**
1. Enable **OCR for scanned pages** and upload again (needs Tesseract on the server).
2. Use a **text-based PDF** (select/copy text in Preview or Acrobat).
        """
    )
    if use_ocr:
        st.caption(
            "OCR requires `tesseract-ocr` on the host (`packages.txt` on Streamlit)."
        )
    st.stop()


# -------------------------------------------------------------
# Retrieval Logic
# -------------------------------------------------------------
if query:
    try:
        with st.spinner("Loading models and retrieving passages…"):
            get_embedding_model()
            get_reranker()
            keyword_sim, semantic_sim, combined_sim = compute_similarity_vectors(
                query, DOC_TEXTS
            )

            methods = ["Keyword", "Semantic", "Hybrid"]
            method_results = {}
            stats_rows = []

            if is_summary_query(query):
                for method in methods:
                    pool = min(len(DOC_TEXTS), top_k + 3)
                    if method == "Keyword":
                        order = np.argsort(keyword_sim)[::-1][:pool]
                    elif method == "Semantic":
                        order = np.argsort(semantic_sim)[::-1][:pool]
                    else:
                        order = np.argsort(combined_sim)[::-1][:pool]
                    diverse = []
                    seen_lead = set()
                    for idx in order:
                        lead = doc_texts_lead(DOC_TEXTS[int(idx)])
                        key = lead[:50].lower()
                        if key in seen_lead and len(diverse) >= top_k:
                            continue
                        seen_lead.add(key)
                        diverse.append(int(idx))
                        if len(diverse) >= top_k:
                            break
                    if len(diverse) < top_k:
                        for idx in order:
                            if int(idx) not in diverse:
                                diverse.append(int(idx))
                            if len(diverse) >= top_k:
                                break
                    results = []
                    for idx in diverse:
                        passage = DOC_TEXTS[idx]
                        rerank_raw = float(
                            get_reranker().predict(
                                [(prepare_search_query(query)[1], passage)]
                            )[0]
                        )
                        ev = evaluate_passage(
                            query,
                            passage,
                            float(keyword_sim[idx]),
                            float(semantic_sim[idx]),
                            method,
                        )
                        sim = (
                            float(keyword_sim[idx])
                            if method == "Keyword"
                            else float(semantic_sim[idx])
                            if method == "Semantic"
                            else float(combined_sim[idx])
                        )
                        results.append({
                            "text": passage,
                            "similarity": sim,
                            "rerank_raw": rerank_raw,
                            **ev,
                        })
                    method_results[method] = results
                    stats_rows.append(
                        summarize_method_stats(
                            method, results, top_k, keyword_sim, semantic_sim, query
                        )
                    )
            else:
                for method in methods:
                    results = build_retrieval_results(
                        method,
                        query,
                        keyword_sim,
                        semantic_sim,
                        combined_sim,
                        top_k,
                    )
                    method_results[method] = results
                    stats_rows.append(
                        summarize_method_stats(
                            method, results, top_k, keyword_sim, semantic_sim, query
                        )
                    )

            retrieved_docs = method_results[retrieval_method]
    except Exception as exc:
        st.error(f"Something went wrong while retrieving: {exc}")
        st.stop()

    if retrieval_method == "Keyword":
        render_keyword_panel(query, retrieved_docs, DOC_TEXTS)
    elif retrieval_method == "Semantic":
        render_semantic_panel(query, retrieved_docs, DOC_TEXTS)
    else:
        render_hybrid_panel(query, retrieved_docs, DOC_TEXTS)

    render_method_comparison(stats_rows, query)

st.divider()
st.caption(f"[View source on GitHub]({GITHUB_URL})")
