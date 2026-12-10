import gc
import json
import pickle
import re
from pathlib import Path

import faiss
import langid
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F

from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForSequenceClassification,
    AutoModelForCausalLM,
)


# ============================================================
# KONFIGURASI
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA = ROOT / "data/bilingual"
INDEXES = ROOT / "indexes"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DTYPE = (
    torch.float16
    if DEVICE == "cuda"
    else torch.float32
)

E5_NAME = "intfloat/multilingual-e5-base"
BGE_NAME = "BAAI/bge-reranker-v2-m3"
QWEN_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

TOP_K = 50
RRF_K = 60
RERANK_K = 10
EVIDENCE_K = 3

MAX_INPUT_TOKENS = 3072
MAX_NEW_TOKENS = 256

METHODS = [
    "BM25",
    "Multilingual-E5",
    "Hybrid RRF + BGE",
]

langid.set_languages(["en", "id"])


# ============================================================
# HALAMAN
# ============================================================

st.set_page_config(
    page_title="Chatbot Kesehatan Bilingual",
    page_icon="🩺",
    layout="wide",
)

st.title("🩺 Chatbot Kesehatan Bilingual")

st.caption(
    "Retrieval-Augmented Generation menggunakan "
    "BM25, Multilingual-E5, Hybrid RRF + BGE, "
    "dan Qwen2.5-1.5B-Instruct."
)


# ============================================================
# DETEKSI BAHASA
# ============================================================

def detect_language(question):

    text = question.lower().strip()

    # Pemeriksaan kata yang umum digunakan
    # pada pertanyaan bahasa Indonesia.
    id_words = {
        "apa",
        "apakah",
        "bagaimana",
        "mengapa",
        "kenapa",
        "siapa",
        "berapa",
        "sebutkan",
        "jelaskan",
        "gejala",
        "penyebab",
        "pengobatan",
        "penyakit",
        "pencegahan",
        "dapat",
        "yang",
        "untuk",
    }

    words = set(
        re.findall(r"\w+", text, flags=re.UNICODE)
    )

    if words & id_words:
        return "id"

    language, _ = langid.classify(question)

    return language


# ============================================================
# MEMUAT INDEKS
# ============================================================

@st.cache_resource(
    show_spinner="Memuat indeks retrieval..."
)
def load_indexes(language):

    with (
        INDEXES / f"bm25_{language}.pkl"
    ).open("rb") as f:

        bm25 = pickle.load(f)

    with (
        INDEXES / f"bm25_{language}_metadata.json"
    ).open(encoding="utf-8") as f:

        bm25_meta = json.load(f)

    faiss_index = faiss.read_index(
        str(INDEXES / f"e5_{language}.faiss")
    )

    with (
        INDEXES / f"e5_{language}_metadata.json"
    ).open(encoding="utf-8") as f:

        e5_meta = json.load(f)

    kb = pd.read_csv(
        DATA / f"kb_{language}_final.csv"
    )

    rows = kb.to_dict("records")

    assert len(rows) == len(bm25_meta)
    assert len(rows) == len(e5_meta)
    assert faiss_index.ntotal == len(rows)

    for i, row in enumerate(rows):

        cid = row["content_id"]

        assert bm25_meta[i]["content_id"] == cid
        assert e5_meta[i]["content_id"] == cid

    lookup = {
        row["content_id"]: row
        for row in rows
    }

    return (
        bm25,
        bm25_meta,
        faiss_index,
        e5_meta,
        lookup,
    )


# ============================================================
# PENGELOLAAN MEMORI GPU
# ============================================================

def release_model(model):

    del model

    gc.collect()

    if DEVICE == "cuda":
        torch.cuda.empty_cache()


# ============================================================
# BM25
# ============================================================

def tokenize_bm25(text):

    return re.findall(
        r"\w+",
        text.lower(),
        flags=re.UNICODE,
    )


# ============================================================
# E5 ENCODING
# ============================================================

@torch.inference_mode()
def encode_query(question):

    tokenizer = AutoTokenizer.from_pretrained(
        E5_NAME
    )

    model = AutoModel.from_pretrained(
        E5_NAME,
        dtype=DTYPE,
    ).to(DEVICE).eval()

    try:

        inputs = tokenizer(
            ["query: " + question],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(DEVICE)

        outputs = model(**inputs)

        hidden = outputs.last_hidden_state

        mask = inputs[
            "attention_mask"
        ].unsqueeze(-1)

        pooled = (
            (hidden * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1)
        )

        vector = F.normalize(
            pooled.float(),
            p=2,
            dim=1,
        )

        return (
            vector.cpu()
            .numpy()
            .astype("float32")
        )

    finally:

        del inputs
        release_model(model)
        del tokenizer


# ============================================================
# RRF
# ============================================================

def rrf_fusion(bm25_ids, e5_ids):

    scores = {}

    for ranking in [bm25_ids, e5_ids]:

        for rank, cid in enumerate(
            ranking,
            start=1,
        ):

            scores[cid] = (
                scores.get(cid, 0)
                + 1 / (RRF_K + rank)
            )

    return sorted(
        scores,
        key=lambda cid: (-scores[cid], cid),
    )[:TOP_K]


# ============================================================
# BGE RERANKER
# ============================================================

@torch.inference_mode()
def rerank_bge(question, candidate_ids, lookup):

    tokenizer = AutoTokenizer.from_pretrained(
        BGE_NAME
    )

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            BGE_NAME,
            dtype=DTYPE,
        )
        .to(DEVICE)
        .eval()
    )

    scores = []

    try:

        for start in range(
            0,
            len(candidate_ids),
            4,
        ):

            batch = candidate_ids[
                start:start + 4
            ]

            pairs = [
                (
                    question,
                    lookup[cid]["chunk_text"],
                )
                for cid in batch
            ]

            inputs = tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(DEVICE)

            logits = model(**inputs).logits

            scores.extend(
                logits.float()
                .view(-1)
                .cpu()
                .tolist()
            )

            del inputs, logits

        ranking = sorted(
            zip(candidate_ids, scores),
            key=lambda item: (-item[1], item[0]),
        )

        return [
            cid
            for cid, _ in ranking
        ]

    finally:

        release_model(model)
        del tokenizer


# ============================================================
# RETRIEVAL
# ============================================================

def retrieve(question, language, method):

    (
        bm25,
        bm25_meta,
        faiss_index,
        e5_meta,
        lookup,
    ) = load_indexes(language)

    bm25_ids = []
    e5_ids = []

    # BM25
    if method in [
        "BM25",
        "Hybrid RRF + BGE",
    ]:

        scores = bm25.get_scores(
            tokenize_bm25(question)
        )

        positions = np.argsort(
            -scores,
            kind="stable",
        )[:TOP_K]

        bm25_ids = [
            bm25_meta[int(i)]["content_id"]
            for i in positions
        ]

    # E5
    if method in [
        "Multilingual-E5",
        "Hybrid RRF + BGE",
    ]:

        vector = encode_query(question)

        _, positions = faiss_index.search(
            vector,
            TOP_K,
        )

        e5_ids = [
            e5_meta[int(i)]["content_id"]
            for i in positions[0]
            if i >= 0
        ]

    # HASIL BM25
    if method == "BM25":

        final_ids = bm25_ids

    # HASIL E5
    elif method == "Multilingual-E5":

        final_ids = e5_ids

    # HASIL HYBRID
    else:

        rrf_order = rrf_fusion(
            bm25_ids,
            e5_ids,
        )

        top10 = rrf_order[:RERANK_K]

        reranked = rerank_bge(
            question,
            top10,
            lookup,
        )

        final_ids = (
            reranked
            + rrf_order[RERANK_K:]
        )

    return [
        lookup[cid]
        for cid in final_ids[:EVIDENCE_K]
    ]


# ============================================================
# PROMPT QWEN — SAMA DENGAN EXP-17
# ============================================================

def build_messages(language, question, evidence_texts):

    context = "\n\n".join(
        f"[Evidence {i}]\n{text}"
        for i, text in enumerate(
            evidence_texts,
            start=1,
        )
    )

    if language == "id":

        system = (
            "Anda adalah asisten informasi kesehatan. "
            "Jawab pertanyaan dalam bahasa Indonesia. "
            "Gunakan hanya fakta yang didukung oleh evidence. "
            "Jangan menambahkan penyakit, gejala, obat, "
            "angka, atau hubungan medis yang tidak ada "
            "dalam evidence. "
            "Jawab secara langsung dan ringkas, "
            "sebaiknya 2 sampai 4 kalimat. "
            "Jangan menampilkan instruksi, proses berpikir, "
            "atau analisis internal. "
            "Jika informasi tidak cukup, katakan bahwa "
            "informasi yang tersedia tidak cukup "
            "untuk menjawab pertanyaan."
        )

        user = (
            f"Evidence:\n{context}\n\n"
            f"Pertanyaan:\n{question}\n\n"
            "Berikan hanya jawaban akhir."
        )

    else:

        system = (
            "You are a medical information assistant. "
            "Answer in English using only facts supported "
            "by the provided evidence. "
            "Do not introduce unsupported medical claims, "
            "diseases, symptoms, treatments, or numbers. "
            "Answer directly and concisely, preferably "
            "in 2 to 4 sentences. "
            "Do not output instructions, internal reasoning, "
            "or analysis. "
            "If the evidence is insufficient, say that "
            "the available information is insufficient."
        )

        user = (
            f"Evidence:\n{context}\n\n"
            f"Question:\n{question}\n\n"
            "Provide only the final answer."
        )

    return [
        {
            "role": "system",
            "content": system,
        },
        {
            "role": "user",
            "content": user,
        },
    ]


# ============================================================
# GENERASI QWEN
# ============================================================

@torch.inference_mode()
def generate_answer(question, evidence, language):

    tokenizer = AutoTokenizer.from_pretrained(
        QWEN_NAME
    )

    model = AutoModelForCausalLM.from_pretrained(
        QWEN_NAME,
        dtype=DTYPE,
    ).to(DEVICE).eval()

    try:

        evidence_texts = [
            row["chunk_text"]
            for row in evidence
        ]

        messages = build_messages(
            language,
            question,
            evidence_texts,
        )

        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(DEVICE)

        input_tokens = inputs["input_ids"].shape[-1]

        if input_tokens > MAX_INPUT_TOKENS:

            return {
                "answer": (
                    "Konteks terlalu panjang untuk diproses."
                    if language == "id"
                    else "The context is too long to process."
                ),
                "status": "SKIPPED_LONG_INPUT",
                "eos_detected": False,
                "output_tokens": 0,
            }

        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

        generated = outputs[0][input_tokens:]

        answer = tokenizer.decode(
            generated,
            skip_special_tokens=True,
        ).strip()

        eos_ids = model.generation_config.eos_token_id

        if eos_ids is None:
            eos_ids = tokenizer.eos_token_id

        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]

        eos_detected = any(
            (generated == eos_id).any().item()
            for eos_id in eos_ids
        )

        status = (
            "COMPLETED"
            if answer and eos_detected
            else "NEEDS_REVIEW"
        )

        return {
            "answer": answer,
            "status": status,
            "eos_detected": eos_detected,
            "output_tokens": len(generated),
        }

    finally:

        release_model(model)
        del tokenizer


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("⚙️ Pengaturan")

    method = st.radio(
        "Metode Retrieval",
        METHODS,
        index=2,
    )

    language_mode = st.selectbox(
        "Bahasa Pertanyaan",
        [
            "Otomatis",
            "Indonesia",
            "English",
        ],
    )

    st.divider()

    st.info(
        "Aplikasi ini merupakan prototipe penelitian. "
        "Jawaban AI dapat mengandung kesalahan dan "
        "bukan pengganti konsultasi tenaga medis."
    )

    if st.button("🗑️ Hapus Riwayat"):

        st.session_state.messages = []
        st.rerun()


# ============================================================
# RIWAYAT PERCAKAPAN
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("method"):

            st.caption(
                f"Bahasa: {message['language'].upper()} | "
                f"Metode: {message['method']}"
            )

        if message.get("evidence"):

            with st.expander("📚 Lihat Evidence"):

                for i, row in enumerate(
                    message["evidence"],
                    start=1,
                ):

                    st.markdown(
                        f"**Evidence {i} — {row['source']}**"
                    )

                    st.caption(
                        f"Focus area: {row['focus_area']} | "
                        f"Chunk: {row['chunk_id']}"
                    )

                    st.write(row["chunk_text"])


# ============================================================
# INPUT CHAT
# ============================================================

question = st.chat_input(
    "Tanyakan sesuatu tentang kesehatan..."
)

if question:

    if language_mode == "Indonesia":
        language = "id"

    elif language_mode == "English":
        language = "en"

    else:
        language = detect_language(question)

    st.session_state.messages.append({
        "role": "user",
        "content": question,
    })

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Mencari evidence dan menyusun jawaban..."
            ):

                evidence = retrieve(
                    question,
                    language,
                    method,
                )

                result = generate_answer(
                    question,
                    evidence,
                    language,
                )

            answer = result["answer"]

            if not answer:

                answer = (
                    "Informasi yang tersedia belum cukup "
                    "untuk menghasilkan jawaban."
                    if language == "id"
                    else
                    "The available information is insufficient "
                    "to generate an answer."
                )

            st.markdown(answer)

            st.caption(
                f"Bahasa: {language.upper()} | "
                f"Metode: {method}"
            )

            if result["status"] != "COMPLETED":

                st.warning(
                    "Jawaban memerlukan pemeriksaan lebih lanjut. "
                    f"Status: {result['status']}"
                )

            with st.expander("📚 Lihat Top-3 Evidence"):

                for i, row in enumerate(
                    evidence,
                    start=1,
                ):

                    st.markdown(
                        f"**Evidence {i} — {row['source']}**"
                    )

                    st.caption(
                        f"Focus area: {row['focus_area']} | "
                        f"Chunk: {row['chunk_id']}"
                    )

                    st.write(row["chunk_text"])

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "language": language,
                "method": method,
                "evidence": evidence,
                "status": result["status"],
            })

        except Exception as error:

            st.error(
                f"Terjadi kesalahan: {type(error).__name__}: "
                f"{error}"
            )

            st.exception(error)