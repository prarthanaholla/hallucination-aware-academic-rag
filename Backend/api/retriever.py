# ================================================================
# backend/retriever.py  (v3)
# ================================================================

import os
import re
import chromadb
from sentence_transformers import SentenceTransformer

CHROMA_DIR      = "data/chromadb"
COLLECTION_NAME = "pesu_cse"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_TOP_K   = 5

# "old"    — dense search + the original routing filters (default, so past
#            eval results stay reproducible)
# "hybrid" — adds semester filtering, BM25 + dense fusion, and wider
#            faculty-topic routing (see retrieve_hybrid)
RETRIEVAL_MODE  = os.getenv("RETRIEVAL_MODE", "old")
RRF_K           = 60   # standard reciprocal-rank-fusion constant
FACULTY_TOPIC_TOP_K = 10   # hybrid: individual profiles, not one summary chunk

# "semester 5", "sem 5", "5th semester", "5th sem"
SEMESTER_PATTERN = re.compile(
    r"\b(?:semester|sem)\s*(\d)\b|\b(\d)(?:st|nd|rd|th)\s+sem(?:ester)?\b"
)

# Course list queries
LIST_PATTERNS = [
    r"\b(list|show|give|what are|all|every)\b.*\b(course|elective|subject)\b",
    r"\b(elective|subject|course)s?\b.*\b(sem|semester)\b",
    r"\b(sem|semester)\b.*\b(elective|course|subject)s?\b",
]

# Faculty domain queries — route to domain_summary chunks
WHO_TEACHES_PATTERNS = [
    r"\bwho teaches\b",
    r"\bwho work[s]? on\b",
    r"\bwho (?:are|is) (?:the )?(?:expert|specialist)\b",
    r"\bteach(?:es|ing)?\b.*\b(ml|dl|nlp|ai|cv)\b",
    r"\bfaculty\b.*\b(machine learning|deep learning|computer vision|nlp|natural language|cyber|cloud|iot|blockchain|image processing|generative ai)\b",
    r"\b(machine learning|deep learning|computer vision|nlp|natural language|cyber security|cloud computing|iot|blockchain|image processing|generative ai)\b.*\bfaculty\b",
    r"\b(machine learning|deep learning|computer vision|nlp|natural language|cyber security|cloud computing|iot|blockchain|image processing|generative ai)\b.*\b(teacher|professor|instructor|staff|teach|expert)\b",
    r"\bwho.*\b(machine learning|deep learning|computer vision|nlp|cyber|cloud|iot)\b",
]

# Email/contact queries
EMAIL_PATTERNS = [
    r"\bemail\b", r"\bcontact\b", r"\bmail\b",
]


class Retriever:

    def __init__(self, mode: str = None):
        print("Loading retriever...")
        self.mode       = mode or RETRIEVAL_MODE
        if self.mode not in ("old", "hybrid"):
            raise ValueError(f"RETRIEVAL_MODE must be 'old' or 'hybrid', got {self.mode!r}")
        self.model      = SentenceTransformer(EMBEDDING_MODEL)
        client          = chromadb.PersistentClient(path=CHROMA_DIR)
        self.collection = client.get_collection(COLLECTION_NAME)
        total           = self.collection.count()
        print(f"  Connected to ChromaDB — {total} chunks available (mode: {self.mode})\n")
        if self.mode == "hybrid":
            self._build_bm25()

    # ── Hybrid: in-memory BM25 over the same chunks (no re-embedding) ──
    @staticmethod
    def _tokenize(text: str) -> list:
        return re.findall(r"[a-z0-9]+", text.lower())

    def _build_bm25(self):
        from rank_bm25 import BM25Okapi
        data = self.collection.get(include=["documents", "metadatas"])
        self._ids   = data["ids"]
        self._docs  = data["documents"]
        self._metas = data["metadatas"]
        self._bm25  = BM25Okapi([self._tokenize(d) for d in self._docs])
        print(f"  BM25 index built over {len(self._ids)} chunks\n")

    @staticmethod
    def _matches(meta: dict, where: dict | None) -> bool:
        """Evaluate the subset of Chroma `where` syntax this module builds."""
        if not where:
            return True
        if "$and" in where:
            return all(Retriever._matches(meta, w) for w in where["$and"])
        if "$or" in where:
            return any(Retriever._matches(meta, w) for w in where["$or"])
        for field, cond in where.items():
            value = meta.get(field)
            if isinstance(cond, dict):
                if "$eq" in cond and value != cond["$eq"]:
                    return False
                if "$ne" in cond and value == cond["$ne"]:
                    return False
            elif value != cond:
                return False
        return True

    @staticmethod
    def _detect_semester(query: str) -> int | None:
        m = SEMESTER_PATTERN.search(query.lower())
        return int(m.group(1) or m.group(2)) if m else None

    def _detect_top_k(self, query: str) -> int:
        q = query.lower()
        for p in LIST_PATTERNS:
            if re.search(p, q):
                return 15           # need many chunks for course lists
        for p in WHO_TEACHES_PATTERNS:
            if re.search(p, q):
                if self.mode == "hybrid":
                    return FACULTY_TOPIC_TOP_K
                return 5            # domain_summary is one chunk — 5 is enough
        for p in EMAIL_PATTERNS:
            if re.search(p, q):
                return 8            # need profile chunks which have emails
        return DEFAULT_TOP_K

    def _detect_filters(self, query: str) -> dict | None:
        q = query.lower()

        # Email → faculty source only
        for p in EMAIL_PATTERNS:
            if re.search(p, q):
                return {"source": "faculty"}

        # Who teaches / domain query → domain_summary chunks only
        # These have ALL faculty per domain in one chunk with emails.
        # Hybrid widens this to every faculty chunk (profiles + expertise
        # too), since the domain summaries don't list everyone.
        for p in WHO_TEACHES_PATTERNS:
            if re.search(p, q):
                if self.mode == "hybrid":
                    return {"source": "faculty"}
                return {"$and": [
                {"source":     {"$eq": "faculty"}},
                {"chunk_type": {"$eq": "domain_summary"}},
            ]}

        # Calendar queries
        if re.search(
            r"\b(holiday|isa|ptm|ccm|fam|schedule|exam|semester start|result|lwd|last working)\b",
            q
        ):
            return {"source": "calendar"}

        for p in LIST_PATTERNS:
            if re.search(p, q):
                return {"source": "courses"}

        return None

    def retrieve(self, query: str, top_k: int = None, filters: dict = None) -> list:
        if self.mode == "hybrid":
            return self.retrieve_hybrid(query, top_k=top_k, filters=filters)
        if top_k is None:
            top_k = self._detect_top_k(query)
        if filters is None:
            filters = self._detect_filters(query)

        where = filters if filters else None

        results = self.collection.query(
            query_texts = [query],
            n_results   = top_k,
            where       = where,
            include     = ["documents", "metadatas", "distances"],
        )

        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            score = round(1 - dist, 4)
            chunks.append({"text": doc, "metadata": meta, "score": score})

        return chunks

    def retrieve_hybrid(self, query: str, top_k: int = None, filters: dict = None) -> list:
        """
        Dense + BM25 over the same filtered candidate set, merged with
        reciprocal rank fusion. On top of the routing filters, a
        "semester N" mention restricts COURSE chunks to that semester
        (other sources pass through, since calendar chunks use a
        different field).
        """
        if top_k is None:
            top_k = self._detect_top_k(query)
        if filters is None:
            filters = self._detect_filters(query)

        where = filters or None
        semester = self._detect_semester(query)
        if semester is not None:
            sem_clause = {"$or": [{"source": {"$ne": "courses"}},
                                  {"semester": {"$eq": semester}}]}
            where = {"$and": [where, sem_clause]} if where else sem_clause

        # Dense: rank every candidate (the collection is small)
        dense = self.collection.query(
            query_texts = [query],
            n_results   = len(self._ids),
            where       = where,
            include     = ["documents", "metadatas", "distances"],
        )
        dense_ids = dense["ids"][0]
        by_id = {i: {"text": d, "metadata": m, "score": round(1 - dist, 4)}
                 for i, d, m, dist in zip(dense_ids, dense["documents"][0],
                                          dense["metadatas"][0], dense["distances"][0])}

        # Sparse: BM25 over the same candidates, zero-score docs dropped
        scores = self._bm25.get_scores(self._tokenize(query))
        sparse_ids = [self._ids[i] for i in sorted(range(len(self._ids)), key=lambda i: -scores[i])
                      if scores[i] > 0 and self._ids[i] in by_id]

        fused = {}
        for ranking in (dense_ids, sparse_ids):
            for rank, cid in enumerate(ranking, 1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)

        top = sorted(fused, key=lambda cid: -fused[cid])[:top_k]
        # "score" stays the dense similarity, so the prompt's relevance
        # numbers mean the same thing in both modes
        return [{**by_id[cid], "rrf_score": round(fused[cid], 5)} for cid in top]

    def retrieve_for_verification(self, sentence: str, top_k: int = 3) -> list:
        return self.retrieve(sentence, top_k=top_k, filters=None)

    def format_context(self, chunks: list) -> str:
        lines = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk["metadata"].get("source", "")
            ctype  = chunk["metadata"].get("chunk_type", "")
            lines.append(f"[{i}] ({source}/{ctype}) {chunk['text']}")
        return "\n\n".join(lines)


# ── Test ────────────────────────────────────────────────────────
if __name__ == "__main__":
    r = Retriever()

    tests = [
        "Who teaches machine learning?",
        "Who teaches machine learning and what is their email?",
        "Which faculty work on deep learning?",
        "List the electives of 6th semester",
        "When is ISA 1 for odd semester 2025?",
        "What is the Python course about?",
        "What is the email of Ankita Singhai?",
    ]

    for q in tests:
        top_k   = r._detect_top_k(q)
        filters = r._detect_filters(q)
        chunks  = r.retrieve(q)
        print(f"\nQ: {q}")
        print(f"   top_k={top_k} | filters={filters}")
        for c in chunks[:2]:
            print(f"   [{c['score']:.2f}] {c['metadata'].get('chunk_type'):20s} | {c['text'][:80]}...")