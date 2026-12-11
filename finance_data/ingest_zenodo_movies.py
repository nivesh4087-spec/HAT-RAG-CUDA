"""
Ingest the ENTIRE Zenodo movies.txt collection (~100,371 Wikipedia movie articles)
in-memory (no 100k tiny NTFS files) and build the CUDA HAT tree
(`algorithms/hat_imdb_tree_structure.json` + `.npy` sidecar + `.pkl` cache).
"""

import ast
import csv
import json
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "algorithms"))

CSV_PATH = ROOT / "finance_data" / "imdb_zenodo" / "movies.txt"
OUT_DIR = ROOT / "finance_data" / "imdb_movies"
TREE_PATH = ROOT / "algorithms" / "hat_imdb_tree_structure.json"


def _slug(title: str, max_len: int = 48) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")
    return s[:max_len] or "Movie"


def _clean_text(s: str) -> str:
    s = s.encode("utf-8", "replace").decode("utf-8")
    return re.sub(r"\s+", " ", s).strip()


def _format_sections(title: str, sections: List[List[str]], max_words: int = 200) -> str:
    parts = [f"# {title}"]
    used_words = 0
    for sec in sections:
        if not isinstance(sec, (list, tuple)) or len(sec) < 2:
            continue
        sec_title = _clean_text(str(sec[0])) or "Overview"
        sec_body = _clean_text(str(sec[1]))
        if not sec_body or len(sec_body) < 25:
            continue
        low = sec_title.lower()
        if any(skip in low for skip in ("reference", "external link", "see also", "further reading", "bibliography")):
            continue
        words = sec_body.split()
        remain = max_words - used_words
        if remain <= 15:
            break
        if len(words) > remain:
            sec_body = " ".join(words[:remain])
            used_words += remain
        else:
            used_words += len(words)
        parts.append(f"# {sec_title}\n{sec_body}")
    return "\n\n".join(parts) + "\n"


def ingest_all_movies() -> Tuple[Dict[str, str], List[str]]:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Missing {CSV_PATH}")

    csv.field_size_limit(10_000_000)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*.txt"):
        old.unlink()

    corpus: Dict[str, str] = {}
    niche_titles: List[str] = []
    sample_offsets = {10000, 25000, 45000, 65000, 85000, 95000}
    seen_titles = set()

    t0 = time.perf_counter()
    with open(CSV_PATH, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        next(reader, None)  # header
        for idx, row in enumerate(reader):
            if len(row) < 2:
                continue
            title = _clean_text(row[0])
            if not title or title in seen_titles:
                continue
            try:
                sections = ast.literal_eval(row[1])
            except Exception:
                continue
            if not isinstance(sections, list) or not sections:
                continue

            text = _format_sections(title, sections, max_words=200)
            if len(text.split()) < 25:
                continue

            seen_titles.add(title)
            doc_id = f"{idx:06d}_{_slug(title)}"
            corpus[doc_id] = text

            if idx >= 10000 and len(niche_titles) < 8:
                intro = _clean_text(str(sections[0][1])) if len(sections[0]) >= 2 else ""
                if (idx in sample_offsets or idx % 12000 == 0) and "directed by" in intro.lower():
                    niche_titles.append(title)

    questions = [
        f"When was '{t}' released, who directed it, who starred in it, and what is its plot?"
        for t in niche_titles[:6]
    ]
    questions.append("Compare the director and plot of 'Avatar (2009 film)' and 'Inception'.")
    (OUT_DIR / "niche_questions.json").write_text(json.dumps(questions, indent=2), encoding="utf-8")
    print(f"Ingested {len(corpus):,} movies in {time.perf_counter() - t0:.2f}s")
    for q in questions[:4]:
        print(f"  Trap Q: {q}")
    return corpus, questions


def build_imdb_tree(corpus: Dict[str, str]):
    from algo1_document_chunking import DocumentChunker
    from algo3_hierarchical_abstract_tree import DenseEmbeddingModel, HierarchicalAbstractTreeBuilder
    from retrieval1_hat_beam_traversal import TreeIndex

    t0 = time.perf_counter()
    chunker = DocumentChunker(chunk_size=140, chunk_overlap=16)
    chunks = chunker.process_corpus(corpus)
    print(f"Chunked {len(corpus):,} movies -> {len(chunks):,} chunks in {time.perf_counter() - t0:.2f}s")

    emb = DenseEmbeddingModel(device="cuda", verbose=True)
    builder = HierarchicalAbstractTreeBuilder(
        embedder=emb,
        max_levels=5,
        target_children=12,
        alpha="auto",
        max_cross_links=3,
        summarizer_mode="hybrid",
        device="cuda",
        verbose=True,
    )
    builder.build_tree(chunks)
    builder.save_tree_json(str(TREE_PATH), include_embeddings=True, sidecar=True)

    idx = TreeIndex(builder.nodes, [r.node_id for r in builder.root_nodes], emb, device="cpu")
    with open(TREE_PATH.with_suffix(".pkl"), "wb") as fp:
        pickle.dump(
            ({nid: idx.nodes[pos] for nid, pos in idx.pos.items()}, [idx.ids[r] for r in idx.root_idx]),
            fp,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    print(
        f"FULL_IMDB_BUILT seconds={time.perf_counter() - t0:.2f} "
        f"movies={len(corpus)} chunks={len(chunks)} nodes={len(builder.nodes)} links={builder.metrics.cross_links}"
    )


if __name__ == "__main__":
    corpus_dict, _ = ingest_all_movies()
    build_imdb_tree(corpus_dict)
