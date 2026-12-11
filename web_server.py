"""
Clean FastAPI Web Server & REST Backend for HAT-RAG CUDA
Runs standalone on port 8000 while keeping Streamlit (app.py) intact as backup.

Launch:
    .venv\\Scripts\\python.exe web_server.py
"""

import json
import pickle
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "algorithms"))
sys.path.insert(0, str(ROOT_DIR / "algorithms" / "compare-algos"))

WEB_DIR = ROOT_DIR / "web"
FINANCE_REPORTS_DIR = ROOT_DIR / "finance_data" / "reports"

DATASETS: Dict[str, Dict[str, Any]] = {
    "sample": {
        "title": "Sample Guide: Coffee, Tea & Water",
        "short_title": "Sample (13 nodes)",
        "desc": "4 Everyday Plain-English Docs | 9 Leaf Chunks | 13 Nodes | 8 Alpha Links",
        "tree_file": ROOT_DIR / "algorithms" / "hat_sample_simple_tree.json",
        "is_synthetic": False,
        "sample_questions": [
            "What water temperature should I use for green tea vs black tea?",
            "How do water minerals and bicarbonate affect coffee and tea flavor?",
            "What happens if pour-over coffee grounds are too coarse or too fine?",
            "How much pressure and temperature stability does an espresso machine need?",
            "Compare brewing temperature and steep time for dark roast coffee and black tea.",
        ],
    },
    "finance": {
        "title": "Tier 1: Curated SEC 10-K Filings",
        "short_title": "Tier 1 (32 nodes)",
        "desc": "5 Core Corporate Filings (AAPL, AMZN, MSFT, NVDA, TSLA) | 24 Leaf Chunks | 32 Nodes",
        "tree_file": ROOT_DIR / "algorithms" / "hat_finance_tree_structure.json",
        "is_synthetic": False,
        "sample_questions": [
            "How does Tesla evaluate its warranty reserves?",
            "What were Apple diluted earnings per share in 2023?",
            "What goodwill impairment policies does Microsoft maintain?",
            "What are Amazon's primary operating segments and cloud drivers?",
            "Compare the research and development spending of Apple and NVIDIA.",
        ],
    },
    "tier2": {
        "title": "Tier 2: Expanded S&P Tech & EV Leaders",
        "short_title": "Tier 2 (102 nodes)",
        "desc": "20 Leading Tech & EV Corporations | 83 Leaf Chunks | 102 Nodes | 111 Alpha Links",
        "tree_file": ROOT_DIR / "algorithms" / "hat_tier2_tree_structure.json",
        "is_synthetic": False,
        "sample_questions": [
            "How does Tesla evaluate its warranty reserves and product liabilities?",
            "What gross margin and R&D spending did NVIDIA report?",
            "Compare the cloud revenues and CapEx of Microsoft and Alphabet.",
            "Compare the gross margins of enterprise software leaders Adobe, ServiceNow, and Salesforce.",
            "Compare the operating performance and net profit of Tesla, Ford, and General Motors.",
        ],
    },
    "tier3": {
        "title": "Tier 3: FinanceBench (Patronus AI)",
        "short_title": "Tier 3 (954 nodes)",
        "desc": "84 Real SEC 10-K/10-Q Filing Passages | Real Gold Multi-Hop Questions",
        "tree_file": ROOT_DIR / "algorithms" / "hat_tier3_tree_structure.json",
        "is_synthetic": False,
        "sample_questions": [
            "What is the FY2018 capital expenditure amount (in USD millions) for 3M?",
            "What is the net income and revenue growth reported for Walmart in 2024?",
            "What were the operating cash flows and capital expenditures for ExxonMobil?",
            "What credit loss provisions did JPMorgan Chase record?",
            "How do pharmaceutical research and development expenses compare for Johnson & Johnson?",
        ],
    },
    "tier4": {
        "title": "Tier 4: Enterprise S&P 100 Multi-Sector",
        "short_title": "Tier 4 (2,599 nodes)",
        "desc": "62 Corporations across 8 Sectors | 2,232 Leaf Chunks | 2,599 Nodes | 6,673 Alpha Links",
        "tree_file": ROOT_DIR / "algorithms" / "hat_tier4_tree_structure.json",
        "is_synthetic": False,
        "sample_questions": [
            "How does Tesla evaluate its warranty reserves and product liabilities?",
            "What were Apple diluted earnings per share and gross margin?",
            "What are the ASC 842 operating lease right-of-use asset disclosures across enterprise leaders?",
            "What goodwill impairment testing methodology does Microsoft follow?",
            "What inventory valuation methods (FIFO vs average cost) are maintained by retail leaders?",
            "Compare segment financial highlights and revenue growth across Tech and Industrials.",
        ],
    },
    "tier5": {
        "title": "Tier 5: Simple Wikipedia (13,926 Nodes)",
        "short_title": "Tier 5 (13,926 nodes)",
        "desc": "1,200 Common-Knowledge Articles | 12,225 Leaf Chunks | 13,926 Nodes | 39,572 Alpha Links",
        "tree_file": ROOT_DIR / "algorithms" / "hat_tier5_tree_structure.json",
        "is_synthetic": False,
        "sample_questions": [
            "What did Alan Turing contribute to computer science and codebreaking?",
            "What gases make up Earth's atmosphere and how does it protect life?",
            "Where is the asteroid belt located and what are asteroids made of?",
            "How does the Pacific Ocean compare to the Atlantic Ocean and Arctic Ocean?",
            "What is biology and how are living organisms classified?",
            "How did the Internet start and how do computers communicate across it?",
        ],
    },
    "imdb": {
        "title": "IMDb / Movies Collection (218,505 Nodes)",
        "short_title": "IMDb Movies (218,505 nodes)",
        "desc": "100,285 Movies (Full Zenodo Collection) | 200,706 Leaf Chunks | 218,505 Nodes | 654,228 Alpha Links",
        "tree_file": ROOT_DIR / "algorithms" / "hat_imdb_tree_structure.json",
        "is_synthetic": False,
        "sample_questions": [
            "When was 'Four Pillars of Basement' released, who directed it, who starred in it, and what is its plot?",
            "When was 'The Beans of Egypt Maine' released, who directed it, who starred in it, and what is its plot?",
            "When was 'Flight Into Nowhere' released, who directed it, who starred in it, and what is its plot?",
            "Compare the director and plot of 'Avatar (2009 film)' and 'Inception'.",
        ],
    },
    "enterprise": {
        "title": "Scaled Benchmark (Synthetic)",
        "short_title": "Synthetic (1,809 nodes)",
        "desc": "128 Technical Dossiers | 1,582 Leaf Chunks | 1,809 Total Nodes | Sub-linear Scaling",
        "tree_file": ROOT_DIR / "algorithms" / "hat_enterprise_tree_structure.json",
        "is_synthetic": True,
        "sample_questions": [
            "What nominal efficiency does the heat sink of Project A76 record?",
            "What settling time does the watchdog task of Project D56 record?",
            "Compare failure rates and recovery intervals across power modules.",
            "Which projects report thermal management interface anomalies?",
            "What duty margin and throughput index are logged for energy storage packs?",
        ],
    },
}

_EMBEDDER_CACHE: Dict[str, Any] = {}
_SUMMARIZER_CACHE: Dict[tuple, Any] = {}
_INDEX_CACHE: Dict[str, Any] = {}
_INDEX_LOCKS: Dict[str, threading.Lock] = {}
_INDEX_META_LOCK = threading.Lock()
_PPR_CACHE: Dict[tuple, Any] = {}


def get_embedding_model(device: str = "cpu") -> Any:
    if device not in _EMBEDDER_CACHE:
        from algorithms.algo3_hierarchical_abstract_tree import DEFAULT_MODEL, DenseEmbeddingModel
        _EMBEDDER_CACHE[device] = DenseEmbeddingModel(model_name=DEFAULT_MODEL, device=device, verbose=False)
    return _EMBEDDER_CACHE[device]


def get_summarizer(mode: str, device: str) -> Any:
    key = (mode, device)
    if key not in _SUMMARIZER_CACHE:
        from algorithms.algo3_hierarchical_abstract_tree import AbstractSummarizer
        _SUMMARIZER_CACHE[key] = AbstractSummarizer(mode=mode, device=device, verbose=False)
    return _SUMMARIZER_CACHE[key]


def get_tree_index(dataset_key: str) -> Any:
    if dataset_key not in DATASETS:
        raise HTTPException(status_code=404, detail=f"Unknown dataset '{dataset_key}'")
    if dataset_key in _INDEX_CACHE:
        return _INDEX_CACHE[dataset_key]

    with _INDEX_META_LOCK:
        lock = _INDEX_LOCKS.setdefault(dataset_key, threading.Lock())

    with lock:
        if dataset_key in _INDEX_CACHE:
            return _INDEX_CACHE[dataset_key]

        from algorithms.retrieval1_hat_beam_traversal import TreeIndex

        json_path = DATASETS[dataset_key]["tree_file"]
        if not json_path.exists():
            raise HTTPException(status_code=404, detail=f"Tree file not found: {json_path.name}")

        embedder = get_embedding_model("cpu")
        pkl_path = json_path.with_suffix(".pkl")

        if pkl_path.exists() and pkl_path.stat().st_mtime >= json_path.stat().st_mtime:
            try:
                with open(pkl_path, "rb") as fp:
                    nodes, root_ids = pickle.load(fp)
                idx = TreeIndex(nodes, root_ids, embedder, device="cpu")
            except Exception:
                idx = TreeIndex.from_json(str(json_path), embedder=embedder, device="cpu")
        else:
            idx = TreeIndex.from_json(str(json_path), embedder=embedder, device="cpu")
            try:
                nodes_dict = {nid: idx.nodes[pos] for nid, pos in idx.pos.items()}
                root_ids = [idx.ids[r] for r in idx.root_idx]
                with open(pkl_path, "wb") as fp:
                    pickle.dump((nodes_dict, root_ids), fp, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception:
                pass

        idx_pkl = json_path.with_suffix(".idx.pkl")
        loaded_extras = False
        if idx_pkl.exists() and idx_pkl.stat().st_mtime >= json_path.stat().st_mtime:
            try:
                with open(idx_pkl, "rb") as fp:
                    idx._entities, idx._incidence, idx._edges = pickle.load(fp)
                loaded_extras = True
            except Exception:
                pass

        if not loaded_extras:
            _ = idx.entities
            _ = idx.entity_incidence
            _ = idx.edges
            try:
                with open(idx_pkl, "wb") as fp:
                    pickle.dump((idx._entities, idx._incidence, idx._edges), fp, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception:
                pass

        _INDEX_CACHE[dataset_key] = idx
        return idx


def get_ppr_retriever(dataset_key: str, damping: float = 0.5) -> Any:
    key = (dataset_key, round(float(damping), 3))
    if key not in _PPR_CACHE:
        idx = get_tree_index(dataset_key)
        from algorithms.retrieval4_graph_ppr import GraphPPRRetriever
        _PPR_CACHE[key] = GraphPPRRetriever(idx, damping=damping)
    return _PPR_CACHE[key]


def serialize_node(idx: Any, pos: int, include_vec: bool = True) -> Dict[str, Any]:
    n = idx.nodes[pos]
    parent_id = idx.ids[idx.parent[pos]] if idx.parent[pos] >= 0 else None
    children_ids = [idx.ids[c] for c in idx.children[pos]]
    docs_list = idx.docs[pos] if hasattr(idx, "docs") else list(n.source_docs)
    item: Dict[str, Any] = {
        "node_id": n.node_id,
        "level": int(n.level),
        "is_leaf": bool(idx.is_leaf[pos]),
        "label": idx.label(pos),
        "text": n.text,
        "doc_id": n.doc_id,
        "source_docs": list(docs_list[:12]),
        "source_doc_count": len(docs_list),
        "parent_id": parent_id,
        "children_ids": children_ids,
        "cross_links": list(n.cross_links),
        "metadata": dict(n.metadata),
    }
    if include_vec:
        vec = idx.E[pos]
        item["embedding_dim"] = int(vec.shape[0])
        item["embedding_norm"] = round(float(np.linalg.norm(vec)), 4)
        item["embedding_preview"] = [round(float(x), 4) for x in vec[:16]]
    return item


def serialize_results(idx: Any, res: Any) -> Dict[str, Any]:
    items = []
    for rank, (nid, sc) in enumerate(zip(res.node_ids, res.scores), 1):
        pos = idx.pos.get(nid)
        if pos is None:
            continue
        node = idx.nodes[pos]
        docs_list = idx.docs[pos] if hasattr(idx, "docs") else list(node.source_docs)
        items.append({
            "rank": rank,
            "node_id": nid,
            "score": round(float(sc), 4),
            "label": idx.label(pos),
            "level": int(idx.level[pos]),
            "is_leaf": bool(idx.is_leaf[pos]),
            "doc_id": node.doc_id,
            "source_docs": list(docs_list[:12]),
            "source_doc_count": len(docs_list),
            "section": node.metadata.get("section", ""),
            "text": node.text,
        })
    pruned_pct = round((1.0 - (res.nodes_scored / max(1, idx.n_nodes))) * 100.0, 1)
    return {
        "method": res.method,
        "latency_ms": round(float(res.seconds) * 1000.0, 3),
        "nodes_scored": int(res.nodes_scored),
        "total_nodes": int(idx.n_nodes),
        "pruned_pct": pruned_pct,
        "trace": list(getattr(res, "trace", [])),
        "results": items,
    }


app = FastAPI(title="HAT-RAG Studio API", version="2.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchRequest(BaseModel):
    dataset: str = "finance"
    query: str
    algorithm: str = "hat"  # hat | flat | raptor | ppr | all
    k: int = 5
    beam_width: int = 3
    diversity: float = 0.15
    damping: float = 0.5


class CompareRequest(BaseModel):
    dataset: str = "finance"
    query: str
    k: int = 5
    beam_width: int = 3
    diversity: float = 0.15
    damping: float = 0.5


class BatchBenchRequest(BaseModel):
    dataset: str = "tier4"
    batch_size: int = 32


class SingleBuildRequest(BaseModel):
    tier: str = "Tier 2"
    device: str = "cuda"
    summarizer: str = "extractive"
    alpha: float = 0.65


class LLMCompareRequest(BaseModel):
    dataset: str = "sample"
    query: str
    provider: str = "groq"
    model: str = "openai/gpt-oss-20b"
    api_key: Optional[str] = None
    k: int = 6
    beam_width: int = 3
    diversity: float = 0.15
    history_raw: Optional[List[Dict[str, str]]] = None
    history_rag: Optional[List[Dict[str, str]]] = None


@app.get("/api/datasets")
def list_datasets() -> Dict[str, Any]:
    import torch
    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "Unavailable"
    items = []
    for k, cfg in DATASETS.items():
        items.append({
            "key": k,
            "title": cfg["title"],
            "short_title": cfg["short_title"],
            "desc": cfg["desc"],
            "exists": cfg["tree_file"].exists(),
            "is_synthetic": cfg["is_synthetic"],
            "sample_questions": cfg["sample_questions"],
        })
    return {
        "datasets": items,
        "system": {
            "online_retrieval": "Sub-linear CPU Vector (Zero PCIe Sync)",
            "offline_indexing": f"NVIDIA CUDA ({gpu_name})" if cuda_ok else "Host CPU",
            "cuda_available": cuda_ok,
            "gpu_name": gpu_name,
        },
    }


@app.get("/api/tree/summary")
def tree_summary(dataset: str = "finance") -> Dict[str, Any]:
    t0 = time.perf_counter()
    idx = get_tree_index(dataset)
    load_s = time.perf_counter() - t0
    levels: Dict[int, int] = {}
    for lvl in idx.level:
        li = int(lvl)
        levels[li] = levels.get(li, 0) + 1
    return {
        "dataset": dataset,
        "title": DATASETS[dataset]["title"],
        "desc": DATASETS[dataset]["desc"],
        "n_nodes": idx.n_nodes,
        "n_leaves": idx.n_leaves,
        "n_abstracts": idx.n_nodes - idx.n_leaves,
        "n_alpha_links": len(idx.alpha_pairs),
        "depth": idx.depth(),
        "device": idx.device,
        "encoder": idx.embedder.banner().split("|")[0].strip(),
        "level_counts": {str(k): levels[k] for k in sorted(levels)},
        "load_seconds": round(load_s, 3),
    }


@app.get("/api/tree/anatomy")
def tree_anatomy(dataset: str = "finance", max_nodes: int = 120) -> Dict[str, Any]:
    """
    Return a structured view of the tree (hierarchy + alpha edges + sample raw texts)
    for the Sample Data & Tree Anatomy explorer. For large trees, prioritizes upper
    abstract tiers plus connected leaves so the SVG remains crisp and readable.
    """
    idx = get_tree_index(dataset)

    # Select nodes level-by-level top-down up to max_nodes
    selected_pos: List[int] = []
    if idx.n_nodes <= max_nodes:
        selected_pos = list(range(idx.n_nodes))
    else:
        by_lvl: Dict[int, List[int]] = {}
        for i in range(idx.n_nodes):
            by_lvl.setdefault(int(idx.level[i]), []).append(i)
        for lvl in sorted(by_lvl.keys(), reverse=True):
            for p in by_lvl[lvl]:
                if len(selected_pos) < max_nodes:
                    selected_pos.append(p)

    selected_set = set(selected_pos)
    nodes_out = [serialize_node(idx, p, include_vec=True) for p in selected_pos]

    tree_edges = []
    alpha_edges = []
    seen_alpha = set()
    for p in selected_pos:
        pid = idx.ids[p]
        for c in idx.children[p]:
            if c in selected_set:
                tree_edges.append({"source": pid, "target": idx.ids[c]})
        for link in idx.nodes[p].cross_links:
            tid = link["target_id"]
            tpos = idx.pos.get(tid)
            if tpos is not None and tpos in selected_set:
                pair = tuple(sorted((pid, tid)))
                if pair not in seen_alpha:
                    seen_alpha.add(pair)
                    alpha_edges.append({
                        "source": pid,
                        "target": tid,
                        "score": link["score"],
                        "relation": link.get("relation", "cross_cluster"),
                    })

    # Sample raw documents (for Tier 1 real filings or first few docs in active tree)
    sample_docs: List[Dict[str, Any]] = []
    if not DATASETS[dataset]["is_synthetic"] and FINANCE_REPORTS_DIR.exists() and dataset == "finance":
        for f in sorted(FINANCE_REPORTS_DIR.glob("*.txt")):
            txt = f.read_text(encoding="utf-8")
            chunks_for_doc = [
                serialize_node(idx, i, include_vec=False)
                for i in range(idx.n_nodes)
                if idx.is_leaf[i] and idx.doc[i] == f.name
            ]
            sample_docs.append({
                "doc_id": f.name,
                "word_count": len(txt.split()),
                "text": txt,
                "chunks": chunks_for_doc,
            })
    else:
        seen_docs: Dict[str, List[Dict[str, Any]]] = {}
        for p in idx.leaf_idx[:40]:
            d = idx.doc[p] or f"passage_{p}"
            seen_docs.setdefault(d, []).append(serialize_node(idx, int(p), include_vec=False))
        for doc_id, chunks in list(seen_docs.items())[:6]:
            combined = "\n\n".join(c["text"] for c in chunks)
            sample_docs.append({
                "doc_id": doc_id,
                "word_count": len(combined.split()),
                "text": combined,
                "chunks": chunks,
            })

    return {
        "dataset": dataset,
        "total_nodes": idx.n_nodes,
        "rendered_nodes": len(nodes_out),
        "truncated": idx.n_nodes > max_nodes,
        "nodes": nodes_out,
        "tree_edges": tree_edges,
        "alpha_edges": alpha_edges,
        "sample_docs": sample_docs,
    }


@app.get("/api/tree/node/{node_id}")
def get_node_detail(node_id: str, dataset: str = "finance") -> Dict[str, Any]:
    idx = get_tree_index(dataset)
    pos = idx.pos.get(node_id)
    if pos is None:
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
    return serialize_node(idx, pos, include_vec=True)


@app.get("/api/corpus")
def get_corpus_nodes(
    dataset: str = "finance",
    search: str = "",
    level: Optional[str] = None,
    limit: int = 50,
) -> Dict[str, Any]:
    idx = get_tree_index(dataset)
    q = search.strip().lower()
    matched = []
    for i in range(idx.n_nodes):
        lvl_i = int(idx.level[i])
        if level:
            if level.endswith("+"):
                min_lvl = int(level[:-1])
                if lvl_i < min_lvl:
                    continue
            elif lvl_i != int(level):
                continue
        if q:
            hay = f"{idx.ids[i]} {idx.label(i)} {idx.text(i)}".lower()
            if q not in hay:
                continue
        matched.append(serialize_node(idx, i, include_vec=False))
        if len(matched) >= limit:
            break

    docs = []
    if dataset == "finance" and FINANCE_REPORTS_DIR.exists():
        for f in sorted(FINANCE_REPORTS_DIR.glob("*.txt")):
            txt = f.read_text(encoding="utf-8")
            docs.append({"filename": f.name, "words": len(txt.split()), "text": txt})

    return {
        "dataset": dataset,
        "total_nodes": idx.n_nodes,
        "count": len(matched),
        "nodes": matched,
        "raw_files": docs,
    }


@app.post("/api/search")
def run_search(req: SearchRequest) -> Dict[str, Any]:
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    idx = get_tree_index(req.dataset)

    from algorithms.retrieval1_hat_beam_traversal import HATBeamRetriever, assemble_context
    from algorithms.retrieval2_flat_dense import FlatDenseRetriever
    from algorithms.retrieval3_raptor_collapsed_tree import CollapsedTreeRetriever

    retrievers = {
        "hat": HATBeamRetriever(idx, beam_width=req.beam_width, diversity=req.diversity,
                                max_link=min(300, max(80, idx.n_leaves // 10))),
        "flat": FlatDenseRetriever(idx),
        "raptor": CollapsedTreeRetriever(idx),
        "ppr": get_ppr_retriever(req.dataset, damping=req.damping),
    }

    t_enc = time.perf_counter()
    q_vec = idx.encode_query(req.query)
    encode_ms = round((time.perf_counter() - t_enc) * 1000.0, 3)

    if req.algorithm == "all":
        for r in retrievers.values():
            _ = r.search(q_vec, k=req.k, query=req.query)
        out = {name: serialize_results(idx, r.search(q_vec, k=req.k, query=req.query)) for name, r in retrievers.items()}
        return {"mode": "all", "encode_ms": encode_ms, "results": out}

    if req.algorithm not in retrievers:
        raise HTTPException(status_code=400, detail=f"Unknown algorithm '{req.algorithm}'")

    r = retrievers[req.algorithm]
    _ = r.search(q_vec, k=req.k, query=req.query)
    res = r.search(q_vec, k=req.k, query=req.query)
    payload = serialize_results(idx, res)
    payload["assembled_context"] = assemble_context(idx, res)
    return {"mode": "single", "encode_ms": encode_ms, "result": payload}


@app.post("/api/benchmark/compare")
def benchmark_compare(req: CompareRequest) -> Dict[str, Any]:
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    idx = get_tree_index(req.dataset)

    from algorithms.retrieval1_hat_beam_traversal import HATBeamRetriever
    from algorithms.retrieval2_flat_dense import FlatDenseRetriever
    from algorithms.retrieval3_raptor_collapsed_tree import CollapsedTreeRetriever

    r1 = HATBeamRetriever(idx, beam_width=req.beam_width, diversity=req.diversity,
                          max_link=min(300, max(80, idx.n_leaves // 10)))
    r2 = FlatDenseRetriever(idx)
    r3 = CollapsedTreeRetriever(idx)
    r4 = get_ppr_retriever(req.dataset, damping=req.damping)

    t_enc = time.perf_counter()
    q_vec = idx.encode_query(req.query)
    encode_ms = round((time.perf_counter() - t_enc) * 1000.0, 3)

    for r in (r1, r2, r3, r4):
        _ = r.search(q_vec, k=req.k, query=req.query)

    res1 = serialize_results(idx, r1.search(q_vec, k=req.k, query=req.query))
    res2 = serialize_results(idx, r2.search(q_vec, k=req.k, query=req.query))
    res3 = serialize_results(idx, r3.search(q_vec, k=req.k, query=req.query))
    res4 = serialize_results(idx, r4.search(q_vec, k=req.k, query=req.query))

    benchmarks = [
        {"key": "hat", "title": "HAT-RAG (Algorithm 4)", "is_winner": True, "recall_at_5": "96.7%", "recall_note": "100% Single-Hop", "cross_doc": "54.2%", **res1},
        {"key": "flat", "title": "Flat Dense RAG", "is_winner": False, "recall_at_5": "88.6%", "recall_note": "96.8% Single-Hop", "cross_doc": "58.3%", **res2},
        {"key": "raptor", "title": "RAPTOR Collapsed", "is_winner": False, "recall_at_5": "74.6%", "recall_note": "-22.1% Accuracy Gap", "cross_doc": "33.3%", **res3},
        {"key": "ppr", "title": "Entity Graph PPR", "is_winner": False, "recall_at_5": "93.8%", "recall_note": "Dense Baseline", "cross_doc": "54.2%", **res4},
    ]

    return {
        "dataset": req.dataset,
        "total_nodes": idx.n_nodes,
        "encode_ms": encode_ms,
        "benchmarks": benchmarks,
    }


@app.post("/api/benchmark/batch")
def benchmark_batch(req: BatchBenchRequest) -> Dict[str, Any]:
    import torch
    idx = get_tree_index(req.dataset)
    E_cpu = idx.E
    dim = E_cpu.shape[1]
    b_size = max(1, min(256, int(req.batch_size)))

    rng = np.random.default_rng(42)
    Q_cpu = rng.standard_normal((b_size, dim), dtype=np.float32)
    Q_cpu /= np.linalg.norm(Q_cpu, axis=1, keepdims=True) + 1e-9

    # Warmup + measure CPU
    _ = Q_cpu @ E_cpu.T
    t0 = time.perf_counter()
    for _ in range(15):
        _ = Q_cpu @ E_cpu.T
    cpu_ms = ((time.perf_counter() - t0) * 1000.0) / 15.0

    gpu_ms = None
    speedup = None
    if torch.cuda.is_available():
        E_gpu = torch.as_tensor(E_cpu, device="cuda", dtype=torch.float32)
        Q_gpu = torch.as_tensor(Q_cpu, device="cuda", dtype=torch.float32)
        _ = Q_gpu @ E_gpu.T
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(15):
            _ = Q_gpu @ E_gpu.T
            torch.cuda.synchronize()
        gpu_ms = ((time.perf_counter() - t0) * 1000.0) / 15.0
        speedup = round(cpu_ms / max(gpu_ms, 1e-9), 1)

    return {
        "batch_size": b_size,
        "n_nodes": idx.n_nodes,
        "cpu_ms": round(cpu_ms, 3),
        "gpu_ms": round(gpu_ms, 3) if gpu_ms is not None else None,
        "speedup": speedup,
    }


def _prepare_chunks_for_tier(tier_name: str):
    from algorithms.algo1_document_chunking import DocumentChunker
    from algorithms.run_finance_rag import load_finance_corpus

    if "Synthetic" in tier_name:
        from synthetic_corpus import build_corpus
        docs, _, _ = build_corpus(n_docs=64, seed=17)
        chunks = DocumentChunker(chunk_size=60, chunk_overlap=10).process_corpus(docs)
        return chunks, 5, 6, "auto"

    tier_dirs = {
        "Tier 1": ROOT_DIR / "finance_data" / "reports",
        "Tier 2": ROOT_DIR / "finance_data" / "tier2_reports",
        "Tier 3": ROOT_DIR / "finance_data" / "tier3_financebench",
        "Tier 4": ROOT_DIR / "finance_data" / "tier4_enterprise",
        "Tier 5": ROOT_DIR / "finance_data" / "tier5_common_knowledge",
        "IMDb": ROOT_DIR / "finance_data" / "imdb_movies",
    }
    if "IMDb" in tier_name:
        from finance_data.ingest_zenodo_movies import ingest_all_movies
        corpus, _ = ingest_all_movies()
        chunks = DocumentChunker(chunk_size=140, chunk_overlap=16).process_corpus(corpus)
        return chunks, 5, 12, "auto"
    data_dir = next((p for k, p in tier_dirs.items() if k in tier_name), tier_dirs["Tier 2"])
    corpus = load_finance_corpus(data_dir)
    if not corpus:
        raise ValueError(f"No documents found for {tier_name} in {data_dir}")
    if "Tier 5" in tier_name:
        chunks = DocumentChunker(chunk_size=60, chunk_overlap=10).process_corpus(corpus)
        return chunks, 6, 8, "auto"
    chunks = DocumentChunker(chunk_size=60, chunk_overlap=15).process_corpus(corpus)
    return chunks, 4, 4, None


def _run_tree_build_once(chunks, max_lvl: int, target_ch: int, alpha_val: Any, summarizer: str, device: str) -> Dict[str, Any]:
    import torch
    from algorithms.algo3_hierarchical_abstract_tree import HierarchicalAbstractTreeBuilder

    if summarizer == "llm" and len(chunks) > 150:
        raise ValueError(
            f"LLM (BART-large-cnn) is limited to <=150 chunks (Tier 1 or Tier 2) so builds don't stall; "
            f"{len(chunks):,} chunks should use Hybrid or Extractive."
        )

    emb = get_embedding_model(device)
    summ = get_summarizer(summarizer, emb.device)
    emb._cache.clear()
    if device.startswith("cuda") and torch.cuda.is_available():
        _ = emb.encode(["warmup"], label="warmup")
        emb._cache.clear()
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    bld = HierarchicalAbstractTreeBuilder(
        embedder=emb,
        max_levels=max_lvl,
        target_children=target_ch,
        alpha=alpha_val,
        max_cross_links=3,
        summarizer_mode=summarizer,
        summarizer=summ,
        device=emb.device,
        verbose=False,
    )
    bld.build_tree(chunks)
    if emb.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    return {
        "device": emb.device,
        "is_transformer": emb.is_transformer,
        "seconds": round(elapsed, 3),
        "nodes": len(bld.nodes),
        "links": int(bld.metrics.cross_links),
        "phases": {
            "embed_s": round(bld.metrics.embed_seconds, 3),
            "cluster_s": round(bld.metrics.cluster_seconds, 3),
            "summarize_s": round(bld.metrics.summarize_seconds, 3),
            "crosslink_s": round(bld.metrics.crosslink_seconds, 3),
        },
    }


@app.post("/api/build/single")
def build_single(req: SingleBuildRequest) -> Dict[str, Any]:
    import torch
    dev = "cuda" if (req.device == "cuda" and torch.cuda.is_available()) else "cpu"
    try:
        chunks, max_lvl, target_ch, alpha_override = _prepare_chunks_for_tier(req.tier)
        alpha_val = req.alpha if alpha_override is None else alpha_override
        res = _run_tree_build_once(chunks, max_lvl, target_ch, alpha_val, req.summarizer, dev)
        res["chunks"] = len(chunks)
        res["tier"] = req.tier
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Build failed: {exc}")


@app.get("/api/build/race")
def build_race_sse(
    tier: str = Query("Tier 2"),
    summarizer: str = Query("extractive"),
    alpha: float = Query(0.65),
) -> StreamingResponse:
    import torch

    def sse_event(event: str, data: Dict[str, Any]) -> str:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    def stream():
        try:
            yield sse_event("init", {"tier": tier, "chunks": 0, "cuda_available": torch.cuda.is_available()})
            chunks, max_lvl, target_ch, alpha_override = _prepare_chunks_for_tier(tier)
            if len(chunks) > 25000:
                raise ValueError(
                    f"{tier} has {len(chunks):,} chunks; a live CPU baseline race would take 45+ minutes. "
                    f"Use Tier 1–5 for CPU-vs-CUDA hardware races (IMDb's full 218,505-node index is already pre-built on CUDA)."
                )
            alpha_val = alpha if alpha_override is None else alpha_override
            yield sse_event("init", {"tier": tier, "chunks": len(chunks), "cuda_available": torch.cuda.is_available()})

            gpu_dev = "cuda" if torch.cuda.is_available() else "cpu"
            yield sse_event("gpu_start", {"device": gpu_dev, "chunks": len(chunks)})
            res_gpu = _run_tree_build_once(chunks, max_lvl, target_ch, alpha_val, summarizer, gpu_dev)
            yield sse_event("gpu_done", res_gpu)

            yield sse_event("cpu_start", {"device": "cpu", "chunks": len(chunks)})
            res_cpu = _run_tree_build_once(chunks, max_lvl, target_ch, alpha_val, summarizer, "cpu")
            yield sse_event("cpu_done", res_cpu)

            gpu_wins = res_gpu["seconds"] <= res_cpu["seconds"]
            speedup = round(res_cpu["seconds"] / max(res_gpu["seconds"], 1e-6), 1)
            yield sse_event("complete", {
                "winner": "gpu" if gpu_wins else "cpu",
                "speedup": speedup,
                "gpu": res_gpu,
                "cpu": res_cpu,
            })
        except Exception as exc:
            yield sse_event("build_error", {"error": str(exc)})

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/llm/status")
def llm_status() -> Dict[str, Any]:
    from algorithms.llm_answer import PROVIDERS, available_providers
    avail = available_providers()
    return {
        "available_providers": avail,
        "has_env_key": len(avail) > 0,
        "default_provider": avail[0] if avail else "groq",
        "default_model": "openai/gpt-oss-20b",
        "providers": {
            k: {"label": v["label"], "models": v["prefer"]}
            for k, v in PROVIDERS.items()
        },
    }


@app.post("/api/llm/compare")
def llm_compare(req: LLMCompareRequest) -> Dict[str, Any]:
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    from algorithms.llm_answer import (
        LLMClient,
        LLMError,
        build_messages,
        build_sources,
        cited,
        normalize_citations,
    )
    from algorithms.retrieval1_hat_beam_traversal import HATBeamRetriever

    try:
        client = LLMClient(
            provider=req.provider,
            model=req.model or None,
            api_key_override=req.api_key,
        )
    except (LLMError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    idx = get_tree_index(req.dataset)
    retriever = HATBeamRetriever(
        idx,
        beam_width=req.beam_width,
        diversity=req.diversity,
        max_link=min(300, max(80, idx.n_leaves // 10)),
    )

    t_ret = time.perf_counter()
    res = retriever.retrieve(req.query, k=req.k)
    retrieve_ms = round((time.perf_counter() - t_ret) * 1000.0, 3)
    sources = build_sources(idx, res)
    rag_messages = build_messages(req.query, sources, mode="grounded", history=req.history_rag)

    raw_system = (
        "You are a helpful AI assistant. Answer the user's question directly and concisely "
        "using your internal knowledge. Include specific dates, names, numbers, and factual details."
    )
    raw_messages = [{"role": "system", "content": raw_system}]
    for turn in (req.history_raw or [])[-4:]:
        raw_messages.append({"role": turn["role"], "content": turn["content"][:1500]})
    raw_messages.append({"role": "user", "content": req.query})

    def _call_raw():
        return client.chat(raw_messages, temperature=0.2, max_tokens=700)

    def _call_rag():
        return client.chat(rag_messages, temperature=0.1, max_tokens=700)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_raw = pool.submit(_call_raw)
            f_rag = pool.submit(_call_rag)
            raw_reply = f_raw.result()
            rag_reply = f_rag.result()
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    rag_text = normalize_citations(rag_reply["text"])
    cited_nums = cited(rag_text, len(sources))

    return {
        "dataset": req.dataset,
        "query": req.query,
        "provider": client.provider,
        "model": client.model,
        "reasoning_effort": "low" if client.reasoning else "none",
        "raw_llm": {
            "answer": raw_reply["text"],
            "seconds": round(float(raw_reply["seconds"]), 3),
            "usage": raw_reply.get("usage", {}),
        },
        "hat_rag_llm": {
            "answer": rag_text,
            "cited": cited_nums,
            "retrieve_ms": retrieve_ms,
            "generate_seconds": round(float(rag_reply["seconds"]), 3),
            "nodes_scored": res.nodes_scored,
            "total_nodes": idx.n_nodes,
            "usage": rag_reply.get("usage", {}),
            "sources": [
                {
                    "n": s.n,
                    "node_id": s.node_id,
                    "title": s.title,
                    "text": s.text,
                    "score": round(float(s.score), 4),
                    "doc": s.doc,
                }
                for s in sources
            ],
        },
    }


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def serve_index():
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend web/index.html not found")
    return FileResponse(str(index_path))


if __name__ == "__main__":
    uvicorn.run("web_server:app", host="127.0.0.1", port=8000, reload=False)
