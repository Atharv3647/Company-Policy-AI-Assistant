#!/usr/bin/env python3
"""
VectorDB -- a vector database built from scratch in Python (with a web UI).

Implements three nearest-neighbour search algorithms side by side
(HNSW, KD-Tree, Brute Force), three distance metrics (cosine, euclidean,
manhattan) and a RAG pipeline powered by a local LLM through Ollama.

Run it with:

    python main.py

then open http://localhost:8080 in your browser.

Optional environment variables (all have sensible defaults):

    PORT          port the web server listens on         (default 8080)
    HOST          interface the web server binds to      (default 127.0.0.1)
    OLLAMA_HOST   where Ollama is running                (default http://127.0.0.1:11434)
    EMBED_MODEL   Ollama model used for embeddings       (default nomic-embed-text)
    GEN_MODEL     Ollama model used for answers          (default llama3.2)
"""

import heapq
import math
import os
import random
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import requests
from flask import Flask, Response, jsonify, request, send_file

# KD-Tree search is recursive; give it head-room for larger trees.
sys.setrecursionlimit(10000)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DIMS = 16  # demo vectors
# Doc embedding dimension is determined at runtime from Ollama's model output.


# =====================================================================
#  DATA TYPES
# =====================================================================

@dataclass
class VectorItem:
    id: int
    metadata: str
    category: str
    emb: np.ndarray


DistFn = Callable[[np.ndarray, np.ndarray], float]
Neighbor = Tuple[float, int]  # (distance, item id)


def as_vec(values) -> np.ndarray:
    """Convert any sequence of numbers to a float32 numpy vector."""
    return np.asarray(values, dtype=np.float32)


# =====================================================================
#  DISTANCE METRICS
# =====================================================================

def euclidean(a: np.ndarray, b: np.ndarray) -> float:
    d = a - b
    return float(math.sqrt(float(np.dot(d, d))))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.dot(a, a))
    nb = float(np.dot(b, b))
    if na < 1e-9 or nb < 1e-9:
        return 1.0
    return 1.0 - float(np.dot(a, b)) / (math.sqrt(na) * math.sqrt(nb))


def manhattan(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).sum())


def get_dist_fn(metric: str) -> DistFn:
    if metric == "cosine":
        return cosine
    if metric == "manhattan":
        return manhattan
    return euclidean


# =====================================================================
#  BRUTE FORCE   O(N*d)   exact, baseline
# =====================================================================

class BruteForce:
    def __init__(self) -> None:
        self.items: List[VectorItem] = []

    def insert(self, v: VectorItem) -> None:
        self.items.append(v)

    def knn(self, q: np.ndarray, k: int, dist: DistFn) -> List[Neighbor]:
        r = [(dist(q, v.emb), v.id) for v in self.items]
        r.sort()
        return r[:k]

    def remove(self, item_id: int) -> None:
        self.items = [v for v in self.items if v.id != item_id]


# =====================================================================
#  KD-TREE   O(log N)   exact, axis-aligned partitioning
# =====================================================================

class KDNode:
    __slots__ = ("item", "left", "right")

    def __init__(self, item: VectorItem) -> None:
        self.item = item
        self.left: Optional["KDNode"] = None
        self.right: Optional["KDNode"] = None


class KDTree:
    def __init__(self, dims: int) -> None:
        self.dims = dims
        self.root: Optional[KDNode] = None

    def insert(self, v: VectorItem) -> None:
        node = KDNode(v)
        if self.root is None:
            self.root = node
            return
        cur, depth = self.root, 0
        while True:
            ax = depth % self.dims
            if v.emb[ax] < cur.item.emb[ax]:
                if cur.left is None:
                    cur.left = node
                    return
                cur = cur.left
            else:
                if cur.right is None:
                    cur.right = node
                    return
                cur = cur.right
            depth += 1

    def _knn(self, n: Optional[KDNode], q: np.ndarray, k: int, depth: int,
             dist: DistFn, heap: list) -> None:
        # `heap` is a max-heap on distance, stored as (-distance, -id).
        if n is None:
            return
        dn = dist(q, n.item.emb)
        if len(heap) < k or dn < -heap[0][0]:
            heapq.heappush(heap, (-dn, -n.item.id))
            if len(heap) > k:
                heapq.heappop(heap)
        ax = depth % self.dims
        diff = float(q[ax] - n.item.emb[ax])
        closer = n.left if diff < 0 else n.right
        farther = n.right if diff < 0 else n.left
        self._knn(closer, q, k, depth + 1, dist, heap)
        # Visit the far side only if the splitting plane is closer than the
        # current k-th best (the "ball within hyperslab" check).
        if len(heap) < k or abs(diff) < -heap[0][0]:
            self._knn(farther, q, k, depth + 1, dist, heap)

    def knn(self, q: np.ndarray, k: int, dist: DistFn) -> List[Neighbor]:
        heap: list = []
        self._knn(self.root, q, k, 0, dist, heap)
        return sorted((-nd, -nid) for nd, nid in heap)

    def rebuild(self, items: List[VectorItem]) -> None:
        self.root = None
        for v in items:
            self.insert(v)


# =====================================================================
#  HNSW -- Hierarchical Navigable Small World   O(log N)   approximate
# =====================================================================

class _HNSWNode:
    __slots__ = ("item", "max_lyr", "nbrs")

    def __init__(self, item: VectorItem, max_lyr: int) -> None:
        self.item = item
        self.max_lyr = max_lyr
        self.nbrs: List[List[int]] = [[] for _ in range(max_lyr + 1)]


class HNSW:
    def __init__(self, m: int = 16, ef_build: int = 200, seed: int = 42) -> None:
        self.M = m
        self.M0 = 2 * m
        self.ef_build = ef_build
        self.mL = 1.0 / math.log(m)
        self.G: Dict[int, _HNSWNode] = {}
        self.top_layer = -1
        self.entry_pt = -1
        self.rng = random.Random(seed)

    # -- helpers -------------------------------------------------------

    def _rand_level(self) -> int:
        u = 1.0 - self.rng.random()          # in (0, 1], avoids log(0)
        return int(math.floor(-math.log(u) * self.mL))

    def _search_layer(self, q: np.ndarray, ep: int, ef: int, lyr: int,
                      dist: DistFn) -> List[Neighbor]:
        G = self.G
        d0 = dist(q, G[ep].item.emb)
        visited = {ep}
        cands: List[Neighbor] = [(d0, ep)]        # min-heap on distance
        found: List[Tuple[float, int]] = [(-d0, ep)]  # max-heap (negated)

        while cands:
            cd, cid = heapq.heappop(cands)
            if len(found) >= ef and cd > -found[0][0]:
                break
            node = G[cid]
            if lyr >= len(node.nbrs):
                continue
            for nid in node.nbrs[lyr]:
                if nid in visited or nid not in G:
                    continue
                visited.add(nid)
                nd = dist(q, G[nid].item.emb)
                if len(found) < ef or nd < -found[0][0]:
                    heapq.heappush(cands, (nd, nid))
                    heapq.heappush(found, (-nd, nid))
                    if len(found) > ef:
                        heapq.heappop(found)

        return sorted((-nd, nid) for nd, nid in found)

    @staticmethod
    def _select_nbrs(cands: List[Neighbor], max_m: int) -> List[int]:
        return [nid for _, nid in cands[:max_m]]

    # -- public API ----------------------------------------------------

    def insert(self, item: VectorItem, dist: DistFn) -> None:
        G = self.G
        item_id = item.id
        lvl = self._rand_level()
        G[item_id] = _HNSWNode(item, lvl)

        if self.entry_pt == -1:
            self.entry_pt = item_id
            self.top_layer = lvl
            return

        ep = self.entry_pt
        # Phase 1: greedy descent through the layers above this node's level.
        for lc in range(self.top_layer, lvl, -1):
            if lc < len(G[ep].nbrs):
                w = self._search_layer(item.emb, ep, 1, lc, dist)
                if w:
                    ep = w[0][1]

        # Phase 2: beam search + bidirectional linking on each shared layer.
        for lc in range(min(self.top_layer, lvl), -1, -1):
            w = self._search_layer(item.emb, ep, self.ef_build, lc, dist)
            max_m = self.M0 if lc == 0 else self.M
            sel = self._select_nbrs(w, max_m)
            G[item_id].nbrs[lc] = sel

            for nid in sel:
                if nid not in G:
                    continue
                nbr = G[nid]
                while len(nbr.nbrs) <= lc:
                    nbr.nbrs.append([])
                conn = nbr.nbrs[lc]
                conn.append(item_id)
                if len(conn) > max_m:        # prune to the max_m closest
                    ds = sorted(
                        (dist(nbr.item.emb, G[c].item.emb), c)
                        for c in conn if c in G
                    )
                    conn[:] = [c for _, c in ds[:max_m]]
            if w:
                ep = w[0][1]

        if lvl > self.top_layer:
            self.top_layer = lvl
            self.entry_pt = item_id

    def knn(self, q: np.ndarray, k: int, ef: int, dist: DistFn) -> List[Neighbor]:
        if self.entry_pt == -1:
            return []
        G = self.G
        ep = self.entry_pt
        for lc in range(self.top_layer, 0, -1):
            if lc < len(G[ep].nbrs):
                w = self._search_layer(q, ep, 1, lc, dist)
                if w:
                    ep = w[0][1]
        w = self._search_layer(q, ep, max(ef, k), 0, dist)
        return w[:k]

    def remove(self, item_id: int) -> None:
        if item_id not in self.G:
            return
        for nd in self.G.values():
            for layer in nd.nbrs:
                if item_id in layer:
                    layer[:] = [x for x in layer if x != item_id]
        del self.G[item_id]
        if self.entry_pt == item_id:
            # Promote the node living on the highest remaining layer.
            if self.G:
                best = max(self.G, key=lambda i: self.G[i].max_lyr)
                self.entry_pt = best
                self.top_layer = self.G[best].max_lyr
            else:
                self.entry_pt = -1
                self.top_layer = -1

    def get_info(self) -> dict:
        max_l = max(self.top_layer + 1, 1)
        nodes_per_layer = [0] * max_l
        edges_per_layer = [0] * max_l
        nodes, edges = [], []
        for nid, nd in self.G.items():
            nodes.append({"id": nid, "metadata": nd.item.metadata,
                          "category": nd.item.category, "maxLyr": nd.max_lyr})
            for lc in range(min(nd.max_lyr, max_l - 1) + 1):
                nodes_per_layer[lc] += 1
                if lc < len(nd.nbrs):
                    for other in nd.nbrs[lc]:
                        if nid < other:
                            edges_per_layer[lc] += 1
                            edges.append({"src": nid, "dst": other, "lyr": lc})
        return {
            "topLayer": self.top_layer,
            "nodeCount": len(self.G),
            "nodesPerLayer": nodes_per_layer,
            "edgesPerLayer": edges_per_layer,
            "nodes": nodes,
            "edges": edges,
        }

    def __len__(self) -> int:
        return len(self.G)


# =====================================================================
#  VECTOR DATABASE  (demo 16D index: BruteForce + KD-Tree + HNSW)
# =====================================================================

def _now_us() -> int:
    return int(time.perf_counter() * 1_000_000)


class VectorDB:
    def __init__(self, dims: int) -> None:
        self.dims = dims
        self.store: Dict[int, VectorItem] = {}
        self.bf = BruteForce()
        self.kdt = KDTree(dims)
        # seed=8 makes the 20-point demo graph build 3 layers, which makes the
        # UI's HNSW layer view more interesting (any seed works correctly).
        self.hnsw = HNSW(16, 200, seed=8)
        self.mu = threading.Lock()
        self.next_id = 1

    def insert(self, meta: str, cat: str, emb, dist: DistFn) -> int:
        with self.mu:
            v = VectorItem(self.next_id, meta, cat, as_vec(emb))
            self.next_id += 1
            self.store[v.id] = v
            self.bf.insert(v)
            self.kdt.insert(v)
            self.hnsw.insert(v, dist)
            return v.id

    def remove(self, item_id: int) -> bool:
        with self.mu:
            if item_id not in self.store:
                return False
            del self.store[item_id]
            self.bf.remove(item_id)
            self.hnsw.remove(item_id)
            self.kdt.rebuild(list(self.store.values()))
            return True

    def search(self, q: np.ndarray, k: int, metric: str, algo: str) -> dict:
        with self.mu:
            dfn = get_dist_fn(metric)
            t0 = _now_us()
            if algo == "bruteforce":
                raw = self.bf.knn(q, k, dfn)
            elif algo == "kdtree":
                raw = self.kdt.knn(q, k, dfn)
            else:
                raw = self.hnsw.knn(q, k, 50, dfn)
            us = _now_us() - t0

            hits = []
            for d, item_id in raw:
                v = self.store.get(item_id)
                if v is not None:
                    hits.append({"id": v.id, "meta": v.metadata, "cat": v.category,
                                 "emb": v.emb, "dist": d})
            return {"hits": hits, "us": us, "algo": algo, "metric": metric}

    def benchmark(self, q: np.ndarray, k: int, metric: str) -> dict:
        with self.mu:
            dfn = get_dist_fn(metric)

            def timed(fn) -> int:
                t = _now_us()
                fn()
                return _now_us() - t

            return {
                "bfUs": timed(lambda: self.bf.knn(q, k, dfn)),
                "kdUs": timed(lambda: self.kdt.knn(q, k, dfn)),
                "hnswUs": timed(lambda: self.hnsw.knn(q, k, 50, dfn)),
                "n": len(self.store),
            }

    def all(self) -> List[VectorItem]:
        with self.mu:
            return list(self.store.values())

    def hnsw_info(self) -> dict:
        with self.mu:
            return self.hnsw.get_info()

    def size(self) -> int:
        with self.mu:
            return len(self.store)


# =====================================================================
#  TEXT CHUNKER
# =====================================================================

def chunk_text(text: str, chunk_words: int = 250, overlap_words: int = 30) -> List[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_words:
        return [text]

    chunks = []
    step = chunk_words - overlap_words
    for i in range(0, len(words), step):
        end = min(i + chunk_words, len(words))
        chunks.append(" ".join(words[i:end]))
        if end == len(words):
            break
    return chunks


# =====================================================================
#  OLLAMA CLIENT -- wraps the local Ollama REST API
#  Install:  https://ollama.com
#  Models:   ollama pull nomic-embed-text
#            ollama pull llama3.2
# =====================================================================

class OllamaError(Exception):
    """Raised when Ollama can't be reached or returns an error."""


class OllamaClient:
    def __init__(self, base_url: str = "http://127.0.0.1:11434",
                 embed_model: str = "nomic-embed-text",
                 gen_model: str = "llama3.2") -> None:
        self.base_url = base_url.rstrip("/")
        self.embed_model = embed_model
        self.gen_model = gen_model

    def is_available(self) -> bool:
        try:
            r = requests.get(self.base_url + "/api/tags", timeout=2)
            return r.status_code == 200
        except requests.RequestException:
            return False

    @staticmethod
    def _error_text(resp: requests.Response) -> str:
        try:
            return str(resp.json().get("error", resp.text))
        except ValueError:
            return resp.text

    def embed(self, text: str) -> np.ndarray:
        """Return the embedding for `text`. Raises OllamaError on failure."""
        try:
            r = requests.post(
                self.base_url + "/api/embeddings",
                json={"model": self.embed_model, "prompt": text},
                timeout=(3, 30),
            )
            if r.status_code == 200:
                emb = r.json().get("embedding") or []
                if emb:
                    return as_vec(emb)
            elif r.status_code == 404 and "not found" not in self._error_text(r).lower():
                # Very new Ollama builds expose /api/embed instead.
                r2 = requests.post(
                    self.base_url + "/api/embed",
                    json={"model": self.embed_model, "input": text},
                    timeout=(3, 30),
                )
                if r2.status_code == 200:
                    embs = r2.json().get("embeddings") or []
                    if embs and embs[0]:
                        return as_vec(embs[0])
                r = r2
            raise OllamaError(
                f"Ollama error ({r.status_code}): {self._error_text(r)}. "
                f"Make sure the model is installed: ollama pull {self.embed_model}"
            )
        except requests.RequestException:
            raise OllamaError(
                "Ollama unavailable. Install from https://ollama.com then run: "
                f"ollama pull {self.embed_model} && ollama pull {self.gen_model}"
            )

    def generate(self, prompt: str) -> str:
        """Return the model's answer, or an 'ERROR: ...' string on failure."""
        try:
            r = requests.post(
                self.base_url + "/api/generate",
                json={"model": self.gen_model, "prompt": prompt, "stream": False},
                timeout=(3, 180),   # LLMs can be slow
            )
        except requests.RequestException:
            return "ERROR: Ollama unavailable. Run: ollama serve"
        if r.status_code != 200:
            return (f"ERROR: Ollama returned {r.status_code}: {self._error_text(r)}. "
                    f"Try: ollama pull {self.gen_model}")
        return str(r.json().get("response", ""))


# =====================================================================
#  DOCUMENT DATABASE -- HNSW over real Ollama embeddings
# =====================================================================

@dataclass
class DocItem:
    id: int
    title: str
    text: str
    emb: np.ndarray


class DocumentDB:
    def __init__(self) -> None:
        self.store: Dict[int, DocItem] = {}
        self.hnsw = HNSW(16, 200)
        self.bf = BruteForce()      # brute-force fallback for small sets
        self.mu = threading.Lock()
        self.next_id = 1
        self.dims = 0               # set from the first inserted embedding

    def insert(self, title: str, text: str, emb: np.ndarray) -> int:
        with self.mu:
            if self.dims == 0:
                self.dims = int(len(emb))
            item = DocItem(self.next_id, title, text, emb)
            self.next_id += 1
            self.store[item.id] = item
            vi = VectorItem(item.id, title, "doc", emb)
            self.hnsw.insert(vi, cosine)
            self.bf.insert(vi)
            return item.id

    def search(self, q: np.ndarray, k: int, max_dist: float = 0.7) -> List[Tuple[float, DocItem]]:
        with self.mu:
            if not self.store:
                return []
            if len(q) != self.dims:
                return []
            raw = (self.bf.knn(q, k, cosine) if len(self.store) < 10
                   else self.hnsw.knn(q, k, 50, cosine))
            return [(d, self.store[i]) for d, i in raw
                    if i in self.store and d <= max_dist]

    def remove(self, item_id: int) -> bool:
        with self.mu:
            if item_id not in self.store:
                return False
            del self.store[item_id]
            self.hnsw.remove(item_id)
            self.bf.remove(item_id)
            return True

    def all(self) -> List[DocItem]:
        with self.mu:
            return list(self.store.values())

    def size(self) -> int:
        with self.mu:
            return len(self.store)

    def get_dims(self) -> int:
        return self.dims


# =====================================================================
#  DEMO DATA (16D categorical vectors)
#  Dims 0-3: CS | Dims 4-7: Math | Dims 8-11: Food | Dims 12-15: Sports
# =====================================================================

DEMO_DATA = [
    ("Linked List: nodes connected by pointers", "cs",
     [0.90, 0.85, 0.72, 0.68, 0.12, 0.08, 0.15, 0.10, 0.05, 0.08, 0.06, 0.09, 0.07, 0.11, 0.08, 0.06]),
    ("Binary Search Tree: O(log n) search and insert", "cs",
     [0.88, 0.82, 0.78, 0.74, 0.15, 0.10, 0.08, 0.12, 0.06, 0.07, 0.08, 0.05, 0.09, 0.06, 0.07, 0.10]),
    ("Dynamic Programming: memoization overlapping subproblems", "cs",
     [0.82, 0.76, 0.88, 0.80, 0.20, 0.18, 0.12, 0.09, 0.07, 0.06, 0.08, 0.07, 0.08, 0.09, 0.06, 0.07]),
    ("Graph BFS and DFS: breadth and depth first traversal", "cs",
     [0.85, 0.80, 0.75, 0.82, 0.18, 0.14, 0.10, 0.08, 0.06, 0.09, 0.07, 0.06, 0.10, 0.08, 0.09, 0.07]),
    ("Hash Table: O(1) lookup with collision chaining", "cs",
     [0.87, 0.78, 0.70, 0.76, 0.13, 0.11, 0.09, 0.14, 0.08, 0.07, 0.06, 0.08, 0.07, 0.10, 0.08, 0.09]),
    ("Calculus: derivatives integrals and limits", "math",
     [0.12, 0.15, 0.18, 0.10, 0.91, 0.86, 0.78, 0.72, 0.08, 0.06, 0.07, 0.09, 0.07, 0.08, 0.06, 0.10]),
    ("Linear Algebra: matrices eigenvalues eigenvectors", "math",
     [0.20, 0.18, 0.15, 0.12, 0.88, 0.90, 0.82, 0.76, 0.09, 0.07, 0.08, 0.06, 0.10, 0.07, 0.08, 0.09]),
    ("Probability: distributions random variables Bayes theorem", "math",
     [0.15, 0.12, 0.20, 0.18, 0.84, 0.80, 0.88, 0.82, 0.07, 0.08, 0.06, 0.10, 0.09, 0.06, 0.09, 0.08]),
    ("Number Theory: primes modular arithmetic RSA cryptography", "math",
     [0.22, 0.16, 0.14, 0.20, 0.80, 0.85, 0.76, 0.90, 0.08, 0.09, 0.07, 0.06, 0.08, 0.10, 0.07, 0.06]),
    ("Combinatorics: permutations combinations generating functions", "math",
     [0.18, 0.20, 0.16, 0.14, 0.86, 0.78, 0.84, 0.80, 0.06, 0.07, 0.09, 0.08, 0.06, 0.09, 0.10, 0.07]),
    ("Neapolitan Pizza: wood-fired dough San Marzano tomatoes", "food",
     [0.08, 0.06, 0.09, 0.07, 0.07, 0.08, 0.06, 0.09, 0.90, 0.86, 0.78, 0.72, 0.08, 0.06, 0.09, 0.07]),
    ("Sushi: vinegared rice raw fish and nori rolls", "food",
     [0.06, 0.08, 0.07, 0.09, 0.09, 0.06, 0.08, 0.07, 0.86, 0.90, 0.82, 0.76, 0.07, 0.09, 0.06, 0.08]),
    ("Ramen: noodle soup with chashu pork and soft-boiled eggs", "food",
     [0.09, 0.07, 0.06, 0.08, 0.08, 0.09, 0.07, 0.06, 0.82, 0.78, 0.90, 0.84, 0.09, 0.07, 0.08, 0.06]),
    ("Tacos: corn tortillas with carnitas salsa and cilantro", "food",
     [0.07, 0.09, 0.08, 0.06, 0.06, 0.07, 0.09, 0.08, 0.78, 0.82, 0.86, 0.90, 0.06, 0.08, 0.07, 0.09]),
    ("Croissant: laminated pastry with buttery flaky layers", "food",
     [0.06, 0.07, 0.10, 0.09, 0.10, 0.06, 0.07, 0.10, 0.85, 0.80, 0.76, 0.82, 0.09, 0.07, 0.10, 0.06]),
    ("Basketball: fast-paced shooting dribbling slam dunks", "sports",
     [0.09, 0.07, 0.08, 0.10, 0.08, 0.09, 0.07, 0.06, 0.08, 0.07, 0.09, 0.06, 0.91, 0.85, 0.78, 0.72]),
    ("Football: tackles touchdowns field goals and strategy", "sports",
     [0.07, 0.09, 0.06, 0.08, 0.09, 0.07, 0.10, 0.08, 0.07, 0.09, 0.08, 0.07, 0.87, 0.89, 0.82, 0.76]),
    ("Tennis: racket volleys groundstrokes and Wimbledon serves", "sports",
     [0.08, 0.06, 0.09, 0.07, 0.07, 0.08, 0.06, 0.09, 0.09, 0.06, 0.07, 0.08, 0.83, 0.80, 0.88, 0.82]),
    ("Chess: openings endgames tactics strategic board game", "sports",
     [0.25, 0.20, 0.22, 0.18, 0.22, 0.18, 0.20, 0.15, 0.06, 0.08, 0.07, 0.09, 0.80, 0.84, 0.78, 0.90]),
    ("Swimming: butterfly freestyle backstroke Olympic competition", "sports",
     [0.06, 0.08, 0.07, 0.09, 0.08, 0.06, 0.09, 0.07, 0.10, 0.08, 0.06, 0.07, 0.85, 0.82, 0.86, 0.80]),
]


def load_demo(db: VectorDB) -> None:
    dist = get_dist_fn("cosine")
    for meta, cat, emb in DEMO_DATA:
        db.insert(meta, cat, emb, dist)


# =====================================================================
#  GLOBAL STATE + HTTP SERVER
# =====================================================================

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not OLLAMA_URL.startswith(("http://", "https://")):
    OLLAMA_URL = "http://" + OLLAMA_URL

db = VectorDB(DIMS)
doc_db = DocumentDB()
ollama = OllamaClient(
    OLLAMA_URL,
    embed_model=os.environ.get("EMBED_MODEL", "nomic-embed-text"),
    gen_model=os.environ.get("GEN_MODEL", "llama3.2"),
)
load_demo(db)

app = Flask(__name__)
app.json.sort_keys = False          # keep keys in the order we write them


@app.after_request
def add_cors(resp: Response) -> Response:
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp


def parse_vec(s: str) -> np.ndarray:
    """Parse '0.1,0.2,0.3' into a vector, skipping tokens that aren't numbers."""
    vals = []
    for tok in (s or "").split(","):
        try:
            vals.append(float(tok))
        except ValueError:
            pass
    return as_vec(vals)


def r4(values) -> List[float]:
    return [round(float(x), 4) for x in values]


def get_k(default: int = 5) -> int:
    try:
        return max(1, int(request.args.get("k", default)))
    except (TypeError, ValueError):
        return default


def json_body() -> dict:
    data = request.get_json(force=True, silent=True)
    return data if isinstance(data, dict) else {}


def error(msg: str, status: int = 400):
    return jsonify({"error": msg}), status


# -- DEMO VECTOR ENDPOINTS ---------------------------------------------

@app.get("/search")
def search_route():
    q = parse_vec(request.args.get("v", ""))
    if len(q) != DIMS:
        return error(f"need {DIMS}D vector")
    k = get_k()
    metric = request.args.get("metric") or "cosine"
    algo = request.args.get("algo") or "hnsw"

    out = db.search(q, k, metric, algo)
    return jsonify({
        "results": [
            {"id": h["id"], "metadata": h["meta"], "category": h["cat"],
             "distance": round(h["dist"], 6), "embedding": r4(h["emb"])}
            for h in out["hits"]
        ],
        "latencyUs": out["us"],
        "algo": out["algo"],
        "metric": out["metric"],
    })


@app.post("/insert")
def insert_route():
    body = json_body()
    meta = str(body.get("metadata") or "")
    cat = str(body.get("category") or "")
    emb = body.get("embedding")
    try:
        vec = as_vec(emb)
    except (TypeError, ValueError):
        return error("invalid body")
    if not meta or vec.ndim != 1 or len(vec) != DIMS:
        return error("invalid body")
    new_id = db.insert(meta, cat, vec, get_dist_fn("cosine"))
    return jsonify({"id": new_id})


@app.delete("/delete/<int:item_id>")
def delete_route(item_id: int):
    return jsonify({"ok": db.remove(item_id)})


@app.get("/items")
def items_route():
    return jsonify([
        {"id": v.id, "metadata": v.metadata, "category": v.category,
         "embedding": r4(v.emb)}
        for v in db.all()
    ])


@app.get("/benchmark")
def benchmark_route():
    q = parse_vec(request.args.get("v", ""))
    if len(q) != DIMS:
        return error(f"need {DIMS}D vector")
    b = db.benchmark(q, get_k(), request.args.get("metric") or "cosine")
    return jsonify({"bruteforceUs": b["bfUs"], "kdtreeUs": b["kdUs"],
                    "hnswUs": b["hnswUs"], "itemCount": b["n"]})


@app.get("/hnsw-info")
def hnsw_info_route():
    return jsonify(db.hnsw_info())


# -- DOCUMENT + RAG ENDPOINTS ------------------------------------------

@app.post("/doc/insert")
def doc_insert_route():
    """Chunk the text, embed each chunk via Ollama, store in DocumentDB."""
    body = json_body()
    title = str(body.get("title") or "")
    text = str(body.get("text") or "")
    if not title or not text:
        return error("need title and text")

    chunks = chunk_text(text, 250, 30)
    embeddings = []
    try:
        for c in chunks:                 # embed everything first, so a failure
            embeddings.append(ollama.embed(c))   # half-way doesn't leave partial docs
    except OllamaError as e:
        return error(str(e), 503)

    ids = []
    for i, (c, emb) in enumerate(zip(chunks, embeddings)):
        chunk_title = f"{title} [{i + 1}/{len(chunks)}]" if len(chunks) > 1 else title
        ids.append(doc_db.insert(chunk_title, c, emb))
    return jsonify({"ids": ids, "chunks": len(chunks), "dims": doc_db.get_dims()})


@app.delete("/doc/delete/<int:item_id>")
def doc_delete_route(item_id: int):
    return jsonify({"ok": doc_db.remove(item_id)})


@app.get("/doc/list")
def doc_list_route():
    out = []
    for d in doc_db.all():
        preview = d.text[:120] + ("\u2026" if len(d.text) > 120 else "")
        out.append({"id": d.id, "title": d.title, "preview": preview,
                    "words": d.text.count(" ") + 1})
    return jsonify(out)


@app.post("/doc/search")
def doc_search_route():
    """Fast retrieval only (no LLM) -- used by the UI's scatter-plot visualizer."""
    body = json_body()
    question = str(body.get("question") or "")
    k = _body_k(body)
    if not question:
        return error("need question")
    try:
        q_emb = ollama.embed(question)
    except OllamaError as e:
        return error(str(e), 503)

    hits = doc_db.search(q_emb, k)
    return jsonify({"contexts": [
        {"id": d.id, "title": d.title, "distance": round(dist, 4)}
        for dist, d in hits
    ]})


@app.post("/doc/ask")
def doc_ask_route():
    """Full RAG pipeline: embed -> retrieve -> generate."""
    body = json_body()
    question = str(body.get("question") or "")
    k = _body_k(body)
    if not question:
        return error("need question")

    # Step 1: embed the question
    try:
        q_emb = ollama.embed(question)
    except OllamaError as e:
        return error(str(e), 503)

    # Step 2: retrieve top-k relevant chunks
    hits = doc_db.search(q_emb, k)

    # Step 3: build the prompt
    ctx = "".join(f"[{i + 1}] {d.title}:\n{d.text}\n\n" for i, (_, d) in enumerate(hits))
    prompt = (
        "You are a helpful assistant. Answer the user's question directly. "
        "Use the provided context if it contains relevant information. "
        "If it doesn't, just use your own general knowledge. "
        "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like "
        "'the context doesn't mention'. Just answer the question naturally.\n\n"
        f"Context:\n{ctx}Question: {question}\n\nAnswer:"
    )

    # Step 4: generate the answer
    answer = ollama.generate(prompt)

    # Step 5: return everything
    return jsonify({
        "answer": answer,
        "model": ollama.gen_model,
        "contexts": [
            {"id": d.id, "title": d.title, "text": d.text, "distance": round(dist, 4)}
            for dist, d in hits
        ],
        "docCount": doc_db.size(),
    })


def _body_k(body: dict, default: int = 3) -> int:
    try:
        return max(1, int(body.get("k", default)))
    except (TypeError, ValueError):
        return default


@app.get("/status")
def status_route():
    return jsonify({
        "ollamaAvailable": ollama.is_available(),
        "embedModel": ollama.embed_model,
        "genModel": ollama.gen_model,
        "docCount": doc_db.size(),
        "docDims": doc_db.get_dims(),
        "demoDims": DIMS,
        "demoCount": db.size(),
    })


@app.get("/stats")
def stats_route():
    return jsonify({
        "count": db.size(),
        "dims": DIMS,
        "algorithms": ["bruteforce", "kdtree", "hnsw"],
        "metrics": ["euclidean", "cosine", "manhattan"],
    })


# -- FRONTEND ----------------------------------------------------------

@app.get("/")
def index_route():
    path = os.path.join(BASE_DIR, "index.html")
    if not os.path.isfile(path):
        return Response("index.html not found next to main.py", status=404)
    return send_file(path, mimetype="text/html")


# =====================================================================
#  MAIN
# =====================================================================

def main() -> None:
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8080"))

    ollama_up = ollama.is_available()
    print("=== VectorDB Engine (Python) ===")
    print(f"http://localhost:{port}")
    print(f"{db.size()} demo vectors | {DIMS} dims | HNSW+KD-Tree+BruteForce")
    print("Ollama: " + ("ONLINE" if ollama_up else "OFFLINE (install from ollama.com)"))
    if ollama_up:
        print(f"  embed model: {ollama.embed_model}  gen model: {ollama.gen_model}")
    sys.stdout.flush()

    # Hide Flask's "development server" banner/warning; this is a local tool.
    try:
        import logging
        from flask import cli
        cli.show_server_banner = lambda *args, **kwargs: None

        class _NoDevWarning(logging.Filter):
            def filter(self, record: logging.LogRecord) -> bool:
                return "development server" not in record.getMessage()

        logging.getLogger("werkzeug").addFilter(_NoDevWarning())
    except Exception:
        pass
    app.run(host=host, port=port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
