# VectorDB — Build a Vector Database from Scratch in Python

A fully working **Vector Database** built from scratch in **Python** with a web UI.  
Implements **HNSW**, **KD-Tree**, and **Brute Force** search algorithms side-by-side, plus a **RAG pipeline** powered by a local LLM via Ollama.

> Built as an educational project to show how production vector databases like Pinecone, Weaviate, and Chroma actually work under the hood.

---

## Quick Start (TL;DR)

Already have Python 3.9+ and Ollama installed? These are all the commands you need.

**Windows (PowerShell):**
```powershell
ollama pull nomic-embed-text
ollama pull llama3.2
cd Your-OWN-AI-main
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

**macOS / Linux (Terminal):**
```bash
ollama pull nomic-embed-text
ollama pull llama3.2
cd Your-OWN-AI-main
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py
```

Then open **http://localhost:8080** in your browser.

New to all this? Follow the detailed [Step-by-Step Setup](#step-by-step-setup) below.

---

## What This Project Does

| Feature | Description |
|---|---|
| **3 Search Algorithms** | HNSW (production-grade), KD-Tree, Brute Force — run all three and compare speed |
| **3 Distance Metrics** | Cosine similarity, Euclidean distance, Manhattan distance |
| **16D Demo Vectors** | 20 pre-loaded semantic vectors across 4 categories (CS, Math, Food, Sports) |
| **2D PCA Scatter Plot** | Live visualization of semantic space — watch clusters form |
| **Real Document Embedding** | Paste any text → Ollama embeds it with `nomic-embed-text` (768D) |
| **RAG Pipeline** | Ask questions about your documents → HNSW retrieves context → local LLM answers |
| **Full REST API** | CRUD endpoints: insert, delete, search, benchmark, hnsw-info |

---

## How It Works

```
Your Text
    │
    ▼
Ollama (nomic-embed-text)          ← converts text to a 768-dimensional vector
    │
    ▼
HNSW Index (Python + NumPy)        ← indexes the vector in a multilayer graph
    │
    ▼
Semantic Search                    ← finds nearest neighbors in vector space
    │
    ▼
Ollama (llama3.2)                  ← reads retrieved chunks, generates an answer
    │
    ▼
Answer
```

**HNSW (Hierarchical Navigable Small World)** is the same algorithm used by Pinecone, Weaviate, Chroma, and Milvus. It builds a multilayer graph where each layer is progressively sparser — searches start at the top layer and zoom in, achieving O(log N) complexity instead of O(N) for brute force.

---

## Prerequisites

You need **2 things** installed on your computer (Windows, macOS, or Linux):

1. **Python 3.9 or newer** (runs the server)
2. **Ollama** (runs the local AI models)

*(Git is optional — only needed if you want to `git clone` the project instead of downloading the zip.)*

No C++ compiler is needed anymore.

---

## Step-by-Step Setup

### Step 1 — Install Python

**Windows**

1. Go to **https://www.python.org/downloads/** and download the latest Python 3 installer
2. Run it and **tick the box "Add python.exe to PATH"** on the first screen, then click **Install Now**
3. Open a **new PowerShell** window and verify:

```powershell
python --version
pip --version
```
You should see something like `Python 3.12.x`.

**macOS**

```bash
brew install python
python3 --version
pip3 --version
```
*(No Homebrew? Download the installer from https://www.python.org/downloads/ instead.)*

**Linux (Debian / Ubuntu)**

```bash
sudo apt update
sudo apt install python3 python3-venv python3-pip
python3 --version
pip3 --version
```

> On macOS and Linux the command is `python3`. On Windows it is `python`.  
> Once your virtual environment is activated (Step 4) you can use plain `python` and `pip` everywhere.

---

### Step 2 — Install Ollama (Local AI Models)

1. Install Ollama:
   - **Windows / macOS:** go to **https://ollama.com**, click **Download**, and run the installer
   - **Linux:**
     ```bash
     curl -fsSL https://ollama.com/install.sh | sh
     ```
2. Ollama starts automatically in the background (system tray on Windows, menu bar on macOS, a service on Linux)
3. Open **PowerShell / Terminal** and pull the two required models:

```bash
ollama pull nomic-embed-text
```
*(~274 MB — this is the embedding model)*

```bash
ollama pull llama3.2
```
*(~2 GB — this is the language model)*

4. Verify Ollama is running and both models are installed:

```bash
ollama list
```
You should see both models listed.

> **Minimum specs for Ollama:** 8GB RAM recommended. The models will use ~3GB total.

---

### Step 3 — Get the Project

**Option A — Downloaded zip:** unzip it, then open PowerShell / Terminal in the extracted folder:

```bash
cd Your-OWN-AI-main
```

**Option B — Git clone:**

```bash
git clone https://github.com/YOUR_USERNAME/VectorDB.git
cd VectorDB
```
*(Replace `YOUR_USERNAME` and the folder name with your actual repository details)*

Check that you're in the right place — you should see `main.py`, `index.html`, and `requirements.txt`:

```powershell
dir
```
```bash
ls
```

---

### Step 4 — Create a Virtual Environment

A virtual environment keeps this project's Python packages separate from the rest of your system.

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

> If PowerShell says *"running scripts is disabled on this system"*, run this once and then activate again:
> ```powershell
> Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
> .\venv\Scripts\Activate.ps1
> ```

**Windows (Command Prompt / cmd.exe):**
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

When it works, your prompt starts with `(venv)`.

---

### Step 5 — Install the Python Dependencies

With the virtual environment **activated**, run:

```bash
pip install -r requirements.txt
```

This installs three small packages:

| Package | Used for |
|---|---|
| `flask` | The web server and REST API |
| `numpy` | Fast vector math for distance calculations |
| `requests` | Talking to Ollama's HTTP API |

Verify they installed:

```bash
pip list
```

---

### Step 6 — Run Everything

Make sure Ollama is running (it normally starts automatically). If you're not sure, open a **separate terminal** and run:

```bash
ollama serve
```
*(If it says the address is already in use, Ollama is already running — that's fine, skip this.)*

Then, in your project terminal (with `(venv)` active), start the VectorDB server:

```bash
python main.py
```

You should see:
```
=== VectorDB Engine (Python) ===
http://localhost:8080
20 demo vectors | 16 dims | HNSW+KD-Tree+BruteForce
Ollama: ONLINE
  embed model: nomic-embed-text  gen model: llama3.2
```

**Open your browser** and go to:
```
http://localhost:8080
```

**To stop the server:** press `Ctrl + C` in the terminal.

**To leave the virtual environment:**
```bash
deactivate
```

---

### Running It Again Later

You only do Steps 1–5 once. Every other time, just:

**Windows (PowerShell):**
```powershell
cd Your-OWN-AI-main
.\venv\Scripts\Activate.ps1
python main.py
```

**macOS / Linux:**
```bash
cd Your-OWN-AI-main
source venv/bin/activate
python main.py
```

---

### Verify the Server Is Working

With the server running, open a **second** terminal and run this (works on Windows, macOS, and Linux, as long as the venv is active):

```bash
python -c "import requests; print(requests.get('http://localhost:8080/stats').json())"
```

You should get:
```
{'count': 20, 'dims': 16, 'algorithms': ['bruteforce', 'kdtree', 'hnsw'], 'metrics': ['euclidean', 'cosine', 'manhattan']}
```

---

## Configuration (Optional)

Everything works out of the box. If you want to change something, set an environment variable **before** running `python main.py`:

| Variable | Default | What it does |
|---|---|---|
| `PORT` | `8080` | Port the web server listens on |
| `HOST` | `127.0.0.1` | Network interface to bind to (`0.0.0.0` = reachable from other devices on your network) |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Where Ollama is running |
| `EMBED_MODEL` | `nomic-embed-text` | Ollama model used for embeddings |
| `GEN_MODEL` | `llama3.2` | Ollama model used to generate answers |

**Windows (PowerShell):**
```powershell
$env:PORT = "9000"
python main.py
```

**Windows (cmd.exe):**
```cmd
set PORT=9000
python main.py
```

**macOS / Linux:**
```bash
PORT=9000 python main.py
```

*(On Windows the variable stays set for that terminal window only. Close the window or use a fresh one to go back to the default.)*

### Use a Smaller/Faster LLM

If llama3.2 is too slow on your computer, switch to the 1B model — no code editing needed:

```bash
ollama pull llama3.2:1b
```

Then start the server with `GEN_MODEL` set:

**Windows (PowerShell):**
```powershell
$env:GEN_MODEL = "llama3.2:1b"
python main.py
```

**Windows (cmd.exe):**
```cmd
set GEN_MODEL=llama3.2:1b
python main.py
```

**macOS / Linux:**
```bash
GEN_MODEL=llama3.2:1b python main.py
```

> Prefer to hard-code it? Open `main.py`, find `gen_model=os.environ.get("GEN_MODEL", "llama3.2")` and change `"llama3.2"` to `"llama3.2:1b"`.

---

## Using the Application

### Tab 1: Search (Demo Vectors)

- Type any concept in the search box: `binary tree`, `sushi`, `basketball`, `calculus`
- Choose your algorithm: **HNSW**, **KD-Tree**, or **Brute Force**
- Choose distance metric: **Cosine**, **Euclidean**, or **Manhattan**
- Click **⚡ SEARCH** — results appear with distances, the matching point glows on the scatter plot
- Click **▶ COMPARE ALL ALGOS** to run all 3 algorithms and compare their speed

**The scatter plot** shows all 20 vectors projected to 2D using PCA. Notice how the 4 semantic categories (CS, Math, Food, Sports) form distinct clusters — this is what "semantic similarity" looks like visually.

### Tab 2: Documents (Real Embeddings)

This uses Ollama to generate **real 768-dimensional embeddings** from any text.

1. Type a title (e.g., `Operating Systems Notes`)
2. Paste any text — lecture notes, textbook paragraphs, Wikipedia articles
3. Click **⚡ EMBED & INSERT**
4. Long documents are automatically split into overlapping 250-word chunks
5. Each chunk gets its own embedding and is stored in a separate HNSW index

### Tab 3: Ask AI (RAG Pipeline)

1. Make sure you have inserted some documents in Tab 2 first
2. Type a question about your documents
3. Click **🤖 ASK AI**

What happens behind the scenes:
```
1. Your question → embedded with nomic-embed-text (768D vector)
2. HNSW search → finds 3 most semantically similar chunks
3. Retrieved chunks → sent as context to llama3.2
4. llama3.2 → generates an answer from your documents (falling back to its own knowledge if they don't help)
```

The answer appears with a typewriter effect. Click the **context chips** to see exactly which chunks the AI used.

> **Note:** all data is stored **in memory**. Documents you add are lost when you stop the server (the 20 demo vectors are reloaded on every start).

---

## REST API Reference

The server exposes a full REST API at `http://localhost:8080`.

### Demo Vector Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/search?v=f1,f2,...&k=5&metric=cosine&algo=hnsw` | K-NN search |
| `POST` | `/insert` | Insert a demo vector |
| `DELETE` | `/delete/:id` | Delete by ID |
| `GET` | `/items` | List all demo vectors |
| `GET` | `/benchmark?v=...&k=5&metric=cosine` | Compare all 3 algorithms |
| `GET` | `/hnsw-info` | HNSW graph structure and layer stats |
| `GET` | `/stats` | Database statistics |

`algo` is one of `hnsw`, `kdtree`, `bruteforce`. `metric` is one of `cosine`, `euclidean`, `manhattan`. Demo vectors must be exactly **16** numbers.

### Document & RAG Endpoints

| Method | Endpoint | Body | Description |
|---|---|---|---|
| `POST` | `/doc/insert` | `{"title":"...","text":"..."}` | Embed and store document |
| `GET` | `/doc/list` | — | List all stored documents |
| `DELETE` | `/doc/delete/:id` | — | Delete document chunk |
| `POST` | `/doc/search` | `{"question":"...","k":3}` | Retrieval only (no LLM) |
| `POST` | `/doc/ask` | `{"question":"...","k":3}` | RAG: retrieve + generate |
| `GET` | `/status` | — | Ollama status and model info |

Errors are returned as JSON: `{"error": "..."}` with HTTP status `400` (bad request) or `503` (Ollama unavailable / model missing).

### Example: Search

**macOS / Linux / Git Bash:**
```bash
curl "http://localhost:8080/search?v=0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1&k=3&metric=cosine&algo=hnsw"
```

**Windows PowerShell:**
```powershell
Invoke-RestMethod "http://localhost:8080/search?v=0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1&k=3&metric=cosine&algo=hnsw"
```

### Example: Ask a Question

*(Insert a document first — see Tab 2 above, or use the `/doc/insert` example below.)*

**macOS / Linux / Git Bash:**
```bash
curl -X POST http://localhost:8080/doc/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What is dynamic programming?","k":3}'
```

**Windows PowerShell:**
```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8080/doc/ask `
  -ContentType "application/json" `
  -Body '{"question":"What is dynamic programming?","k":3}'
```

### Example: Insert a Document

**macOS / Linux / Git Bash:**
```bash
curl -X POST http://localhost:8080/doc/insert \
  -H "Content-Type: application/json" \
  -d '{"title":"DP Notes","text":"Dynamic programming solves problems by combining solutions to overlapping subproblems and storing results to avoid recomputation."}'
```

**Windows PowerShell:**
```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8080/doc/insert `
  -ContentType "application/json" `
  -Body '{"title":"DP Notes","text":"Dynamic programming solves problems by combining solutions to overlapping subproblems and storing results to avoid recomputation."}'
```

### Example: From Python

Works the same on every operating system:

```python
import requests

BASE = "http://localhost:8080"

# Add a document, then ask about it
print(requests.post(f"{BASE}/doc/insert", json={
    "title": "DP Notes",
    "text": "Dynamic programming solves problems by combining solutions to overlapping subproblems."
}).json())

print(requests.post(f"{BASE}/doc/ask", json={
    "question": "What is dynamic programming?", "k": 3
}).json()["answer"])
```

---

## Project Structure

```
Your-OWN-AI-main/
├── main.py             ← Python backend (HNSW, KD-Tree, BruteForce, REST API, RAG)
├── index.html          ← Frontend (PCA scatter plot, chat UI, benchmark)
├── requirements.txt    ← Python dependencies (flask, numpy, requests)
├── .gitignore
└── README.md           ← This file
```

### Architecture (main.py)

```
BruteForce          O(N·d)      Exact, baseline
KDTree              O(log N)    Exact, axis-aligned partitioning
HNSW                O(log N)    Approximate, multilayer small-world graph

VectorDB            Unified interface over all 3 (16D demo vectors)
DocumentDB          HNSW-only index for real Ollama embeddings (768D)
OllamaClient        HTTP client → /api/embeddings + /api/generate
Flask app           REST API + serves index.html
```

The code is organised in the same sections as the original C++ version: distance metrics → BruteForce → KD-Tree → HNSW → VectorDB → text chunker → Ollama client → DocumentDB → demo data → HTTP server.

---

## Algorithm Deep Dive

### HNSW (Hierarchical Navigable Small World)

Nodes are inserted into a multilayer graph. Each node randomly gets assigned a maximum layer. Layer 0 has all nodes with many connections; higher layers have fewer nodes (exponentially fewer) with longer-range connections.

**Insert:** Start at the top layer, greedily find the nearest node, drop a layer, repeat. At each layer from your assigned max down to 0, run a beam search (ef_construction=200) and connect to the M nearest neighbors bidirectionally.

**Search:** Same greedy descent from top layer. At layer 0, expand to ef nearest candidates using a priority queue.

**Why it's fast:** The upper layers act like a highway — you quickly get to the right neighborhood, then zoom in at layer 0.

**Deleting:** a deleted node is simply unlinked from the graph (the graph is not repaired). After deleting a large share of the nodes, recall can drop slightly — this is a known simplification, and real systems rebuild or repair the graph.

### KD-Tree (K-Dimensional Tree)

Binary space partitioning. Each node splits space along one dimension (cycling through all dimensions). Search prunes entire subtrees when the closest possible point in that subtree can't beat the current best — the "ball within hyperslab" check.

**Weakness:** Degrades with high dimensions (curse of dimensionality). Works well for ≤20D, becomes close to brute force at 768D.

### Why HNSW Wins at High Dimensions

KD-Tree pruning relies on axis-aligned distance bounds. In high dimensions, almost all the space is near the boundary of the hypersphere — no subtrees get pruned. HNSW's graph-based approach doesn't have this problem.

---

## Common Issues

| Problem | Fix |
|---|---|
| `'python' is not recognized` (Windows) | Python isn't on PATH. Re-run the Python installer, choose **Modify**, and tick **Add python.exe to PATH**. Then open a *new* PowerShell |
| `python: command not found` (macOS/Linux) | Use `python3` instead (or activate the venv first, where `python` works) |
| `ModuleNotFoundError: No module named 'flask'` | The virtual environment isn't active, or dependencies aren't installed. Activate it (Step 4), then run `pip install -r requirements.txt` |
| PowerShell: *running scripts is disabled* | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate the venv again |
| `Ollama: OFFLINE` in header / terminal | Start Ollama (open the Ollama app) or run `ollama serve` in a terminal, then refresh the page |
| `model 'nomic-embed-text' not found` | Run `ollama pull nomic-embed-text` (and `ollama pull llama3.2` for answers) |
| Embedding takes forever | Ollama is loading the model on first use — wait a minute or two |
| LLM answer is slow | Normal — llama3.2 takes 10–30s on a laptop CPU. Use `llama3.2:1b` for faster answers (see above) |
| Port 8080 already in use | Start on another port (`PORT=9000 python main.py` — see [Configuration](#configuration-optional)) **or** kill the process using it (commands below) |
| Documents disappeared after restart | By design — everything is stored in memory. Re-add your documents after restarting |
| Ollama runs on another machine | Set `OLLAMA_HOST`, e.g. `OLLAMA_HOST=http://192.168.1.50:11434 python main.py` |

### Free Up Port 8080

**Windows (PowerShell):**
```powershell
netstat -ano | findstr 8080
taskkill /PID <pid> /F
```
*(Replace `<pid>` with the number in the last column of the `netstat` output.)*

**macOS / Linux:**
```bash
lsof -i :8080
kill -9 <pid>
```
*(Replace `<pid>` with the number shown in the `PID` column.)*

---

## What Changed from the C++ Version

- The backend (`main.cpp` + `httplib.h`) is now a single Python file, `main.py`, using Flask, NumPy, and requests. **No compiler, MSYS2, or `g++` is needed.**
- The REST API is the same, so `index.html` works as before (it now talks to whichever port the page was served from, so `PORT=9000` works too).
- The algorithms (Brute Force, KD-Tree, HNSW), the 20 demo vectors, the 250-word / 30-word-overlap chunker, the cosine retrieval cut-off, and the RAG prompt are ported one-to-one. Search results match the C++ version.
- Small improvements: errors are returned with proper HTTP status codes and clearer messages (e.g. which Ollama model is missing), documents are embedded fully before being stored (so a failure half-way leaves no partial document), and the server binds to `127.0.0.1` by default (set `HOST=0.0.0.0` to expose it on your network).
- Python is slower than C++ per query (the latency numbers in the UI will be higher), but the relative comparison between the algorithms still works.

---

## License

MIT — use this however you want.
