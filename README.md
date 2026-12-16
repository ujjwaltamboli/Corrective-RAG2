# 🧠 Corrective RAG (CRAG) — Modular Pipeline & Benchmarking Suite

A production-oriented implementation and empirical evaluation of **Corrective Retrieval-Augmented Generation (CRAG)**—based on Yan et al. (2024), *"Corrective Retrieval Augmented Generation"* ([arXiv:2401.15884](https://arxiv.org/abs/2401.15884))—built with **LangGraph**, **FAISS**, **FastEmbed**, **Groq**, **Ollama**, **Cross-Encoders**, and **Tavily / DuckDuckGo**.

Unlike standard RAG pipelines that blindly pass noisy retrieved chunks to a generator, this system grades every retrieved chunk, dynamically routes between internal knowledge and live web search (`CORRECT` / `AMBIGUOUS` / `INCORRECT`), and performs **sentence-level knowledge refinement** (`decompose-then-recompose`) prior to grounded synthesis.

---

## 🏗️ CRAG Inference Architecture

<p align="center">
  <img src="assets/crag_architecture.png" alt="Corrective RAG (CRAG) Inference Architecture" width="88%">
</p>

*Figure: CRAG inference workflow illustrating the Retrieval Evaluator, three-way action routing (`Correct`, `Ambiguous`, `Incorrect`), decompose-filter-recompose Knowledge Refinement, and web search fallback (adapted from Yan et al., 2024, arXiv:2401.15884).*

### Two Interchangeable Backends
1. **Cloud Tiered LangGraph Pipeline (`src/crag_groq.py`):** Uses `openai/gpt-oss-20b` for concurrent Pydantic-validated chunk grading, query rewriting, and sentence filtering, while reserving `openai/gpt-oss-120b` for final answer generation—balancing cost, latency, and synthesis quality.
2. **100% Local Hybrid Pipeline (`src/crag_hybrid_local.py`):** Replaces LLM-as-a-judge calls with a local `cross-encoder/ms-marco-MiniLM-L-6-v2` scorer, TOC/header-aware sentence filtering, DuckDuckGo fallback, and local `llama3.1:8b` via Ollama.

---

## 📊 Empirical Benchmark Results

### 1. Domain PDF Evaluation (40 Questions — 718-Page ML Textbook, 1,716 Chunks)
Evaluated manually across 40 technical ML questions comparing Standard RAG against five CRAG lower/upper threshold configurations (`L` / `U`):

| System | Lower (`L`) | Upper (`U`) | Correct / Reviewed | Accuracy (%) | Δ vs. Standard RAG | Avg PDF Chunks Used | Web Fallback (%) | Avg Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard RAG (Baseline)** | — | — | 35 / 40 | 87.50% | — | 4.00 | 0.0% | 6.63 |
| `CRAG_L0.2_U0.6` | 0.2 | 0.6 | 37 / 40 | 92.50% | +5.00 pp | 2.90 | 12.5% | 8.03 |
| `CRAG_L0.3_U0.7` | 0.3 | 0.7 | 37 / 40 | 92.50% | +5.00 pp | 2.17 | 20.0% | 8.21 |
| **`CRAG_L0.3_U0.8`** | **0.3** | **0.8** | **38 / 40** | **95.00%** | **+7.50 pp** | **2.17** | **20.0%** | **6.63** |
| **`CRAG_L0.4_U0.7`** | **0.4** | **0.7** | **38 / 40** | **95.00%** | **+7.50 pp** | **2.17** | **20.0%** | **8.36** |
| `CRAG_L0.4_U0.8` | 0.4 | 0.8 | 37 / 40 | 92.50% | +5.00 pp | 2.17 | 20.0% | 8.10 |

> **Takeaway:** CRAG boosted domain QA accuracy from **87.5% to 95.0%** while cutting the average number of internal chunks passed to the generator nearly in half (**4.00 → 2.17**).

---

### 2. PopQA Retrieval-Perturbation Benchmark (100 Samples, 40% Injected Noise)
Simulated retrieval failure by replacing 40% of passages with unrelated distractors (`llama3.1:8b` + `ms-marco-MiniLM-L-6-v2`):

| Pipeline | Evaluated Samples | Perturbed (Noisy) | Accuracy (%) | Net Gain | Action Distribution (C / I / A) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Standard RAG** | 100 | 41 | 59.00% | — | — |
| **CRAG (Paper Thresholds)** | 100 | 41 | **77.00%** | **+18.00%** | 48 / 41 / 11 |

---

### 3. Action-Branch Ablation Study (PopQA, 40% Noise)

| Configuration | Accuracy (%) | Δ vs. Full CRAG | Action Distribution (C / I / A) |
| :--- | :---: | :---: | :---: |
| **Full CRAG** | **77.00%** | — | 49 / 40 / 11 |
| `w/o Correct` (merged into Ambiguous) | 76.00% | -1.00% | 0 / 40 / 60 |
| `w/o Incorrect` (merged into Ambiguous) | 75.00% | -2.00% | 49 / 0 / 51 |
| `w/o Ambiguous` (single midpoint threshold) | 75.00% | -2.00% | 56 / 44 / 0 |

---

### 4. Threshold Sensitivity Sweep (PopQA, 40% Noise)

| Configuration | Upper (`α`) | Lower (`β`) | Accuracy (%) | Δ vs. Paper Baseline | Action Distribution (C / I / A) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Paper Baseline (PopQA) | 0.59 | -0.99 | 75.00% | Base | 49 / 40 / 11 |
| High Precision (Strict) | 0.85 | -0.99 | 76.00% | +1.0% | 22 / 40 / 38 |
| **Low Precision (Permissive)** | **0.30** | **-0.99** | **81.00%** | **+6.0%** | **52 / 40 / 8** |
| Aggressive Discard | 0.59 | -0.50 | 74.00% | -1.0% | 49 / 44 / 7 |
| Binary Split (No Ambiguous) | -0.20 | -0.20 | 75.00% | +0.0% | 56 / 44 / 0 |

---

## 📁 Repository Structure

```text
Corrective-RAG/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── app.py                              # Interactive Streamlit UI (Cloud & Local backends)
├── assets/
│   └── crag_architecture.png           # CRAG inference diagram (Yan et al., 2024)
├── documents/                          # Place source PDFs here (e.g., ML Book.pdf)
├── src/
│   ├── __init__.py
│   ├── vectorstore.py                  # Batched PDF ingestion & persistent FAISS disk cache
│   ├── crag_groq.py                    # LangGraph CRAG (gpt-oss-20b/120b + Tavily)
│   └── crag_hybrid_local.py            # Local CRAG (Cross-Encoder + Ollama + DuckDuckGo)
└── eval/
    ├── eval_pdf_benchmark.py           # 40-question PDF scoring, threshold sweep & summary
    └── eval_popqa_benchmark.py         # PopQA noise robustness, ablation & threshold sweep
```

---

## 🚀 Quickstart (Windows PowerShell)

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   python -m pip install -r requirements.txt
   ```

3. **Configure API keys (for the Cloud Groq + Tavily pipeline):**
   ```powershell
   copy .env.example .env
   # Add GROQ_API_KEY and TAVILY_API_KEY to .env
   ```

4. **Place your source PDF in `./documents/ML Book.pdf` and run:**
   ```powershell
   # Option A: Interactive Streamlit UI
   streamlit run app.py

   # Option B: Cloud Groq LangGraph CLI
   python -m src.crag_groq --question "What is the difference between an estimator and a transformer in Scikit-Learn?"

   # Option C: 100% Local Cross-Encoder + Ollama CLI (requires `ollama pull llama3.1:8b`)
   python -m src.crag_hybrid_local --question "What are the main categories of Machine Learning systems?"

   # Option D: Reproduce PopQA Benchmarks
   python -m eval.eval_popqa_benchmark --mode compare --samples 100 --noise 0.40
   python -m eval.eval_popqa_benchmark --mode ablation --samples 100 --noise 0.40
   python -m eval.eval_popqa_benchmark --mode sweep --samples 100 --noise 0.40
   ```

---

## 📚 Citation

If you reference the CRAG methodology or architecture diagram in this repository, please cite the original paper:

```bibtex
@article{yan2024corrective,
  title={Corrective Retrieval Augmented Generation},
  author={Yan, Shi-Qi and Gu, Jia-Chen and Zhu, Yun and Ling, Zhen-Hua},
  journal={arXiv preprint arXiv:2401.15884},
  year={2024}
}
```
