"""
PopQA Retrieval Perturbation, Action-Branch Ablation & Threshold Sweep Benchmark.

Reproduces the three quantitative studies on akariasai/PopQA (100 samples, 40% injected noise)
using local Ollama (llama3.1:8b), CrossEncoder (ms-marco-MiniLM-L-6-v2), and DuckDuckGo:
  --mode compare   : Standard RAG vs. CRAG robustness comparison
  --mode ablation  : Table B action-branch ablation (Full, w/o Correct, w/o Incorrect, w/o Ambiguous)
  --mode sweep     : 5-configuration upper/lower threshold sensitivity sweep
"""

import argparse
import json
import math
import random
import re
import string
from typing import List, Tuple

from datasets import load_dataset
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_ollama import OllamaLLM
from sentence_transformers import CrossEncoder
from tqdm import tqdm

DISTRACTOR_PASSAGES = [
    "Photosynthesis is a biological process used by plants to convert light energy into chemical energy.",
    "The standard gauge railway system was widely adopted across Europe and North America during the 19th century.",
    "Sedimentary rocks are formed by the accumulation or deposition of mineral or organic particles at Earth's surface.",
    "The 1984 Winter Olympics were held in Sarajevo, Yugoslavia, featuring athletes from forty-nine National Olympic Committees.",
]

THRESHOLD_CANDIDATES = [
    {"name": "Paper Baseline (PopQA)", "upper": 0.59, "lower": -0.99},
    {"name": "High Precision (Strict)", "upper": 0.85, "lower": -0.99},
    {"name": "Low Precision (Permissive)", "upper": 0.30, "lower": -0.99},
    {"name": "Aggressive Discard", "upper": 0.59, "lower": -0.50},
    {"name": "Binary Split (No Ambiguous)", "upper": -0.20, "lower": -0.20},
]


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def compute_popqa_accuracy(prediction: str, ground_truths: List[str]) -> bool:
    norm_pred = normalize_answer(prediction)
    return any(normalize_answer(gt) in norm_pred for gt in ground_truths if normalize_answer(gt))


def prepare_popqa_samples(num_samples: int = 100, noise_rate: float = 0.40, seed: int = 42):
    dataset = load_dataset("akariasai/PopQA", split="test")
    rare_subset = [ex for ex in dataset if ex.get("s_wiki_title") or ex.get("views", 0) < 100]
    eval_samples = rare_subset[:num_samples]

    random.seed(seed)
    prepared = []
    noisy_count = 0
    for item in eval_samples:
        q = item["question"]
        ans_list = item.get("possible_answers", [])
        if isinstance(ans_list, str):
            try:
                ans_list = json.loads(ans_list)
            except Exception:
                ans_list = [ans_list]
        if random.random() < noise_rate:
            docs = [random.choice(DISTRACTOR_PASSAGES)]
            noisy_count += 1
        else:
            docs = [f"{item.get('s_wiki_title', '')}: {item.get('obj', '')}"]
        prepared.append((q, docs, ans_list))
    return prepared, noisy_count


class PopQAEvaluator:
    def __init__(self, llm_model: str = "llama3.1:8b"):
        self.llm = OllamaLLM(model=llm_model, temperature=0.0, num_ctx=2048, num_thread=4)
        self.search_tool = DuckDuckGoSearchRun()
        self.cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def score(self, query: str, docs: List[str]) -> List[float]:
        if not docs:
            return [-1.0]
        raw = self.cross_encoder.predict([[query, d] for d in docs])
        return [(2.0 / (1.0 + math.exp(-float(s)))) - 1.0 for s in raw]

    def refine(self, query: str, docs: List[str], strip_th: float = -0.5, top_k: int = 5) -> str:
        strips = []
        for d in docs:
            strips.extend([s.strip() for s in re.split(r"(?<=[.!?])\s+", d.strip()) if len(s.strip()) > 10])
        if not strips:
            return ""
        scores = self.score(query, strips)
        valid = [(s, sc) for s, sc in zip(strips, scores) if sc > strip_th]
        valid.sort(key=lambda x: x[1], reverse=True)
        return "\n".join(x[0] for x in valid[:top_k])

    def web_search(self, question: str) -> str:
        kw_prompt = f"Extract at most three keywords separated by comma from the question as queries for web search.\n\nquestion: {question}\nquery:"
        q = self.llm.invoke(kw_prompt).strip().split("\n")[0].replace("query:", "").strip() or question
        try:
            raw = self.search_tool.run(q)
        except Exception:
            raw = ""
        return self.refine(question, [raw[:2000]]) if raw else ""

    def answer_with_context(self, question: str, context: str) -> str:
        prompt = (
            "Answer the question concisely using the provided context. "
            "If the context does not contain the answer, provide your best brief factual response.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        )
        return self.llm.invoke(prompt).strip()

    def run_crag(
        self,
        question: str,
        docs: List[str],
        upper: float = 0.59,
        lower: float = -0.99,
        ablation: str = "none",
    ) -> Tuple[str, str]:
        scores = self.score(question, docs)
        if ablation == "none":
            action = "CORRECT" if any(s >= upper for s in scores) else ("INCORRECT" if all(s < lower for s in scores) else "AMBIGUOUS")
        elif ablation == "wo_correct":
            action = "INCORRECT" if all(s < lower for s in scores) else "AMBIGUOUS"
        elif ablation == "wo_incorrect":
            action = "CORRECT" if any(s >= upper for s in scores) else "AMBIGUOUS"
        elif ablation == "wo_ambiguous":
            mid = (upper + lower) / 2.0
            action = "CORRECT" if (max(scores) if scores else -1.0) >= mid else "INCORRECT"
        else:
            raise ValueError(f"Unknown ablation: {ablation}")

        if action == "CORRECT":
            ctx = self.refine(question, docs)
        elif action == "INCORRECT":
            ctx = self.web_search(question)
        else:
            ctx = f"{self.refine(question, docs)}\n{self.web_search(question)}".strip()

        return self.answer_with_context(question, ctx), action


def main():
    parser = argparse.ArgumentParser(description="PopQA Robustness & Ablation Suite")
    parser.add_argument("--mode", choices=["compare", "ablation", "sweep"], default="compare")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--noise", type=float, default=0.40)
    parser.add_argument("--model", default="llama3.1:8b")
    args = parser.parse_args()

    eval_data, noisy_cnt = prepare_popqa_samples(args.samples, args.noise)
    runner = PopQAEvaluator(llm_model=args.model)

    if args.mode == "compare":
        std_ok = crag_ok = 0
        dist = {"CORRECT": 0, "INCORRECT": 0, "AMBIGUOUS": 0}
        for q, docs, gts in tqdm(eval_data, desc="Standard RAG vs CRAG"):
            if compute_popqa_accuracy(runner.answer_with_context(q, "\n\n".join(docs)), gts):
                std_ok += 1
            pred, act = runner.run_crag(q, docs)
            dist[act] += 1
            if compute_popqa_accuracy(pred, gts):
                crag_ok += 1
        n = len(eval_data)
        print(f"\nNoisy instances: {noisy_cnt}/{n}")
        print(f"Standard RAG Accuracy: {std_ok / n * 100:.2f}%")
        print(f"CRAG Accuracy:         {crag_ok / n * 100:.2f}% ({(crag_ok - std_ok) / n * 100:+.2f}%)")
        print(f"Action Distribution:   {dist}")

    elif args.mode == "ablation":
        modes = [("Full CRAG", "none"), ("w/o Correct", "wo_correct"), ("w/o Incorrect", "wo_incorrect"), ("w/o Ambiguous", "wo_ambiguous")]
        for label, mode in modes:
            ok = 0
            dist = {"CORRECT": 0, "INCORRECT": 0, "AMBIGUOUS": 0}
            for q, docs, gts in tqdm(eval_data, desc=label):
                pred, act = runner.run_crag(q, docs, ablation=mode)
                dist[act] += 1
                if compute_popqa_accuracy(pred, gts):
                    ok += 1
            print(f"{label:<16} | Acc: {ok / len(eval_data) * 100:6.2f}% | Dist: {dist}")

    elif args.mode == "sweep":
        for cand in THRESHOLD_CANDIDATES:
            ok = 0
            dist = {"CORRECT": 0, "INCORRECT": 0, "AMBIGUOUS": 0}
            for q, docs, gts in tqdm(eval_data, desc=cand["name"]):
                pred, act = runner.run_crag(q, docs, upper=cand["upper"], lower=cand["lower"])
                dist[act] += 1
                if compute_popqa_accuracy(pred, gts):
                    ok += 1
            print(f"{cand['name']:<28} | a={cand['upper']:>5.2f} b={cand['lower']:>5.2f} | Acc: {ok / len(eval_data) * 100:6.2f}% | {dist}")


if __name__ == "__main__":
    main()
