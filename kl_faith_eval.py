"""
kl_faith_eval.py
----------------
Shared utilities for KV cache faithfulness evaluation.

Provides task definitions, prompt templates, sequence-length limits, the naive
truncation helper, and checkpoint I/O used by kl_faith_eval_ystar.py,
kl_faith_eval_instruct.py, and gt_eval_compression.py.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional

import torch

# ---------------------------------------------------------------------------
# Task / data definitions
# ---------------------------------------------------------------------------

ENGLISH_TASKS = [
    "narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa",
    "musique", "gov_report", "qmsum", "multi_news", "trec", "triviaqa",
    "samsum", "passage_count", "passage_retrieval_en", "lcc", "repobench-p",
]

DATASET2PROMPT = {
    "narrativeqa": (
        "You are given a story, which can be either a novel or a movie script, and a question. "
        "Answer the question as concisely as you can, using a single phrase if possible. "
        "Do not provide any explanation.\n\n"
        "Story: {context}\n\n"
        "Now, answer the question based on the story as concisely as you can, using a single phrase if possible. "
        "Do not provide any explanation.\n\n"
        "Question: {input}\n\nAnswer:"
    ),
    "qasper": (
        "You are given a scientific article and a question. Answer the question as concisely as you can, "
        "using a single phrase or sentence if possible. If the question cannot be answered based on the "
        "information in the article, write \"unanswerable\". If the question is a yes/no question, answer "
        "\"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\n"
        "Article: {context}\n\n"
        "Answer the question based on the above article as concisely as you can, using a single phrase or "
        "sentence if possible. If the question cannot be answered based on the information in the article, "
        "write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or "
        "\"unanswerable\". Do not provide any explanation.\n\n"
        "Question: {input}\n\nAnswer:"
    ),
    "multifieldqa_en": (
        "Read the following text and answer briefly.\n\n{context}\n\n"
        "Now, answer the following question based on the above text, only give me the answer and "
        "do not output any other words.\n\nQuestion: {input}\nAnswer:"
    ),
    "hotpotqa": (
        "Answer the question based on the given passages. Only give me the answer and do not output "
        "any other words.\n\nThe following are given passages.\n{context}\n\n"
        "Answer the question based on the given passages. Only give me the answer and do not output "
        "any other words.\n\nQuestion: {input}\nAnswer:"
    ),
    "2wikimqa": (
        "Answer the question based on the given passages. Only give me the answer and do not output "
        "any other words.\n\nThe following are given passages.\n{context}\n\n"
        "Answer the question based on the given passages. Only give me the answer and do not output "
        "any other words.\n\nQuestion: {input}\nAnswer:"
    ),
    "musique": (
        "Answer the question based on the given passages. Only give me the answer and do not output "
        "any other words.\n\nThe following are given passages.\n{context}\n\n"
        "Answer the question based on the given passages. Only give me the answer and do not output "
        "any other words.\n\nQuestion: {input}\nAnswer:"
    ),
    "gov_report": (
        "You are given a report by a government agency. Write a one-page summary of the report.\n\n"
        "Report:\n{context}\n\nNow, write a one-page summary of the report.\n\nSummary:"
    ),
    "qmsum": (
        "You are given a meeting transcript and a query containing a question or instruction. "
        "Answer the query in one or more sentences.\n\n"
        "Transcript:\n{context}\n\n"
        "Now, answer the query based on the above meeting transcript in one or more sentences.\n\n"
        "Query: {input}\nAnswer:"
    ),
    "multi_news": (
        "You are given several news passages. Write a one-page summary of all news.\n\n"
        "News:\n{context}\n\nNow, write a one-page summary of all the news.\n\nSummary: "
        "The following is a summary of the above news articles:"
    ),
    "trec": (
        "Please determine the type of the question below. "
        "Here are some examples of questions.\n\n{context}\n{input}"
    ),
    "triviaqa": (
        "Answer the question based on the given passage. Only give me the answer and do not output "
        "any other words. The following are some examples.\n\n{context}\n\n{input}"
    ),
    "samsum": (
        "Summarize the dialogue into a few short sentences. "
        "The following are some examples.\n\n{context}\n\n{input}"
    ),
    "passage_count": (
        "There are some paragraphs below sourced from Wikipedia. Some of them may be duplicates. "
        "Please carefully read these paragraphs and determine how many unique paragraphs there are "
        "after removing duplicates. In other words, how many non-repeating paragraphs are there in total?\n\n"
        "{context}\n\n"
        "Please enter the final count of unique paragraphs after removing duplicates. "
        "The output format should only contain the number, such as 1, 2, 3, and so on.\n\n"
        "The final answer is: "
    ),
    "passage_retrieval_en": (
        "Here are 30 paragraphs from Wikipedia, along with an abstract. "
        "Please determine which paragraph the abstract is from.\n\n{context}\n\n"
        "The following is an abstract.\n\n{input}\n\n"
        "Please enter the number of the paragraph that the abstract is from. "
        "The answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\nThe answer is: "
    ),
    "lcc":         ("Please complete the code given below.\n{context}Next line of code:\n"),
    "repobench-p": ("Please complete the code given below.\n{context}{input}Next line of code:\n"),
}

DATASET2MAXLEN = {
    "narrativeqa": 128, "qasper": 128, "multifieldqa_en": 64, "hotpotqa": 32,
    "2wikimqa": 32, "musique": 32, "gov_report": 512, "qmsum": 512,
    "multi_news": 512, "trec": 64, "triviaqa": 32, "samsum": 128,
    "passage_count": 32, "passage_retrieval_en": 32, "lcc": 64, "repobench-p": 64,
}

YSTAR_STOP_TOKENS: Dict[str, list] = {
    "narrativeqa":          [198, 271],
    "qasper":               [198, 271],
    "multifieldqa_en":      [198, 271],
    "hotpotqa":             [198, 271],
    "2wikimqa":             [198, 271],
    "musique":              [198, 271],
    "trec":                 [198, 271],
    "triviaqa":             [198, 271],
    "passage_count":        [198, 271],
    "passage_retrieval_en": [198, 271],
    "lcc":                  [198, 271],
    "repobench-p":          [198, 271],
    # gov_report, qmsum, multi_news, samsum: no stop tokens
}

DEFAULT_MAX_SEQ_COMP = 4096
DEFAULT_MAX_SEQ_FULL = 7168

TASK_MAX_SEQ_COMP: Dict[str, int] = {}
TASK_MAX_SEQ_FULL: Dict[str, int] = {
    "narrativeqa": 5120,
    "gov_report":  6144,
    "qmsum":       6144,
    "multi_news":  6144,
}

LOW_SIGNAL_THRESHOLD = 10.0

# ---------------------------------------------------------------------------
# Method configs (prompt-construction only; None = no KV patching)
# ---------------------------------------------------------------------------

METHOD_CONFIGS: Dict[str, None] = {
    "naive_65pct": None,
    "naive_50pct": None,
    "naive_35pct": None,
    "full":        None,
}

DEFAULT_METHODS = list(METHOD_CONFIGS)

# ---------------------------------------------------------------------------
# Naive truncation
# ---------------------------------------------------------------------------

def naive_truncate(input_ids: torch.Tensor, fraction: float = 0.65,
                   head_frac: float = 0.10) -> torch.Tensor:
    """Truncate to `fraction` of length with a head/tail split."""
    T = input_ids.shape[1]
    budget = max(1, int(T * fraction))
    head_n = max(0, int(budget * head_frac))
    tail_n = budget - head_n
    head = input_ids[:, :head_n]
    tail = input_ids[:, -tail_n:] if tail_n > 0 else input_ids[:, :0]
    return torch.cat([head, tail], dim=1)

# ---------------------------------------------------------------------------
# Checkpoint and formatting helpers
# ---------------------------------------------------------------------------

def load_ckpt(path: Path) -> dict:
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


def save_ckpt(data: dict, path: Path):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f)
    tmp.replace(path)


def fmt_duration(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s   = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def fmt_eta(done: int, total: int, elapsed: float) -> str:
    if done == 0:
        return "eta=?"
    rate  = done / elapsed
    left  = (total - done) / rate
    return f"eta={fmt_duration(left)}"
