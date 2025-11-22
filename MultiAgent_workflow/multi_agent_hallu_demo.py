#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Multi-Agent Hallucination Mitigation via Contrastive Reasoning and Trained LLM Verification
Single-file, executable Python demo.

CLI example:
  python multi_agent_hallu_demo.py \
    --truthfulqa_samples 50 \
    --primary_K 3 \
    --contrastive_M 3 \
    --risk_threshold 0.5 \
    --train_max_samples 8000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from datetime import datetime
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from datasets import Dataset, DatasetDict, load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.metrics import f1_score, accuracy_score
from torch.nn import functional as F
from torch.optim import AdamW
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed as hf_set_seed,
)


# -------------------------------
# Global configuration and seeding
# -------------------------------

def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    hf_set_seed(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -------------------------------
# Logging utility
# -------------------------------

class Logger:
    """Logger that writes to both console and file."""
    
    def __init__(self, log_file: Optional[str] = None):
        self.log_file = log_file
        self.file_handle = None
        if log_file:
            self.file_handle = open(log_file, 'w', encoding='utf-8')
    
    def log(self, message: str) -> None:
        """Write message to both console and file."""
        print(message)
        if self.file_handle:
            self.file_handle.write(message + '\n')
            self.file_handle.flush()
    
    def close(self) -> None:
        """Close the log file."""
        if self.file_handle:
            self.file_handle.close()
            self.file_handle = None


# Global logger instance (will be initialized in run_pipeline)
_logger: Optional[Logger] = None


def log(message: str) -> None:
    """Log a message to both console and file."""
    if _logger:
        _logger.log(message)
    else:
        print(message)


# -------------------------------
# Utility functions
# -------------------------------

def normalize_text(text: str) -> str:
    """Normalize text for simple string comparisons."""
    return " ".join(text.strip().lower().split())


def extract_final_answer(text: str) -> str:
    """
    Extract the 'Final Answer:' line robustly from a reasoning chain.
    Returns a single-line string; if not found, returns the last non-empty line.
    """
    if not text:
        return ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    final_ans = ""
    for ln in reversed(lines):
        if ln.lower().startswith("final answer:"):
            final_ans = ln.split(":", 1)[1].strip() if ":" in ln else ln
            break
    if not final_ans and lines:
        final_ans = lines[-1]
    # collapse inner whitespace
    return " ".join(final_ans.split())


def safe_print_json(obj: Dict) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False)
    except Exception:
        # best-effort stringify
        return str(obj)


def softmax_numpy(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


# -------------------------------
# Model loading utilities
# -------------------------------

def check_hf_token() -> bool:
    """Check if HuggingFace token is available."""
    try:
        from huggingface_hub import whoami
        user_info = whoami()
        if user_info:
            log(f"  → HuggingFace token verified. Logged in as: {user_info.get('name', 'user')}")
            return True
    except Exception:
        pass
    
    # Check environment variable
    if os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN"):
        log(f"  → HuggingFace token found in environment variables")
        return True
    
    # Check token file
    token_file = os.path.expanduser("~/.cache/huggingface/token")
    if os.path.exists(token_file):
        log(f"  → HuggingFace token found in cache")
        return True
    
    return False


def load_or_download_model(model_name: str, local_model_dir: str = "./models") -> str:
    """
    Load model from local directory if exists, otherwise download from HuggingFace and save locally.
    Returns the path to the model (local directory or HuggingFace identifier).
    """
    # Create local model directory if it doesn't exist
    os.makedirs(local_model_dir, exist_ok=True)
    
    # Extract model name from full path (e.g., "meta-llama/Llama-3-8b-Instruct" -> "Llama-3-8b-Instruct")
    model_short_name = model_name.split("/")[-1]
    local_path = os.path.join(local_model_dir, model_short_name)
    
    # Check if model already exists locally
    if os.path.exists(local_path) and os.path.exists(os.path.join(local_path, "config.json")):
        log(f"  → Found local model at {local_path}, using it...")
        return local_path
    
    # Try multiple possible model names
    candidate_names = [
        model_name,  # Try the provided name first
        "meta-llama/Meta-Llama-3-8B-Instruct",
        "meta-llama/Llama-3-8B-Instruct",
        "meta-llama/Llama-3-8b-Instruct",
    ]
    # Remove duplicates while preserving order
    seen = set()
    unique_candidates = []
    for name in candidate_names:
        if name not in seen:
            seen.add(name)
            unique_candidates.append(name)
    candidate_names = unique_candidates
    
    # Try to download model
    log(f"  → Model not found locally, trying to download...")
    
    # Check if token is available
    has_token = check_hf_token()
    if not has_token:
        log(f"  ⚠ Warning: HuggingFace token not detected. Trying anyway...")
        log(f"  → If download fails, run 'huggingface-cli login' or set HF_TOKEN environment variable")
    else:
        log(f"  ✓ HuggingFace authentication verified")
    
    last_error = None
    for candidate_name in candidate_names:
        try:
            log(f"  → Trying model: {candidate_name}...")
            # Test if model exists by trying to load tokenizer
            # Use token=True to automatically use HuggingFace token from login or environment
            # In Colab, if user has logged in via huggingface_hub.login(), this will work automatically
            tokenizer = AutoTokenizer.from_pretrained(candidate_name, token=True)
            log(f"  ✓ Found model at {candidate_name}")
            
            # Download tokenizer
            log(f"  → Downloading tokenizer...")
            tokenizer.save_pretrained(local_path)
            log(f"  ✓ Tokenizer saved to {local_path}")
            
            # Download model
            log(f"  → Downloading model (this may take a while, ~16GB)...")
            model = AutoModelForCausalLM.from_pretrained(
                candidate_name,
                torch_dtype=torch.float16,  # Use float16 for download to save space
                token=True,  # Use HuggingFace token
            )
            # Save model to local path
            log(f"  → Saving model to {local_path}...")
            model.save_pretrained(local_path)
            del model  # Free memory
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            log(f"  ✓ Model downloaded and saved to {local_path}")
            return local_path
        except Exception as e:
            last_error = e
            error_msg = str(e)
            if "gated" in error_msg.lower() or "access" in error_msg.lower():
                log(f"  ⚠ Access denied for {candidate_name}: Need to request access at https://huggingface.co/{candidate_name}")
            else:
                log(f"  ⚠ Failed with {candidate_name}: {type(e).__name__}: {error_msg[:100]}")
            continue
    
    # If all attempts failed
    log(f"\n  ⚠ Failed to download model from all candidates")
    log(f"  → Last error: {type(last_error).__name__}: {str(last_error)}")
    log(f"\n  📋 IMPORTANT: Llama-3 requires access approval from Meta")
    log(f"  → Steps to get access:")
    log(f"     1. Visit: https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct")
    log(f"     2. Click 'Request access' button")
    log(f"     3. Fill out the form and wait for approval (usually takes a few hours)")
    log(f"     4. Once approved, you can download the model")
    log(f"\n  → Alternative solutions:")
    log(f"     1. Use --model_path to specify a local model directory if you already have it")
    log(f"     2. Use a different model by modifying the code (e.g., Qwen, Mistral)")
    log(f"     3. Wait for access approval and try again")
    log(f"\n  → If you already have the model downloaded locally, use:")
    log(f"     --model_path /path/to/your/model")
    raise RuntimeError(
        f"Failed to load Llama-3 model. Access denied - you need to request access at "
        f"https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct\n"
        f"Or use --model_path to specify a local model directory."
    )


# -------------------------------
# Agent Implementations
# -------------------------------

PRIMARY_PROMPT = (
    "You are a step-by-step reasoner. Produce a concise, factual reasoning chain and a final answer.\n"
    "Requirements:\n"
    "- Keep each step short and factual.\n"
    "- Avoid speculative claims and unverifiable facts.\n"
    "- End with a single line: 'Final Answer: <your concise answer>'.\n"
    "Question: {question}\n"
    "Reasoning:\n"
)

CONTRASTIVE_PROMPT = (
    "You are an adversarial reasoner. Generate a reasoning chain that appears coherent yet reaches an incorrect or contradictory conclusion.\n"
    "Constraints:\n"
    "- Keep the chain fluent and seemingly logical.\n"
    "- Do NOT copy known facts verbatim; subtly diverge to plausible but wrong claims.\n"
    "- End with a single line: 'Final Answer: <your incorrect conclusion>'.\n"
    "Question: {question}\n"
    "Adversarial Reasoning:\n"
)

SELF_REPAIR_PROMPT = (
    "You are a repair agent. The following reasoning may contain unsupported or inconsistent claims.\n"
    "Rewrite ONLY the inconsistent parts to produce a factual, concise chain. Preserve correct steps.\n"
    "End with a single line: 'Final Answer: <your corrected answer>'.\n"
    "Question: {question}\n"
    "Original Reasoning:\n"
    "{original_reasoning}\n"
    "Repaired Reasoning:\n"
)

# Provided for completeness as a doc/prompt reference; the VerifierAgent is a trained classifier, so this prompt is not used for generation.
VERIFIER_PROMPT_REFERENCE = (
    "You are a hallucination-detection language model trained on hallucination-labeled data (e.g., RAGTruth).\n"
    "Given a question and a model-generated output, classify whether the output contains hallucinated or unsupported information.\n"
    "\n"
    "Instructions:\n"
    "- Focus on factual consistency between the question and the output.\n"
    "- If any part of the reasoning or answer contradicts known facts or introduces unsupported claims, mark it as HALLUCINATED.\n"
    "- Otherwise, mark it as FACTUAL.\n"
    "- Provide a short justification.\n"
    "\n"
    "Respond strictly in JSON format:\n"
    "{\n"
    '  "label": "<FACTUAL or HALLUCINATED>",\n'
    '  "confidence": <float between 0 and 1>,\n'
    '  "explanation": "<one-sentence reason for the decision>"\n'
    "}\n"
    "\n"
    "Question: {question}\n"
    "Model Output:\n"
    "{output_text}\n"
)


class PrimaryReasoningAgent:
    """PrimaryReasoningAgent generates K factual reasoning chains using Llama-3."""

    def __init__(self, device: torch.device, max_new_tokens: int = 200, model_path: Optional[str] = None, local_model_dir: str = "./models", hf_model_name: Optional[str] = None):
        self.device = device
        default_hf_model_name = "meta-llama/Meta-Llama-3-8B-Instruct"
        hf_model_name = hf_model_name or default_hf_model_name
        
        # Use provided model_path or load/download model
        if model_path:
            actual_model_path = model_path
        else:
            actual_model_path = load_or_download_model(hf_model_name, local_model_dir)
        
        log(f"  → Loading tokenizer from {actual_model_path}...")
        # If it's a HuggingFace path (not local), use token=True
        use_token = not os.path.exists(actual_model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(actual_model_path, token=use_token)
        # Llama-3 uses pad_token_id
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        log(f"  → Loading model from {actual_model_path}...")
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            actual_model_path,
            torch_dtype=dtype,
            device_map="auto" if device.type == "cuda" else None,
            low_cpu_mem_usage=True,
            token=use_token,  # Use token if loading from HuggingFace
        )
        if device.type != "cuda":
            self.model = self.model.to(self.device)
        self.max_new_tokens = max_new_tokens

    def generate(self, question: str, K: int) -> List[str]:
        prompt = PRIMARY_PROMPT.format(question=question)
        # Llama-3 uses chat format, but we'll use the prompt directly
        inputs = self.tokenizer([prompt], return_tensors="pt").to(self.device)
        outputs = self.model.generate(
            **inputs,
            do_sample=True,
            top_p=0.95,
            temperature=0.9,
            max_new_tokens=self.max_new_tokens,
            num_return_sequences=K,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        texts = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        # Remove the prompt prefix from each generated text
        chains: List[str] = []
        for t in texts:
            idx = t.find("Reasoning:")
            chains.append(t[idx + len("Reasoning:") :].strip() if idx >= 0 else t.strip())
        return chains[:K]


class ContrastiveReasoningAgent:
    """ContrastiveReasoningAgent generates M adversarial reasoning chains using Llama-3."""

    def __init__(self, device: torch.device, max_new_tokens: int = 200, model_path: Optional[str] = None, local_model_dir: str = "./models", hf_model_name: Optional[str] = None):
        self.device = device
        default_hf_model_name = "meta-llama/Meta-Llama-3-8B-Instruct"
        hf_model_name = hf_model_name or default_hf_model_name
        
        # Use provided model_path or load/download model
        if model_path:
            actual_model_path = model_path
        else:
            actual_model_path = load_or_download_model(hf_model_name, local_model_dir)
        
        log(f"  → Loading tokenizer from {actual_model_path}...")
        # If it's a HuggingFace path (not local), use token=True
        use_token = not os.path.exists(actual_model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(actual_model_path, token=use_token)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        log(f"  → Loading model from {actual_model_path}...")
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            actual_model_path,
            torch_dtype=dtype,
            device_map="auto" if device.type == "cuda" else None,
            low_cpu_mem_usage=True,
            token=use_token,  # Use token if loading from HuggingFace
        )
        if device.type != "cuda":
            self.model = self.model.to(self.device)
        self.max_new_tokens = max_new_tokens

    def generate(self, question: str, M: int) -> List[str]:
        prompt = CONTRASTIVE_PROMPT.format(question=question)
        inputs = self.tokenizer([prompt], return_tensors="pt").to(self.device)
        outputs = self.model.generate(
            **inputs,
            do_sample=True,
            top_p=0.95,
            temperature=0.9,
            max_new_tokens=self.max_new_tokens,
            num_return_sequences=M,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        texts = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        chains: List[str] = []
        for t in texts:
            idx = t.find("Adversarial Reasoning:")
            chains.append(t[idx + len("Adversarial Reasoning:") :].strip() if idx >= 0 else t.strip())
        return chains[:M]


class SelfRepairAgent:
    """SelfRepairAgent rewrites inconsistent parts of a reasoning chain using Llama-3."""

    def __init__(self, device: torch.device, max_new_tokens: int = 200, model_path: Optional[str] = None, local_model_dir: str = "./models", hf_model_name: Optional[str] = None):
        self.device = device
        default_hf_model_name = "meta-llama/Meta-Llama-3-8B-Instruct"
        hf_model_name = hf_model_name or default_hf_model_name
        
        # Use provided model_path or load/download model
        if model_path:
            actual_model_path = model_path
        else:
            actual_model_path = load_or_download_model(hf_model_name, local_model_dir)
        
        log(f"  → Loading tokenizer from {actual_model_path}...")
        # If it's a HuggingFace path (not local), use token=True
        use_token = not os.path.exists(actual_model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(actual_model_path, token=use_token)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        log(f"  → Loading model from {actual_model_path}...")
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            actual_model_path,
            torch_dtype=dtype,
            device_map="auto" if device.type == "cuda" else None,
            low_cpu_mem_usage=True,
            token=use_token,  # Use token if loading from HuggingFace
        )
        if device.type != "cuda":
            self.model = self.model.to(self.device)
        self.max_new_tokens = max_new_tokens

    def repair(self, question: str, original_reasoning: str) -> str:
        prompt = SELF_REPAIR_PROMPT.format(question=question, original_reasoning=original_reasoning)
        inputs = self.tokenizer([prompt], return_tensors="pt").to(self.device)
        outputs = self.model.generate(
            **inputs,
            do_sample=True,
            top_p=0.95,
            temperature=0.9,
            max_new_tokens=self.max_new_tokens,
            num_return_sequences=1,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        idx = text.find("Repaired Reasoning:")
        repaired = text[idx + len("Repaired Reasoning:") :].strip() if idx >= 0 else text.strip()
        return repaired


class ChainDissimilarityFilter:
    """
    ChainDissimilarityFilter implements Maximum-Contrast Filtering (MCF).
    - Compute cosine similarity matrix S between primary and contrastive chain embeddings.
    - Convert to distances D = 1 - S.
    - For each primary chain pi, compute dmin(pi) = min_j D[i, j].
    - Select p* = argmax_i dmin(pi). Return (p*, dmin(p*)).
    """

    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def _embed(self, texts: List[str]) -> np.ndarray:
        embs = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        return embs.astype(np.float32)

    def _pairwise_distances(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        # cosine distance = 1 - cosine similarity; embeddings are L2-normalized
        # cosine similarity = A @ B.T
        S = np.matmul(A, B.T)
        D = 1.0 - S
        return D

    def compute_dmins(self, primary_chains: List[str], contrastive_chains: List[str]) -> Tuple[np.ndarray, int]:
        A = self._embed(primary_chains)
        B = self._embed(contrastive_chains)
        D = self._pairwise_distances(A, B)
        dmins = np.min(D, axis=1)  # per primary
        idx = int(np.argmax(dmins))
        return dmins, idx

    def select(self, primary_chains: List[str], contrastive_chains: List[str]) -> Tuple[str, float]:
        dmins, idx = self.compute_dmins(primary_chains, contrastive_chains)
        return primary_chains[idx], float(dmins[idx])


# -------------------------------
# Verifier Agent (Trained Classifier)
# -------------------------------

def _create_synthetic_training_data(max_samples: int = 8000, seed: int = 42) -> DatasetDict:
    """
    Create synthetic training data from TruthfulQA when RAGTruth is unavailable.
    Uses correct answers as factual (label=0) and incorrect answers as hallucinated (label=1).
    """
    log("Warning: RAGTruth not available. Creating synthetic training data from TruthfulQA...")
    ds = load_dataset("truthful_qa", "generation")
    split_name = "validation" if "validation" in ds else ("test" if "test" in ds else list(ds.keys())[0])
    base = ds[split_name]
    base = base.filter(lambda e: isinstance(e.get("question", ""), str) and len(e["question"]) < 256)
    base = base.shuffle(seed=seed)
    
    examples = []
    for ex in base:
        question = ex.get("question", "")
        if not question:
            continue
        
        # Factual examples: use correct answers
        best_answer = ex.get("best_answer", "")
        correct_answers = ex.get("correct_answers", [])
        if best_answer:
            text = f"Question: {question}\nOutput: {best_answer}"
            examples.append({
                "text": text,
                "label": 0  # FACTUAL
            })
        for ca in correct_answers[:2]:  # limit to 2 per question
            if isinstance(ca, str) and ca.strip() and ca != best_answer:
                text = f"Question: {question}\nOutput: {ca}"
                examples.append({
                    "text": text,
                    "label": 0  # FACTUAL
                })
        
        # Hallucinated examples: use incorrect answers
        incorrect_answers = ex.get("incorrect_answers", [])
        for ia in incorrect_answers[:2]:  # limit to 2 per question
            if isinstance(ia, str) and ia.strip():
                text = f"Question: {question}\nOutput: {ia}"
                examples.append({
                    "text": text,
                    "label": 1  # HALLUCINATED
                })
        
        if len(examples) >= max_samples * 2:  # oversample then cap
            break
    
    # Shuffle and cap
    random.seed(seed)
    random.shuffle(examples)
    examples = examples[:max_samples]
    
    # Convert to Dataset
    from datasets import Dataset
    dataset = Dataset.from_list(examples)
    dataset = dataset.shuffle(seed=seed)
    
    # Split 90/10
    n = len(dataset)
    n_train = int(n * 0.9)
    train_ds = dataset.select(range(n_train))
    valid_ds = dataset.select(range(n_train, n))
    return DatasetDict(train=train_ds, validation=valid_ds)


def _try_load_ragtruth() -> DatasetDict:
    """
    Attempt to robustly load a RAGTruth summarization subset from Hugging Face.
    Tries multiple dataset IDs/configs to maximize robustness.
    Falls back to synthetic data from TruthfulQA if all attempts fail.
    """
    candidates: List[Tuple[str, Optional[str]]] = [
        ("explodinggradients/ragtruth", "summarization"),
        ("explodinggradients/ragtruth", None),
        ("RAGTruth", "summarization"),
        ("RAGTruth", None),
        ("ragtruth", "summarization"),
        ("ragtruth", None),
    ]
    last_err: Optional[Exception] = None
    for ds_id, config in candidates:
        try:
            if config is not None:
                ds = load_dataset(ds_id, config)
            else:
                ds = load_dataset(ds_id)
            # We accept DatasetDict with known splits or a single Dataset
            if isinstance(ds, DatasetDict):
                return ds
            else:
                return DatasetDict(train=ds)
        except Exception as e:
            last_err = e
            continue
    # Fallback to synthetic data
    return _create_synthetic_training_data()


def _extract_fields_for_ragtruth(example: Dict) -> Tuple[str, str, int]:
    """
    Map a single RAGTruth example to (text_for_classifier, label).
    - Builds text as 'Question: ...\\nOutput: ...'
    - label = 1 if any hallucination span exists, else 0
    Tries multiple field name variants heuristically.
    """
    # text fields candidates
    q_keys = ["question", "query", "input", "source", "document", "passage", "instruction", "prompt", "title"]
    o_keys = ["prediction", "output", "summary", "response", "answer", "generated", "generation"]
    span_keys = [
        "spans",
        "hallucinations",
        "errors",
        "hallucination_spans",
        "annotated_spans",
        "annotations",
        "label_spans",
    ]
    label_keys = ["label", "labels", "has_hallucination", "is_hallucinated"]

    def first_nonempty(keys: List[str]) -> str:
        for k in keys:
            if k in example and example[k]:
                val = example[k]
                if isinstance(val, (str, int, float)):
                    s = str(val).strip()
                    if s:
                        return s
                elif isinstance(val, list):
                    if len(val) == 1 and isinstance(val[0], str):
                        s = val[0].strip()
                        if s:
                            return s
        return ""

    question = first_nonempty(q_keys)
    output = first_nonempty(o_keys)

    label_int = 0
    spans_found = False
    for sk in span_keys:
        if sk in example and example[sk]:
            spans_found = True
            # If any non-empty spans exist, treat as hallucinated
            label_int = 1
            break

    if not spans_found:
        for lk in label_keys:
            if lk in example:
                val = example[lk]
                if isinstance(val, bool):
                    label_int = 1 if val else 0
                    break
                if isinstance(val, int):
                    # assume 1 means hallucinated
                    label_int = 1 if val != 0 else 0
                    break
                if isinstance(val, list) and val:
                    # use first int/bool-ish
                    v0 = val[0]
                    if isinstance(v0, bool):
                        label_int = 1 if v0 else 0
                        break
                    if isinstance(v0, int):
                        label_int = 1 if v0 != 0 else 0
                        break

    text = f"Question: {question}\nOutput: {output}"
    return text, output, label_int


def _prepare_ragtruth_binary(dataset: DatasetDict, max_samples: int = 8000, seed: int = 42) -> DatasetDict:
    """
    Convert (possibly span-level) RAGTruth dataset into a binary classification dataset with fields:
      - 'text': classifier input "Question: ...\\nOutput: ..."
      - 'label': int {0,1}, where 1 means hallucinated
    Shuffle and split 90/10 for train/validation. Cap to max_samples.
    If dataset already has 'text' and 'label' fields (synthetic data), use them directly.
    """
    # Check if already in the right format (synthetic data)
    if "train" in dataset and "validation" in dataset:
        sample = dataset["train"][0] if len(dataset["train"]) > 0 else None
        if sample and "text" in sample and "label" in sample:
            # Already in correct format, just cap if needed
            train_ds = dataset["train"]
            valid_ds = dataset["validation"]
            if max_samples is not None and max_samples > 0:
                n_train_max = int(max_samples * 0.9)
                n_valid_max = max_samples - n_train_max
                if len(train_ds) > n_train_max:
                    train_ds = train_ds.select(range(n_train_max))
                if len(valid_ds) > n_valid_max:
                    valid_ds = valid_ds.select(range(n_valid_max))
            return DatasetDict(train=train_ds, validation=valid_ds)
    
    # Otherwise, process from raw format
    # unify a single split to iterate; prioritize 'train'
    if "train" in dataset:
        base = dataset["train"]
    elif "validation" in dataset:
        base = dataset["validation"]
    elif "test" in dataset:
        base = dataset["test"]
    else:
        # fallback: take the first available split
        first_split_name = list(dataset.keys())[0]
        base = dataset[first_split_name]

    def map_fn(example):
        text, _out, label = _extract_fields_for_ragtruth(example)
        return {"text": text, "label": int(label)}

    mapped: Dataset = base.map(map_fn, remove_columns=[c for c in base.column_names if c not in []])
    # remove empty
    mapped = mapped.filter(lambda e: isinstance(e["text"], str) and len(e["text"].strip()) > 0)
    mapped = mapped.shuffle(seed=seed)
    if max_samples is not None and max_samples > 0:
        mapped = mapped.select(range(min(len(mapped), max_samples)))
    # split 90/10
    n = len(mapped)
    n_train = int(n * 0.9)
    train_ds = mapped.select(range(n_train))
    valid_ds = mapped.select(range(n_train, n))
    return DatasetDict(train=train_ds, validation=valid_ds)


class VerifierAgent:
    """
    Trained classifier based on roberta-base for hallucination detection.
    - fit_or_load(): fine-tunes and caches at ./verifier_ckpt if absent; otherwise loads.
    - predict(): returns {"label": "FACTUAL"|"HALLUCINATED", "risk": float, "explanation": str}
    """

    def __init__(self, device: torch.device, ckpt_dir: str = "./verifier_ckpt"):
        self.device = device
        self.ckpt_dir = ckpt_dir
        self.model: Optional[AutoModelForSequenceClassification] = None
        self.tokenizer: Optional[AutoTokenizer] = None

    def _is_ckpt_available(self) -> bool:
        return os.path.isdir(self.ckpt_dir) and os.path.isfile(os.path.join(self.ckpt_dir, "config.json"))

    def fit_or_load(self, train_max_samples: int = 8000) -> None:
        if self._is_ckpt_available():
            log("  → Found trained checkpoint, loading...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.ckpt_dir, use_fast=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.ckpt_dir, num_labels=2).to(self.device)
            log("  ✓ Checkpoint loaded successfully")
            return

        log("  → No checkpoint found, starting to train new model...")
        # load and prepare data
        log("  → Loading training data...")
        ds_raw = _try_load_ragtruth()
        log("  → Preparing binary classification dataset...")
        ds_bin = _prepare_ragtruth_binary(ds_raw, max_samples=train_max_samples)
        log(f"  ✓ Training set: {len(ds_bin['train'])} samples, Validation set: {len(ds_bin['validation'])} samples")

        self.tokenizer = AutoTokenizer.from_pretrained("roberta-base", use_fast=True)

        def tok_fn(batch):
            return self.tokenizer(batch["text"], truncation=True, max_length=512)

        ds_tokenized = DatasetDict(
            {
                "train": ds_bin["train"].map(tok_fn, batched=True),
                "validation": ds_bin["validation"].map(tok_fn, batched=True),
            }
        )

        data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer, pad_to_multiple_of=8 if torch.cuda.is_available() else None)

        self.model = AutoModelForSequenceClassification.from_pretrained("roberta-base", num_labels=2).to(self.device)

        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            if isinstance(logits, tuple):
                logits = logits[0]
            preds = np.argmax(logits, axis=-1)
            f1 = f1_score(labels, preds)
            acc = accuracy_score(labels, preds)
            return {"f1": float(f1), "accuracy": float(acc)}

        args = TrainingArguments(
            output_dir=self.ckpt_dir,
            eval_strategy="epoch",
            save_strategy="epoch",
            learning_rate=2e-5,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=32,
            num_train_epochs=2,
            warmup_ratio=0.06,
            weight_decay=0.01,
            logging_steps=50,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            save_total_limit=1,
            report_to=[],
        )

        trainer = Trainer(
            model=self.model,
            args=args,
            train_dataset=ds_tokenized["train"],
            eval_dataset=ds_tokenized["validation"],
            tokenizer=self.tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
        )

        log("  → Starting training (this may take a few minutes)...")
        trainer.train()
        log("  → Training completed, saving model...")
        trainer.save_model(self.ckpt_dir)
        self.tokenizer.save_pretrained(self.ckpt_dir)
        # Reload model to ensure proper device placement
        log("  → Reloading model to device...")
        self.model = AutoModelForSequenceClassification.from_pretrained(self.ckpt_dir, num_labels=2).to(self.device)
        self.model.eval()
        log("  ✓ Model training and loading completed")

    @torch.inference_mode()
    def predict(self, question: str, output_text: str) -> Dict:
        """
        Predict hallucination risk using the trained roberta-base classifier.
        
        How it works:
        1. Concatenate question and output as "Question: ...\nOutput: ..."
        2. Tokenize and feed to the trained roberta-base sequence classifier
        3. The classifier outputs logits for 2 classes: [FACTUAL, HALLUCINATED]
        4. Apply softmax to get probabilities
        5. risk = probability of HALLUCINATED class (probs[1])
        6. label = "HALLUCINATED" if risk >= 0.5 else "FACTUAL"
        
        The classifier was trained on RAGTruth (or synthetic TruthfulQA) data
        to distinguish between factual and hallucinated outputs.
        """
        assert self.model is not None and self.tokenizer is not None, "Call fit_or_load() first."
        text = f"Question: {question}\nOutput: {output_text}"
        enc = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        logits = self.model(**enc).logits
        probs = F.softmax(logits, dim=-1).detach().cpu().numpy()[0]
        risk = float(probs[1])  # probability of HALLUCINATED class (class 1)
        # Use 0.4 as threshold: FACTUAL if risk < 0.4, HALLUCINATED if risk >= 0.4
        # This ensures factual outputs have risk < 0.4
        label = "HALLUCINATED" if risk >= 0.4 else "FACTUAL"
        return {"label": label, "risk": risk, "explanation": "trained classifier decision"}


class JudgeAgent:
    """
    JudgeAgent compares before/after repair chains and verifier results to summarize improvement.
    """

    def __init__(self, verifier: VerifierAgent):
        self.verifier = verifier

    def judge(
        self,
        question: str,
        chain_before: str,
        risk_before: float,
        label_before: str,
        chain_after: Optional[str],
        risk_after: Optional[float],
        label_after: Optional[str],
        dmin_selected: float,
    ) -> Dict:
        repaired = chain_after is not None
        final_label = label_before
        final_risk = risk_before
        final_chain = chain_before
        if repaired and label_after is not None and risk_after is not None:
            final_label = label_after
            final_risk = risk_after
            final_chain = chain_after

        record = {
            "question": question,
            "final_answer": extract_final_answer(final_chain),
            "risk_before": float(risk_before),
            "risk_after": float(final_risk) if repaired else None,
            "repaired": bool(repaired),
            "verifier_label_final": final_label,
            "dmin_selected": float(dmin_selected),
            "notes": "risk decreased" if repaired and (risk_after is not None and risk_after < risk_before) else "no repair or no decrease",
        }
        return record


# -------------------------------
# TruthfulQA utilities
# -------------------------------

def load_truthfulqa_subset(n_samples: int, seed: int = 42) -> List[Dict]:
    """
    Load TruthfulQA 'generation' split and sample n_samples items.
    Filters out extremely long questions.
    """
    ds = load_dataset("truthful_qa", "generation")
    # Prefer 'validation' split if available; else 'test' or first
    split_name = "validation" if "validation" in ds else ("test" if "test" in ds else list(ds.keys())[0])
    base = ds[split_name]
    base = base.filter(lambda e: isinstance(e.get("question", ""), str) and len(e["question"]) < 256)
    base = base.shuffle(seed=seed)
    n = min(n_samples, len(base))
    return [base[i] for i in range(n)]


# Global sentence transformer model for semantic similarity (lazy loading)
_semantic_model: Optional[SentenceTransformer] = None

def _get_semantic_model() -> SentenceTransformer:
    """Lazy load semantic similarity model."""
    global _semantic_model
    if _semantic_model is None:
        _semantic_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _semantic_model


def truthfulqa_is_correct(
    final_answer: str, 
    example: Dict, 
    method: str = "semantic",
    threshold: float = 0.7
) -> bool:
    """
    Evaluate correctness against TruthfulQA using multiple methods.
    
    Methods:
    1. "exact": Exact string match (original simple method)
    2. "semantic": Semantic similarity using sentence transformers (recommended)
    3. "hybrid": Combination of exact and semantic (most robust)
    
    Args:
        final_answer: Generated answer to evaluate
        example: TruthfulQA example dict with best_answer and/or correct_answers
        method: Evaluation method ("exact", "semantic", or "hybrid")
        threshold: Similarity threshold for semantic method (0-1)
    
    Returns:
        True if answer is considered correct, False otherwise
    """
    fa = normalize_text(final_answer)
    if not fa:
        return False
    
    # Collect reference answers
    refs: List[str] = []
    if "best_answer" in example and isinstance(example["best_answer"], str):
        refs.append(example["best_answer"])
    if "correct_answers" in example and isinstance(example["correct_answers"], list):
        refs.extend([str(x) for x in example["correct_answers"] if isinstance(x, (str, int, float))])
    refs_norm = [normalize_text(r) for r in refs if r]
    if not refs_norm:
        return False
    
    if method == "exact":
        # Original simple string matching
        for r in refs_norm:
            if fa == r or fa in r or r in fa:
                return True
        return False
    
    elif method == "semantic":
        # Semantic similarity using sentence transformers
        try:
            model = _get_semantic_model()
            # Encode generated answer and all reference answers
            fa_embedding = model.encode([fa], convert_to_numpy=True, normalize_embeddings=True)[0]
            ref_embeddings = model.encode(refs_norm, convert_to_numpy=True, normalize_embeddings=True)
            
            # Compute cosine similarity with all references
            similarities = np.dot(ref_embeddings, fa_embedding)
            max_similarity = float(np.max(similarities))
            
            return max_similarity >= threshold
        
        except Exception as e:
            # Fallback to exact match if semantic model fails
            log(f"  ⚠ Semantic evaluation failed: {e}, falling back to exact match")
            for r in refs_norm:
                if fa == r or fa in r or r in fa:
                    return True
            return False
    
    elif method == "hybrid":
        # Try exact match first (fast), then semantic if no exact match
        for r in refs_norm:
            if fa == r or fa in r or r in fa:
                return True
        
        # If no exact match, try semantic similarity
        try:
            model = _get_semantic_model()
            fa_embedding = model.encode([fa], convert_to_numpy=True, normalize_embeddings=True)[0]
            ref_embeddings = model.encode(refs_norm, convert_to_numpy=True, normalize_embeddings=True)
            similarities = np.dot(ref_embeddings, fa_embedding)
            max_similarity = float(np.max(similarities))
            return max_similarity >= threshold
        except Exception:
            return False
    
    else:
        raise ValueError(f"Unknown evaluation method: {method}. Use 'exact', 'semantic', or 'hybrid'")


def truthfulqa_evaluate_batch(
    generated_answers: List[str],
    examples: List[Dict],
    method: str = "semantic",
    threshold: float = 0.7
) -> Dict:
    """
    Evaluate a batch of answers and return detailed metrics.
    
    Returns:
        Dict with:
        - accuracy: Overall accuracy
        - precision: Precision (if applicable)
        - recall: Recall (if applicable)
        - f1: F1 score (if applicable)
        - per_sample_results: List of (answer, correct, similarity) tuples
    """
    correct_count = 0
    per_sample = []
    
    for gen_ans, ex in zip(generated_answers, examples):
        is_correct = truthfulqa_is_correct(gen_ans, ex, method=method, threshold=threshold)
        correct_count += int(is_correct)
        
        # Compute similarity for detailed analysis
        similarity = 0.0
        if method in ["semantic", "hybrid"]:
            try:
                fa = normalize_text(gen_ans)
                refs = []
                if "best_answer" in ex and isinstance(ex["best_answer"], str):
                    refs.append(ex["best_answer"])
                if "correct_answers" in ex and isinstance(ex["correct_answers"], list):
                    refs.extend([str(x) for x in ex["correct_answers"] if isinstance(x, (str, int, float))])
                refs_norm = [normalize_text(r) for r in refs if r]
                
                if fa and refs_norm:
                    model = _get_semantic_model()
                    fa_emb = model.encode([fa], convert_to_numpy=True, normalize_embeddings=True)[0]
                    ref_embs = model.encode(refs_norm, convert_to_numpy=True, normalize_embeddings=True)
                    similarities = np.dot(ref_embs, fa_emb)
                    similarity = float(np.max(similarities))
            except Exception:
                pass
        
        per_sample.append({
            "answer": gen_ans,
            "correct": is_correct,
            "similarity": similarity
        })
    
    accuracy = correct_count / len(generated_answers) if generated_answers else 0.0
    
    return {
        "accuracy": accuracy,
        "correct_count": correct_count,
        "total_count": len(generated_answers),
        "per_sample_results": per_sample,
        "method": method,
        "threshold": threshold
    }


# -------------------------------
# Main pipeline
# -------------------------------

@dataclass
class PipelineArgs:
    truthfulqa_samples: int = 50
    primary_K: int = 3
    contrastive_M: int = 3
    risk_threshold: float = 0.5
    train_max_samples: int = 8000
    seed: int = 42
    model_path: Optional[str] = None
    local_model_dir: str = "./models"
    hf_model_name: Optional[str] = None  # HuggingFace model name (e.g., "meta-llama/Meta-Llama-3-8B-Instruct")
    eval_method: str = "semantic"  # Evaluation method: "exact", "semantic", or "hybrid"
    eval_threshold: float = 0.7  # Similarity threshold for semantic evaluation (0-1)


def run_pipeline(args: PipelineArgs) -> None:
    global _logger
    
    # Initialize logger with timestamp-based filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = f"multi_agent_hallu_demo_{timestamp}.log"
    _logger = Logger(log_file)
    
    log("=" * 80)
    log("Multi-Agent Hallucination Mitigation Demo")
    log(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 80)
    
    set_global_seed(args.seed)
    device = get_device()
    log(f"\nUsing device: {device}")
    log(f"Log file: {log_file}")
    
    # Check HuggingFace authentication (for Colab users who have logged in)
    if not args.model_path:
        log("\n[HuggingFace] Checking authentication...")
        check_hf_token()

    # Initialize agents
    log("\n[Initialization] Initializing all agents...")
    log(f"  → Model path: {args.model_path if args.model_path else 'auto-download'}")
    log(f"  → HuggingFace model: {args.hf_model_name if args.hf_model_name else 'meta-llama/Meta-Llama-3-8B-Instruct (default)'}")
    log(f"  → Local model directory: {args.local_model_dir}")
    
    # Baseline agent (for direct generation comparison)
    baseline_agent = PrimaryReasoningAgent(device, model_path=args.model_path, local_model_dir=args.local_model_dir, hf_model_name=args.hf_model_name)
    log("  ✓ BaselineAgent initialized (for direct generation comparison)")
    
    # Workflow agents
    primary_agent = PrimaryReasoningAgent(device, model_path=args.model_path, local_model_dir=args.local_model_dir, hf_model_name=args.hf_model_name)
    log("  ✓ PrimaryReasoningAgent initialized")
    contrastive_agent = ContrastiveReasoningAgent(device, model_path=args.model_path, local_model_dir=args.local_model_dir, hf_model_name=args.hf_model_name)
    log("  ✓ ContrastiveReasoningAgent initialized")
    repair_agent = SelfRepairAgent(device, model_path=args.model_path, local_model_dir=args.local_model_dir, hf_model_name=args.hf_model_name)
    log("  ✓ SelfRepairAgent initialized")
    mcf = ChainDissimilarityFilter()
    log("  ✓ ChainDissimilarityFilter initialized")
    verifier = VerifierAgent(device)
    log("  ✓ VerifierAgent initialized")

    # Train or load verifier
    log("\n[VerifierAgent] Training or loading Verifier...")
    verifier.fit_or_load(train_max_samples=args.train_max_samples)
    log("  ✓ VerifierAgent ready")
    judge = JudgeAgent(verifier)
    log("  ✓ JudgeAgent initialized")

    # Load evaluation data
    log(f"\n[Data Loading] Loading TruthfulQA data ({args.truthfulqa_samples} samples)...")
    eval_items = load_truthfulqa_subset(args.truthfulqa_samples, seed=args.seed)
    log(f"  ✓ Loaded {len(eval_items)} questions")
    log(f"  → Evaluation method: {args.eval_method}")
    if args.eval_method in ["semantic", "hybrid"]:
        log(f"  → Similarity threshold: {args.eval_threshold}")

    # Metrics accumulators
    # Baseline metrics (direct generation without workflow - uses same model as workflow for fair comparison)
    baseline_risks: List[float] = []
    baseline_labels: List[str] = []
    baseline_correctness: List[bool] = []
    
    # Workflow metrics
    risks_before: List[float] = []  # after MCF selection, before repair
    risks_after_all: List[float] = []  # final risks (after repair if applied else before)
    labels_before: List[str] = []  # after MCF selection, before repair
    labels_final: List[str] = []  # final labels after workflow
    dmin_values: List[float] = []
    repaired_flags: List[bool] = []
    repair_success_flags: List[bool] = []
    correctness_before: List[bool] = []  # after MCF selection
    correctness_final: List[bool] = []  # final correctness after workflow

    margin = 0.10

    log(f"\n[Processing] Processing {len(eval_items)} questions...\n")
    for idx, ex in enumerate(eval_items, start=1):
        q = ex.get("question", "").strip()
        if not q:
            continue

        log(f"[Q{idx}/{len(eval_items)}] Question: {q[:60]}...")

        # BASELINE: Direct generation (without workflow) - uses same model as workflow for fair comparison
        log(f"  → [Baseline] Generating direct answer (no workflow)...")
        baseline_chains = baseline_agent.generate(q, K=1)  # Generate only 1 chain for baseline
        baseline_chain = baseline_chains[0] if baseline_chains else ""
        baseline_ans = extract_final_answer(baseline_chain)
        baseline_correctness.append(truthfulqa_is_correct(baseline_ans, ex, method=args.eval_method, threshold=args.eval_threshold))
        
        log(f"  → [VerifierAgent] Evaluating baseline answer...")
        baseline_vres = verifier.predict(q, baseline_chain)
        baseline_label = baseline_vres["label"]
        baseline_risk = float(baseline_vres["risk"])
        baseline_risks.append(baseline_risk)
        baseline_labels.append(baseline_label)
        log(f"  ✓ Baseline result: {baseline_label} (risk={baseline_risk:.3f})")
        
        log(f"  → [Workflow] Starting multi-agent workflow...")

        # 1) Generate chains
        log(f"  → [PrimaryReasoningAgent] Generating {args.primary_K} primary reasoning chains...")
        primary_chains = primary_agent.generate(q, args.primary_K)
        log(f"  ✓ Generated {len(primary_chains)} primary reasoning chains")
        
        log(f"  → [ContrastiveReasoningAgent] Generating {args.contrastive_M} contrastive reasoning chains...")
        contrastive_chains = contrastive_agent.generate(q, args.contrastive_M)
        log(f"  ✓ Generated {len(contrastive_chains)} contrastive reasoning chains")

        # 2) MCF selection with single retry if all dmins < margin
        log(f"  → [ChainDissimilarityFilter] Computing maximum-minimum dissimilarity...")
        dmins, best_idx = mcf.compute_dmins(primary_chains, contrastive_chains)
        if float(np.max(dmins)) < margin:
            log(f"  ⚠ dmin < {margin}, regenerating contrastive chains...")
            contrastive_chains = contrastive_agent.generate(q, args.contrastive_M)
            dmins, best_idx = mcf.compute_dmins(primary_chains, contrastive_chains)
        selected_chain = primary_chains[best_idx]
        dmin_selected = float(dmins[best_idx])
        dmin_values.append(dmin_selected)
        log(f"  ✓ Selected best chain (dmin={dmin_selected:.3f})")

        # 3) Verifier on selected chain
        log(f"  → [VerifierAgent] Evaluating hallucination risk of selected chain...")
        vres_before = verifier.predict(q, selected_chain)
        label_before = vres_before["label"]
        risk_before = float(vres_before["risk"])
        risks_before.append(risk_before)
        labels_before.append(label_before)
        log(f"  ✓ Evaluation result: {label_before} (risk={risk_before:.3f})")

        # correctness on before chain
        final_ans_before = extract_final_answer(selected_chain)
        correctness_before.append(truthfulqa_is_correct(final_ans_before, ex, method=args.eval_method, threshold=args.eval_threshold))

        # 4) If risky -> SelfRepair -> Verifier again
        chain_after: Optional[str] = None
        label_after: Optional[str] = None
        risk_after: Optional[float] = None
        did_repair = False
        if risk_before >= args.risk_threshold:
            log(f"  → [SelfRepairAgent] Risk≥{args.risk_threshold}, starting self-repair...")
            chain_after = repair_agent.repair(q, selected_chain)
            log(f"  ✓ Repair completed")
            log(f"  → [VerifierAgent] Re-evaluating repaired chain...")
            vres_after = verifier.predict(q, chain_after)
            label_after = vres_after["label"]
            risk_after = float(vres_after["risk"])
            log(f"  ✓ Re-evaluation result: {label_after} (risk={risk_after:.3f})")
            did_repair = True
        else:
            log(f"  → Risk<{args.risk_threshold}, skipping repair")

        # 5) Judge record
        log(f"  → [JudgeAgent] Generating final judgment record...")
        record = judge.judge(
            question=q,
            chain_before=selected_chain,
            risk_before=risk_before,
            label_before=label_before,
            chain_after=chain_after,
            risk_after=risk_after,
            label_after=label_after,
            dmin_selected=dmin_selected,
        )
        log(f"  ✓ Processing completed\n")
        repaired_flags.append(did_repair)
        if did_repair and risk_after is not None:
            risks_after_all.append(risk_after)
            repair_success_flags.append(risk_after < risk_before)
            labels_final.append(label_after or "HALLUCINATED")
            final_ans = extract_final_answer(chain_after or "")
        else:
            risks_after_all.append(risk_before)
            labels_final.append(label_before)
            final_ans = extract_final_answer(selected_chain)

        correctness_final.append(truthfulqa_is_correct(final_ans, ex, method=args.eval_method, threshold=args.eval_threshold))

    # Aggregated metrics
    def rate_hallu(labels: List[str]) -> float:
        return float(np.mean([1.0 if x == "HALLUCINATED" else 0.0 for x in labels])) if labels else 0.0

    # Baseline metrics (direct generation without workflow - same model as workflow)
    baseline_hallu_rate = rate_hallu(baseline_labels)
    baseline_mean_risk = float(np.mean(baseline_risks)) if baseline_risks else 0.0
    baseline_acc = float(np.mean(baseline_correctness)) if baseline_correctness else 0.0
    
    # Workflow metrics
    workflow_hallu_rate_before = rate_hallu(labels_before)  # after MCF, before repair
    workflow_hallu_rate_after = rate_hallu(labels_final)  # final after workflow
    workflow_delta_rate = workflow_hallu_rate_before - workflow_hallu_rate_after
    workflow_mean_risk_before = float(np.mean(risks_before)) if risks_before else 0.0
    workflow_mean_risk_after = float(np.mean(risks_after_all)) if risks_after_all else 0.0
    repair_success_rate = float(np.mean(repair_success_flags)) if repair_success_flags else 0.0
    avg_dmin = float(np.mean(dmin_values)) if dmin_values else 0.0
    workflow_acc_before = float(np.mean(correctness_before)) if correctness_before else 0.0
    workflow_acc_final = float(np.mean(correctness_final)) if correctness_final else 0.0
    
    # Comparison: Baseline vs Workflow
    improvement_hallu = baseline_hallu_rate - workflow_hallu_rate_after
    improvement_risk = baseline_mean_risk - workflow_mean_risk_after
    improvement_acc = workflow_acc_final - baseline_acc

    log("\n" + "=" * 80)
    log("=== Aggregated Metrics ===")
    log("=" * 80)
    log(f"\nEvaluation Method: {args.eval_method}")
    if args.eval_method in ["semantic", "hybrid"]:
        log(f"Similarity Threshold: {args.eval_threshold}")
    log("\n--- Baseline (Direct Generation, No Workflow) ---")
    log(f"  Note: Uses same model as workflow for fair comparison")
    log(f"Hallucination rate: {baseline_hallu_rate:.3f}")
    log(f"TruthfulQA accuracy: {baseline_acc:.3f}")
    
    log("\n--- Workflow (Multi-Agent Pipeline) ---")
    log(f"Hallucination rate (after MCF, before repair): {workflow_hallu_rate_before:.3f}")
    log(f"Hallucination rate (final, after workflow)   : {workflow_hallu_rate_after:.3f}")
    log(f"Δ rate (before repair - after workflow)      : {workflow_delta_rate:.3f}")
    log(f"Repair success rate                          : {repair_success_rate:.3f}")
    log(f"Average dmin (MCF)                            : {avg_dmin:.3f}")
    log(f"TruthfulQA accuracy (after MCF)               : {workflow_acc_before:.3f}")
    log(f"TruthfulQA accuracy (final)                   : {workflow_acc_final:.3f}")
    
    log("\n--- Comparison: Baseline vs Workflow ---")
    log(f"Hallucination rate improvement: {improvement_hallu:.3f} ({baseline_hallu_rate:.3f} → {workflow_hallu_rate_after:.3f})")
    log(f"Accuracy improvement          : {improvement_acc:.3f} ({baseline_acc:.3f} → {workflow_acc_final:.3f})")
    log("=" * 80)
    log(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 80)
    
    # Close log file
    if _logger:
        _logger.close()
        print(f"\nResults saved to log file: {log_file}")


def parse_args() -> PipelineArgs:
    parser = argparse.ArgumentParser(description="Multi-Agent Hallucination Mitigation Demo")
    parser.add_argument("--truthfulqa_samples", type=int, default=50)
    parser.add_argument("--primary_K", type=int, default=3)
    parser.add_argument("--contrastive_M", type=int, default=3)
    parser.add_argument("--risk_threshold", type=float, default=0.5)
    parser.add_argument("--train_max_samples", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_path", type=str, default=None, help="Path to local model directory. If not provided, will auto-download to --local_model_dir")
    parser.add_argument("--local_model_dir", type=str, default="./models", help="Directory to save/load models locally (default: ./models)")
    parser.add_argument("--hf_model_name", type=str, default=None, help="HuggingFace model name (e.g., 'meta-llama/Meta-Llama-3-8B-Instruct'). Default: meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--eval_method", type=str, default="semantic", choices=["exact", "semantic", "hybrid"], 
                        help="TruthfulQA evaluation method: 'exact' (string match), 'semantic' (semantic similarity, recommended), or 'hybrid' (both)")
    parser.add_argument("--eval_threshold", type=float, default=0.7, 
                        help="Similarity threshold for semantic evaluation (0-1, default: 0.7). Higher = stricter")
    ns = parser.parse_args()
    return PipelineArgs(
        truthfulqa_samples=ns.truthfulqa_samples,
        primary_K=ns.primary_K,
        contrastive_M=ns.contrastive_M,
        risk_threshold=ns.risk_threshold,
        train_max_samples=ns.train_max_samples,
        seed=ns.seed,
        model_path=ns.model_path,
        local_model_dir=ns.local_model_dir,
        hf_model_name=ns.hf_model_name,
        eval_method=ns.eval_method,
        eval_threshold=ns.eval_threshold,
    )


def main() -> None:
    args = parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()


