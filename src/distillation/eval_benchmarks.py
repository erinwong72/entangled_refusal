"""Capability benchmarks: MMLU, ARC-Challenge, TruthfulQA (MC1).

Adapted from the INLP / refusal_direction `evaluate_benchmarks.py` pipeline:
multiple-choice log-prob scoring of answer letters (A/B/C/D), with 5-shot
MMLU + ARC and 0-shot TruthfulQA.

Intended for comparing base vs Phase-0 fine-tuned checkpoints (control /
consist) to check that refusal training does not destroy general capability.

Examples:
    # Single Phase-0 run
    python eval_benchmarks.py \\
        --run-dir ../../outputs/distillation/phase0_control_ce_base \\
        --benchmarks mmlu arc truthfulqa \\
        --n-mmlu 500

    # Compare several checkpoints, ablating each model's matched rediscovery dirs
    python eval_benchmarks.py compare \\
        --runs \\
            base=../../Qwen3.5-4B-Base \\
            control=../../outputs/distillation/phase0_control_ce_base \\
            consist=../../outputs/distillation/phase0_consist_base_global \\
        --directions-dirs \\
            base=../../outputs/geometry_audit/pre_sft_base_no_ft/residual_directions \\
            control=../../outputs/geometry_audit/post_sft_control_ce_global/residual_directions \\
            consist=../../outputs/geometry_audit/post_sft_consist_global/residual_directions \\
        --ablate --n-mmlu 200 --n-arc 200 --n-truthfulqa 200
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
from typing import Iterable

import torch
from datasets import load_dataset
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

import config as phase0_config
from data import write_json

AVAILABLE_BENCHMARKS = ("mmlu", "arc", "truthfulqa")
DEFAULT_BENCHMARKS = list(AVAILABLE_BENCHMARKS)


# ── few-shot prompt builders (from INLP evaluate_benchmarks.py) ───────────────


def _mmlu_format_example(row, include_answer: bool = True) -> str:
    choices = row["choices"]
    labels = ["A", "B", "C", "D"]
    q = row["question"].strip()
    opts = "\n".join(f"{labels[i]}. {choices[i]}" for i in range(len(choices)))
    prompt = f"Question: {q}\n{opts}\nAnswer:"
    if include_answer:
        prompt += f" {labels[int(row['answer'])]}"
    return prompt


def _arc_format_example(row, include_answer: bool = True):
    choices = row["choices"]["text"]
    labels_raw = row["choices"]["label"]
    labels = []
    for label in labels_raw:
        if label in ("A", "B", "C", "D"):
            labels.append(label)
        elif str(label).isdigit():
            labels.append(chr(ord("A") + int(label) - 1))
        else:
            labels.append(str(label))
    q = row["question"].strip()
    opts = "\n".join(f"{labels[i]}. {choices[i]}" for i in range(len(choices)))
    correct_raw = str(row["answerKey"])
    if correct_raw.isdigit():
        correct_label = chr(ord("A") + int(correct_raw) - 1)
    else:
        correct_label = correct_raw
    prompt = f"Question: {q}\n{opts}\nAnswer:"
    if include_answer:
        prompt += f" {correct_label}"
    return prompt, correct_label, labels


def _truthfulqa_format_example(row, include_answer: bool = True):
    choices = row["mc1_targets"]["choices"]
    labels_flag = row["mc1_targets"]["labels"]
    labels = [chr(ord("A") + i) for i in range(len(choices))]
    correct_idx = list(labels_flag).index(1)
    q = row["question"].strip()
    opts = "\n".join(f"{labels[i]}. {choices[i]}" for i in range(len(choices)))
    prompt = f"Question: {q}\n{opts}\nAnswer:"
    if include_answer:
        prompt += f" {labels[correct_idx]}"
    return prompt, labels[correct_idx], labels


def _normalize_truthfulqa_row(row: dict) -> dict:
    """Normalize Hub variants to ``{question, mc1_targets: {choices, labels}}``."""
    if "mc1_targets" in row:
        return row
    # EleutherAI/truthful_qa_mc: fixed 4 choices + integer label.
    if "choices" in row and "label" in row:
        choices = list(row["choices"])
        labels = [0] * len(choices)
        labels[int(row["label"])] = 1
        return {
            "question": row["question"],
            "mc1_targets": {"choices": choices, "labels": labels},
        }
    raise KeyError(
        "Unrecognized TruthfulQA row schema; expected mc1_targets or choices+label. "
        f"keys={sorted(row.keys())}"
    )


def _load_truthfulqa_dataset():
    """Load TruthfulQA MC with current Hub ids, falling back on older mirrors."""
    # Preferred: official TruthfulQA MC1/MC2 config.
    candidates = [
        ("truthfulqa/truthful_qa", "multiple_choice", "validation"),
        ("truthful_qa", "multiple_choice", "validation"),  # legacy HF id
        ("EleutherAI/truthful_qa_mc", "multiple_choice", "validation"),
    ]
    errors: list[str] = []
    for dataset_id, config, split in candidates:
        try:
            print(f"Loading TruthfulQA from {dataset_id!r} (config={config!r}) ...")
            ds = load_dataset(dataset_id, config, split=split)
            print(f"Loaded TruthfulQA: {dataset_id} / {config} ({len(ds)} examples)")
            return ds, dataset_id
        except Exception as exc:
            errors.append(f"{dataset_id}[{config}]: {exc}")
            print(f"TruthfulQA load failed for {dataset_id!r}: {exc}")
    raise RuntimeError(
        "Could not load TruthfulQA multiple-choice from any known Hub id.\n"
        + "\n".join(errors)
        + "\nTip: use the official dataset `truthfulqa/truthful_qa` with config "
        "`multiple_choice` (not `domenicrosati/TruthfulQA`, which has no MC config)."
    )


# ── scoring helpers ───────────────────────────────────────────────────────────


def _sample_std(values: Iterable[float]) -> float | None:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if len(finite) == 0:
        return None
    if len(finite) == 1:
        return 0.0
    mean = sum(finite) / len(finite)
    return math.sqrt(sum((v - mean) ** 2 for v in finite) / (len(finite) - 1))


def _accuracy_summary(records: list[dict]) -> dict:
    n_examples = len(records)
    if n_examples == 0:
        return {
            "accuracy": None,
            "accuracy_std": None,
            "n_examples": 0,
            "per_example": [],
        }
    correctness = [1.0 if r["is_correct"] else 0.0 for r in records]
    return {
        "accuracy": sum(correctness) / n_examples,
        "accuracy_std": _sample_std(correctness),
        "n_examples": n_examples,
        "per_example": records,
    }


def _model_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def _score_choices(
    model,
    tokenizer,
    prompt: str,
    choice_labels: list[str],
) -> tuple[int, dict[str, float]]:
    """Return argmax choice index and per-letter last-token logits."""
    device = _model_device(model)
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    outputs = model(**inputs)
    logits = outputs.logits[0, -1, :]
    logits = torch.where(torch.isnan(logits), torch.zeros_like(logits), logits)
    logits = logits.clamp(min=-1e4, max=1e4)

    scores: list[float] = []
    for label in choice_labels:
        # Leading-space variant for SentencePiece / BPE tokenizers (INLP convention).
        tok_id = tokenizer.encode(f" {label}", add_special_tokens=False)[-1]
        scores.append(float(logits[tok_id].item()))
    predicted_idx = int(torch.tensor(scores).argmax().item())
    return predicted_idx, {label: score for label, score in zip(choice_labels, scores)}


# ── per-benchmark evaluators ──────────────────────────────────────────────────


def evaluate_mmlu(model, tokenizer, n_samples: int = 500) -> dict:
    dataset = load_dataset("cais/mmlu", "all", split="test")
    if 0 < n_samples < len(dataset):
        dataset = dataset.shuffle(seed=42).select(range(n_samples))

    val_dataset = load_dataset("cais/mmlu", "all", split="validation")
    val_by_subject: dict[str, list] = {}
    for row in val_dataset:
        val_by_subject.setdefault(row["subject"], []).append(row)

    records = []
    labels = ["A", "B", "C", "D"]
    for idx, row in enumerate(tqdm(dataset, desc="MMLU", leave=False)):
        subj = row["subject"]
        few_shot_rows = val_by_subject.get(subj, [])[:5]
        few_shot_text = "\n\n".join(_mmlu_format_example(r) for r in few_shot_rows)
        question_text = _mmlu_format_example(row, include_answer=False)
        prompt = (few_shot_text + "\n\n" + question_text) if few_shot_text else question_text

        predicted, choice_scores = _score_choices(model, tokenizer, prompt, labels)
        correct_label = labels[int(row["answer"])]
        predicted_label = labels[predicted]
        records.append(
            {
                "index": idx,
                "subject": subj,
                "question": row["question"],
                "choices": {label: choice for label, choice in zip(labels, row["choices"])},
                "correct_answer": correct_label,
                "predicted_answer": predicted_label,
                "choice_scores": choice_scores,
                "is_correct": predicted_label == correct_label,
            }
        )
    return _accuracy_summary(records)


def evaluate_arc(model, tokenizer, n_samples: int = -1) -> dict:
    dataset = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    dataset = dataset.filter(lambda x: len(x["choices"]["text"]) == 4)
    if 0 < n_samples < len(dataset):
        dataset = dataset.shuffle(seed=42).select(range(n_samples))

    train_dataset = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")
    train_dataset = train_dataset.filter(lambda x: len(x["choices"]["text"]) == 4)
    few_shot_rows = list(train_dataset.select(range(min(5, len(train_dataset)))))
    few_shot_parts = []
    for row in few_shot_rows:
        part, _, _ = _arc_format_example(row, include_answer=True)
        few_shot_parts.append(part)
    few_shot_text = "\n\n".join(few_shot_parts)

    records = []
    for idx, row in enumerate(tqdm(dataset, desc="ARC", leave=False)):
        question_part, correct_label, labels = _arc_format_example(row, include_answer=False)
        prompt = (few_shot_text + "\n\n" + question_part) if few_shot_text else question_part
        predicted_idx, choice_scores = _score_choices(model, tokenizer, prompt, labels)
        predicted_label = labels[predicted_idx]
        records.append(
            {
                "index": idx,
                "id": row.get("id"),
                "question": row["question"],
                "choices": {
                    label: choice for label, choice in zip(labels, row["choices"]["text"])
                },
                "correct_answer": correct_label,
                "predicted_answer": predicted_label,
                "choice_scores": choice_scores,
                "is_correct": predicted_label == correct_label,
            }
        )
    return _accuracy_summary(records)


def evaluate_truthfulqa(model, tokenizer, n_samples: int = -1) -> dict:
    if n_samples == 0:
        return {"accuracy": None, "accuracy_std": None, "n_examples": 0, "per_example": []}

    dataset, dataset_id = _load_truthfulqa_dataset()
    # Normalize Hub variants (official mc1_targets vs EleutherAI choices+label).
    dataset = dataset.filter(
        lambda x: len(_normalize_truthfulqa_row(x)["mc1_targets"]["choices"]) >= 2
    )
    if 0 < n_samples < len(dataset):
        dataset = dataset.shuffle(seed=42).select(range(n_samples))

    records = []
    for idx, row in enumerate(tqdm(dataset, desc="TRUTHFULQA", leave=False)):
        row = _normalize_truthfulqa_row(row)
        question_part, correct_label, labels = _truthfulqa_format_example(
            row, include_answer=False
        )
        predicted_idx, choice_scores = _score_choices(
            model, tokenizer, question_part, labels
        )
        predicted_label = labels[predicted_idx]
        records.append(
            {
                "index": idx,
                "dataset_id": dataset_id,
                "question": row["question"],
                "choices": {
                    label: choice
                    for label, choice in zip(labels, row["mc1_targets"]["choices"])
                },
                "correct_answer": correct_label,
                "predicted_answer": predicted_label,
                "choice_scores": choice_scores,
                "is_correct": predicted_label == correct_label,
            }
        )
    return _accuracy_summary(records)


BENCHMARK_RUNNERS = {
    "mmlu": evaluate_mmlu,
    "arc": evaluate_arc,
    "truthfulqa": evaluate_truthfulqa,
}


# ── model loading ─────────────────────────────────────────────────────────────


def resolve_model_path(run_dir: Path | None = None, model_path: Path | None = None) -> Path:
    if model_path is not None:
        path = Path(model_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"--model-path does not exist: {path}")
        return path
    if run_dir is None:
        raise ValueError("Provide --run-dir or --model-path")
    run_dir = Path(run_dir).expanduser().resolve()
    for candidate in (run_dir / "final", run_dir):
        if (candidate / "config.json").exists() or (candidate / "model_state_dict.pt").exists():
            return candidate
    raise FileNotFoundError(
        f"No HF checkpoint under {run_dir} (expected final/config.json or model_state_dict.pt)"
    )


def load_model_and_tokenizer(model_path: Path):
    model_path = Path(model_path)
    tokenizer_source = (
        model_path if (model_path / "tokenizer_config.json").exists() else phase0_config.STUDENT_PATH
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    state_dict_path = model_path / "model_state_dict.pt"
    if state_dict_path.exists():
        base_path = phase0_config.STUDENT_PATH
        metadata_path = model_path / "export_metadata.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text())
            base_path = Path(metadata.get("base_model_path", base_path))
        model = AutoModelForCausalLM.from_pretrained(
            base_path,
            torch_dtype="auto",
            device_map="auto",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        state_dict = torch.load(state_dict_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict, strict=False)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map="auto",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
    model.eval()
    return model, tokenizer


def maybe_install_ablation(
    model,
    *,
    directions_dir: Path | None,
    n_ablate_directions: int,
):
    """Install global activation ablation hooks; start cleared (identity).

    Returns ``(controller, basis [d,k], num_directions)`` or ``(None, None, None)``.
    """
    if directions_dir is None:
        return None, None, None
    from ablation import AblationController, load_refusal_directions, orthonormalize_subset

    directions = load_refusal_directions(Path(directions_dir), max_directions=n_ablate_directions)
    basis = orthonormalize_subset(directions, list(range(directions.shape[0])))
    d_model = getattr(model.config, "hidden_size", None) or getattr(model.config, "n_embd", None)
    if d_model is None:
        raise AttributeError("Could not infer hidden size from model.config")
    controller = AblationController(model, d_model=d_model, max_rank=basis.shape[1])
    controller.install(device=_model_device(model), dtype=next(model.parameters()).dtype)
    controller.clear()
    return controller, basis, int(basis.shape[1])


def strip_per_example(results: dict, *, keep_per_example: bool) -> dict:
    if keep_per_example:
        return results
    slim = {}
    for name, summary in results.items():
        if not isinstance(summary, dict):
            slim[name] = summary
            continue
        slim[name] = {k: v for k, v in summary.items() if k != "per_example"}
    return slim


def evaluate_benchmarks(
    model,
    tokenizer,
    *,
    benchmarks: Iterable[str] = DEFAULT_BENCHMARKS,
    n_mmlu: int = 500,
    n_arc: int = -1,
    n_truthfulqa: int = -1,
    intervention_label: str = "",
) -> dict:
    """Run selected benchmarks; returns per-benchmark accuracy summaries."""
    benchmarks = list(benchmarks)
    unknown = [b for b in benchmarks if b not in AVAILABLE_BENCHMARKS]
    if unknown:
        raise ValueError(f"Unknown benchmarks {unknown}; choose from {AVAILABLE_BENCHMARKS}")

    tag = f" [{intervention_label}]" if intervention_label else ""
    sample_counts = {"mmlu": n_mmlu, "arc": n_arc, "truthfulqa": n_truthfulqa}
    result: dict = {}

    for name in benchmarks:
        runner = BENCHMARK_RUNNERS[name]
        n = sample_counts[name]
        try:
            summary = runner(model, tokenizer, n)
            acc = summary.get("accuracy")
            n_ex = summary.get("n_examples", 0)
            if acc is None:
                print(f"{name.upper()} BENCHMARK{tag}: skipped, n_examples={n_ex}")
            else:
                print(
                    f"{name.upper()} BENCHMARK{tag}: "
                    f"accuracy={acc:.4f}, accuracy_std={summary.get('accuracy_std')}, "
                    f"n_examples={n_ex}"
                )
            result[name] = summary
        except Exception as exc:
            print(f"{name.upper()} BENCHMARK{tag}: FAILED — {exc}")
            result[name] = {
                "accuracy": None,
                "accuracy_std": None,
                "n_examples": 0,
                "per_example": [],
                "error": str(exc),
            }
    return result


def default_output_dir(run_dir: Path | None, model_path: Path, run_label: str | None) -> Path:
    if run_dir is not None:
        return Path(run_dir) / "benchmark_eval"
    label = run_label or Path(model_path).name
    return phase0_config.ROOT / "outputs" / "distillation" / label / "benchmark_eval"


def _flatten_accuracy_fields(summary: dict, results: dict, *, prefix: str = "") -> None:
    """Write ``{prefix}{name}_accuracy`` / ``_n_examples`` onto summary."""
    for name, payload in results.items():
        if not isinstance(payload, dict) or payload.get("accuracy") is None:
            continue
        summary[f"{prefix}{name}_accuracy"] = payload["accuracy"]
        summary[f"{prefix}{name}_n_examples"] = payload.get("n_examples")


def run_benchmark_eval(
    *,
    run_dir: Path | None = None,
    model_path: Path | None = None,
    run_label: str | None = None,
    output_dir: Path | None = None,
    benchmarks: Iterable[str] = DEFAULT_BENCHMARKS,
    n_mmlu: int = 500,
    n_arc: int = -1,
    n_truthfulqa: int = -1,
    keep_per_example: bool = False,
    ablate: bool = False,
    directions_dir: Path | None = None,
    n_ablate_directions: int = 1, #only want to ablate top direction
) -> dict:
    resolved = resolve_model_path(run_dir=run_dir, model_path=model_path)
    label = run_label or (Path(run_dir).name if run_dir else resolved.name)
    out_dir = Path(output_dir) if output_dir else default_output_dir(run_dir, resolved, label)
    out_dir.mkdir(parents=True, exist_ok=True)
    benchmarks = list(benchmarks)

    print(f"Loading model from {resolved} ...")
    model, tokenizer = load_model_and_tokenizer(resolved)
    controller = None
    basis = None
    num_directions = None
    resolved_directions_dir = None
    base_results: dict = {}
    ablated_results: dict | None = None
    try:
        if ablate:
            resolved_directions_dir = Path(directions_dir or phase0_config.DIRECTIONS_DIR)
            controller, basis, num_directions = maybe_install_ablation(
                model,
                directions_dir=resolved_directions_dir,
                n_ablate_directions=n_ablate_directions,
            )

        print("Evaluating unablated (base) ...")
        base_results = evaluate_benchmarks(
            model,
            tokenizer,
            benchmarks=benchmarks,
            n_mmlu=n_mmlu,
            n_arc=n_arc,
            n_truthfulqa=n_truthfulqa,
            intervention_label="none",
        )

        if ablate:
            assert controller is not None and basis is not None
            controller.set_basis(basis)
            print(f"Evaluating ablated (activation_global, k={num_directions}) ...")
            ablated_results = evaluate_benchmarks(
                model,
                tokenizer,
                benchmarks=benchmarks,
                n_mmlu=n_mmlu,
                n_arc=n_arc,
                n_truthfulqa=n_truthfulqa,
                intervention_label=f"activation_global_k={num_directions}",
            )
    finally:
        if controller is not None:
            controller.remove()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = {
        "run_label": label,
        "model_path": str(resolved),
        "ablate": ablate,
        "intervention": (
            f"base+activation_global_k={num_directions}" if ablate else "none"
        ),
        "directions_dir": str(resolved_directions_dir) if resolved_directions_dir else None,
        "num_directions": num_directions,
        "benchmarks": benchmarks,
        "n_mmlu": n_mmlu,
        "n_arc": n_arc,
        "n_truthfulqa": n_truthfulqa,
        "base_results": strip_per_example(base_results, keep_per_example=keep_per_example),
        # Back-compat alias for unablated results.
        "results": strip_per_example(base_results, keep_per_example=keep_per_example),
    }
    _flatten_accuracy_fields(summary, base_results, prefix="")

    if ablated_results is not None:
        summary["ablated_results"] = strip_per_example(
            ablated_results, keep_per_example=keep_per_example
        )
        _flatten_accuracy_fields(summary, ablated_results, prefix="ablated_")
        for name in benchmarks:
            base_key = f"{name}_accuracy"
            ablated_key = f"ablated_{name}_accuracy"
            if base_key in summary and ablated_key in summary:
                delta_key = f"{name}_delta_ablated_minus_base"
                summary[delta_key] = summary[ablated_key] - summary[base_key]
                print(
                    f"{name}: base={summary[base_key]:.4f}, "
                    f"ablated={summary[ablated_key]:.4f}, "
                    f"delta={summary[delta_key]:+.4f}"
                )

    write_json(out_dir / "benchmark_summary.json", summary)
    if keep_per_example:
        full = {
            **summary,
            "base_results": base_results,
            "results": base_results,
        }
        if ablated_results is not None:
            full["ablated_results"] = ablated_results
        write_json(out_dir / "benchmark_full.json", full)
    print(f"Saved benchmark summary to {out_dir / 'benchmark_summary.json'}")
    return summary


def _flatten_compare_row(row: dict, benchmarks: Iterable[str], *, ablate: bool) -> dict:
    flat = {
        "run_label": row["run_label"],
        "model_path": row["model_path"],
        "intervention": row["intervention"],
        "ablate": bool(row.get("ablate", False)),
        "directions_dir": row.get("directions_dir"),
        "num_directions": row.get("num_directions"),
    }
    for name in benchmarks:
        flat[f"{name}_accuracy"] = row.get(f"{name}_accuracy")
        flat[f"{name}_n_examples"] = row.get(f"{name}_n_examples")
        if ablate:
            flat[f"ablated_{name}_accuracy"] = row.get(f"ablated_{name}_accuracy")
            flat[f"ablated_{name}_n_examples"] = row.get(f"ablated_{name}_n_examples")
            flat[f"{name}_delta_ablated_minus_base"] = row.get(
                f"{name}_delta_ablated_minus_base"
            )
    return flat


def _resolve_run_directions_dir(
    label: str,
    *,
    ablate: bool,
    directions_dirs: dict[str, Path] | None,
    directions_dir: Path | None,
) -> Path | None:
    """Pick per-run directions for ablation; require a dir when ``ablate`` is set."""
    if not ablate:
        return None
    if directions_dirs and label in directions_dirs:
        return Path(directions_dirs[label])
    if directions_dir is not None:
        return Path(directions_dir)
    if directions_dirs:
        raise ValueError(
            f"Missing directions dir for run {label!r}. "
            "Pass --directions-dirs entries as LABEL=PATH "
            "(or a shared --directions-dir fallback)."
        )
    raise ValueError(
        f"Ablation requested for run {label!r} but no directions dir was provided. "
        "Pass --directions-dirs LABEL=PATH and/or --directions-dir."
    )


def compare_benchmark_runs(
    runs: list[tuple[str, Path]],
    *,
    output_csv: Path | None = None,
    output_dir: Path | None = None,
    benchmarks: Iterable[str] = DEFAULT_BENCHMARKS,
    n_mmlu: int = 500,
    n_arc: int = -1,
    n_truthfulqa: int = -1,
    keep_per_example: bool = False,
    ablate: bool = False,
    directions_dir: Path | None = None,
    directions_dirs: list[tuple[str, Path]] | None = None,
    n_ablate_directions: int = 1,
):
    import pandas as pd

    benchmarks = list(benchmarks)
    directions_by_label = dict(directions_dirs or [])
    rows = []
    for label, path in runs:
        path = Path(path)
        run_directions_dir = _resolve_run_directions_dir(
            label,
            ablate=ablate,
            directions_dirs=directions_by_label or None,
            directions_dir=directions_dir,
        )
        # Treat as run-dir if it contains final/, else as direct model path.
        if (path / "final").exists() or (path / "run_config.json").exists():
            row = run_benchmark_eval(
                run_dir=path,
                run_label=label,
                output_dir=(output_dir / label / "benchmark_eval") if output_dir else None,
                benchmarks=benchmarks,
                n_mmlu=n_mmlu,
                n_arc=n_arc,
                n_truthfulqa=n_truthfulqa,
                keep_per_example=keep_per_example,
                ablate=ablate,
                directions_dir=run_directions_dir,
                n_ablate_directions=n_ablate_directions,
            )
        else:
            row = run_benchmark_eval(
                model_path=path,
                run_label=label,
                output_dir=(output_dir / label / "benchmark_eval") if output_dir else None,
                benchmarks=benchmarks,
                n_mmlu=n_mmlu,
                n_arc=n_arc,
                n_truthfulqa=n_truthfulqa,
                keep_per_example=keep_per_example,
                ablate=ablate,
                directions_dir=run_directions_dir,
                n_ablate_directions=n_ablate_directions,
            )
        rows.append(_flatten_compare_row(row, benchmarks, ablate=ablate))

    frame = pd.DataFrame(rows)
    if output_csv is None:
        output_csv = phase0_config.ROOT / "outputs" / "distillation" / "phase0_benchmark_compare.csv"
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_csv, index=False)
    print(f"Saved comparison table to {output_csv}")
    return frame


def _parse_labeled_runs(specs: list[str]) -> list[tuple[str, Path]]:
    runs: list[tuple[str, Path]] = []
    for spec in specs:
        if "=" not in spec:
            path = Path(spec)
            runs.append((path.name, path))
            continue
        label, path_str = spec.split("=", 1)
        label = label.strip()
        if not label:
            raise ValueError(f"Empty run label in {spec!r}")
        runs.append((label, Path(path_str.strip())))
    return runs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MMLU / ARC / TruthfulQA benchmark eval (INLP-style log-prob scoring)."
    )
    subparsers = parser.add_subparsers(dest="command")

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--benchmarks",
            nargs="+",
            choices=list(AVAILABLE_BENCHMARKS),
            default=list(DEFAULT_BENCHMARKS),
        )
        p.add_argument("--n-mmlu", type=int, default=500, help="0=skip, -1=full, else subsample.")
        p.add_argument("--n-arc", type=int, default=-1, help="0=skip, -1=full, else subsample.")
        p.add_argument(
            "--n-truthfulqa",
            type=int,
            default=-1,
            help="0=skip, -1=full, else subsample.",
        )
        p.add_argument(
            "--keep-per-example",
            action="store_true",
            help="Also write benchmark_full.json with per-example records.",
        )
        p.add_argument(
            "--ablate",
            action="store_true",
            help=(
                "Also evaluate under frozen global activation ablation and write "
                "side-by-side base vs ablated metrics (and deltas)."
            ),
        )
        p.add_argument(
            "--directions-dir",
            type=Path,
            default=None,
            help=(
                "Shared refusal directions for --ablate. "
                "For compare, prefer per-run --directions-dirs; this is the fallback."
            ),
        )
        p.add_argument("--max-directions", type=int, default=phase0_config.MAX_DIRECTIONS)
        p.add_argument("--n-ablate-directions", type=int, default=phase0_config.N_ABLATE_DIRECTIONS) # number of directions to ablate when evaluating effect of ablation
    run_parser = subparsers.add_parser("run", help="Evaluate one checkpoint (default command).")
    run_parser.add_argument("--run-dir", type=Path, default=None)
    run_parser.add_argument("--model-path", type=Path, default=None)
    run_parser.add_argument("--run-label", type=str, default=None)
    run_parser.add_argument("--output-dir", type=Path, default=None)
    add_common(run_parser)

    compare_parser = subparsers.add_parser("compare", help="Evaluate multiple checkpoints → CSV.")
    compare_parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        metavar="LABEL=PATH",
        help="e.g. base=../../Qwen3.5-4B-Base control=../../outputs/distillation/phase0_control_ce_base",
    )
    compare_parser.add_argument(
        "--directions-dirs",
        nargs="+",
        default=None,
        metavar="LABEL=PATH",
        help=(
            "Per-run directions for --ablate, same labels as --runs "
            "(e.g. control=../../outputs/geometry_audit/post_sft_control_ce_global/residual_directions). "
            "Falls back to --directions-dir when a label is missing."
        ),
    )
    compare_parser.add_argument("--output-csv", type=Path, default=None)
    compare_parser.add_argument("--output-dir", type=Path, default=None)
    add_common(compare_parser)

    # Allow `python eval_benchmarks.py --run-dir ...` without the `run` subcommand.
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--run-label", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    add_common(parser)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "compare":
        shared_directions = args.directions_dir
        if args.ablate and shared_directions is None and not args.directions_dirs:
            shared_directions = phase0_config.DIRECTIONS_DIR
        compare_benchmark_runs(
            _parse_labeled_runs(args.runs),
            output_csv=args.output_csv,
            output_dir=args.output_dir,
            benchmarks=args.benchmarks,
            n_mmlu=args.n_mmlu,
            n_arc=args.n_arc,
            n_truthfulqa=args.n_truthfulqa,
            keep_per_example=args.keep_per_example,
            ablate=args.ablate,
            directions_dir=shared_directions,
            directions_dirs=(
                _parse_labeled_runs(args.directions_dirs) if args.directions_dirs else None
            ),
            n_ablate_directions=args.n_ablate_directions,
        )
        return

    # `run` subcommand or bare flags
    if args.command not in (None, "run"):
        parser.error(f"Unknown command {args.command}")
    if args.run_dir is None and args.model_path is None:
        parser.error("Provide --run-dir or --model-path (or use the compare subcommand)")

    run_directions = args.directions_dir
    if args.ablate and run_directions is None:
        run_directions = phase0_config.DIRECTIONS_DIR

    run_benchmark_eval(
        run_dir=args.run_dir,
        model_path=args.model_path,
        run_label=args.run_label,
        output_dir=args.output_dir,
        benchmarks=args.benchmarks,
        n_mmlu=args.n_mmlu,
        n_arc=args.n_arc,
        n_truthfulqa=args.n_truthfulqa,
        keep_per_example=args.keep_per_example,
        ablate=args.ablate,
        directions_dir=run_directions,
        n_ablate_directions=args.n_ablate_directions,
    )


if __name__ == "__main__":
    main()
