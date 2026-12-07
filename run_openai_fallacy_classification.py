"""Zero-shot fallacy classification with an OpenAI model, with the prompts and output format of
run_mlx_fallacy_classification.py (temperature 0, max_tokens 1024).

An interrupted run resumes from <prediction file>.partial. Once the prediction file exists, no API calls
are made: the file is scored and each fine-tuned seed is compared with it.

Usage:
    export OPENAI_API_KEY=...
    python run_openai_fallacy_classification.py --model-name gpt-4.1
"""

import json
import os
import statistics
from pathlib import Path

import numpy as np
import openai
import typer

from aggregate_predictions import DISPLAY_NAMES
from aggregate_predictions import FULL_DATASET
from aggregate_predictions import MODELS
from aggregate_predictions import TEMPLATE
from aggregate_predictions import get_bootstrap_seed_means
from aggregate_predictions import get_macro_f1_ci
from aggregate_predictions import get_seed_files
from aggregate_predictions import score
from analyze_predictions import get_bootstrap_ci
from analyze_predictions import get_mcnemar_test
from common import MissciSplit
from missci.util.fileutil import read_jsonl
from missci.util.fileutil import write_jsonl
from run_mlx_fallacy_classification import MAX_TOKENS
from run_mlx_fallacy_classification import MLXClassifyGenerateTemplateFiller
from run_mlx_fallacy_classification import get_prediction_filename

# As for the accuracy CIs in aggregate_predictions.py.
BOOTSTRAP_RESAMPLES = 10000

# As in the MLX runner.
REPLACE_MAP = [("Fallacy: Fallacy of Division/Composition", "Fallacy: Fallacy of Composition")]


def get_item_key(data: dict) -> str:
    return f"{data['argument']}|{data['fallacy_id']}"


def read_partial(partial_path: str) -> dict[str, dict]:
    if not os.path.exists(partial_path):
        return {}
    with open(partial_path) as f:
        results = [json.loads(line) for line in f if line.strip()]
    return {get_item_key(result["data"]): result for result in results}


def get_holm_adjusted(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the order given."""
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(sorted(range(len(p_values)), key=lambda i: p_values[i])):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def print_comparison(prediction_file: str, predictions_dir: str, eval_set: str) -> None:
    """Score the file and compare each seed file of FULL_DATASET with it (McNemar)."""
    reference = score(prediction_file)
    acc_low, acc_high = get_bootstrap_ci(reference["correct"], BOOTSTRAP_RESAMPLES)
    f1_low, f1_high = get_macro_f1_ci((prediction_file,))
    print(
        f"acc {reference['acc']:.3f} [{acc_low:.3f}, {acc_high:.3f}], "
        f"macro F1 {reference['macro_f1']:.3f} [{f1_low:.3f}, {f1_high:.3f}], unk {reference['unk']}"
    )
    if TEMPLATE not in Path(prediction_file).name:
        return
    print(
        f"Seed files of {FULL_DATASET} vs this file (fine-tuned-only / this-file-only correct, McNemar p, Holm over "
        "all seeds); seed-mean accuracy difference [paired bootstrap 95% CI], p (Holm over models):"
    )
    tests, deltas = {}, {}
    for model in MODELS:
        seed_files = get_seed_files(predictions_dir, model, eval_set, FULL_DATASET)
        for seed, path in seed_files.items():
            if score(path)["ids"] != reference["ids"]:
                message = f"{path} does not contain the same items in the same order as {prediction_file}"
                raise ValueError(message)
            tests[model, seed] = get_mcnemar_test(reference["correct"], score(path)["correct"])
        if seed_files:
            resamples = get_bootstrap_seed_means(tuple(seed_files.values()))[:, 0]
            resamples = resamples - get_bootstrap_seed_means((prediction_file,))[:, 0]
            delta = statistics.mean(score(path)["acc"] for path in seed_files.values()) - reference["acc"]
            p_value = min(1.0, 2 * min((resamples <= 0).mean(), (resamples >= 0).mean()))
            deltas[model] = (delta, np.percentile(resamples, 2.5), np.percentile(resamples, 97.5), p_value)
    holm_tests = dict(zip(tests, get_holm_adjusted([p_value for _, _, p_value in tests.values()]), strict=True))
    holm_deltas = dict(zip(deltas, get_holm_adjusted([p_value for *_, p_value in deltas.values()]), strict=True))
    for model, (delta, low, high, p_value) in deltas.items():
        seeds = "; ".join(
            f"s{seed} {ft_only}/{reference_only} p={p:.2g} (Holm {holm_tests[test_model, seed]:.2g})"
            for (test_model, seed), (ft_only, reference_only, p) in tests.items()
            if test_model == model
        )
        print(
            f"  {DISPLAY_NAMES[model]:<22} {seeds}; Δacc {delta:+.3f} [{low:+.3f}, {high:+.3f}] p={p_value:.2g} "
            f"(Holm {holm_deltas[model]:.2g})"
        )


def run_openai_fallacy_classification(
    model_name: str = "gpt-4.1",
    prompt_template: str = "cls_with_premise/classify-D.txt",
    split: MissciSplit = MissciSplit.TEST,
    output_folder: str = "missci/predictions/classify-given-gold-premise-raw",
    seed: int = 1,
) -> None:
    dest_path = os.path.join(output_folder, get_prediction_filename(model_name, prompt_template, str(split), None))
    if os.path.exists(dest_path):
        print(f"{dest_path} exists (delete it to re-run); scoring it")
        print_comparison(dest_path, output_folder, str(split))
        return
    partial_path = f"{dest_path}.partial"

    template_filler = MLXClassifyGenerateTemplateFiller(prompt_template)
    samples = read_jsonl(f"missci/dataset/{split}.missci.jsonl")
    tasks = [task for sample in samples for task in template_filler.get_prompts(sample)]
    done = read_partial(partial_path)

    client = openai.OpenAI(max_retries=5)
    for task in tasks:
        key = get_item_key(task["data"])
        if key in done:
            continue
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": task["prompt"]}],
            temperature=0,
            max_tokens=MAX_TOKENS,
            seed=seed,
        )
        answer = response.choices[0].message.content or ""
        for replace_from, replace_to in REPLACE_MAP:
            if replace_from.lower() in answer.lower():
                answer = replace_to
        result = {
            "answer": answer,
            "params": {
                "template": prompt_template,
                "seed": seed,
                "max_tokens": MAX_TOKENS,
                "temperature": 0,
                "model": response.model,
                "system_fingerprint": response.system_fingerprint,
                "finish_reason": response.choices[0].finish_reason,
            },
            "data": task["data"],
        }
        with open(partial_path, "a") as f:
            f.write(json.dumps(result) + "\n")
        done[key] = result
        print(f"{len(done)}/{len(tasks)} {answer.splitlines()[-1] if answer.strip() else '(empty)'}")

    write_jsonl(dest_path, [done[get_item_key(task["data"])] for task in tasks])
    os.remove(partial_path)
    print(f"wrote {dest_path}")
    print_comparison(dest_path, output_folder, str(split))


if __name__ == "__main__":
    typer.run(run_openai_fallacy_classification)
