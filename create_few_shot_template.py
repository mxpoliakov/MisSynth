"""Few-shot classify-D template: one dev fallacy with a single gold class per fallacy class, drawn and shuffled
with a fixed seed, in the argument format of the test prompts and labeled "Fallacy: <class>".

Usage:
    python create_few_shot_template.py  # -> prompt_templates/cls_with_premise/classify-D-few-shot.txt
"""

import os
import random

import typer

from missci.prompt_templates.fallacy_classify_template_filler import FallacyWiseTemplateFiller
from missci.util.fallacy_util import get_all_fallacy_names_from_prediction
from missci.util.fallacy_util import get_valid_fallacy_names
from missci.util.fallacy_util import normalize_fallacy_name
from missci.util.fileutil import read_jsonl
from missci.util.fileutil import read_text

ZERO_SHOT_TEMPLATE = "missci/prompt_templates/cls_with_premise/classify-D.txt"
FEW_SHOT_TEMPLATE = "prompt_templates/cls_with_premise/classify-D-few-shot.txt"
ARGUMENT_HEADER = "\nArgument:\n"
INSTRUCTION_CHANGES = (
    ("Given the following argument and definitions,", "Given the following argument, definitions and examples,"),
    ("Premise 3 of the provided argument.", "Premise 3 of the provided argument, which follows the examples."),
)


class DemonstrationFiller(FallacyWiseTemplateFiller):
    def __init__(self, argument_block: str) -> None:
        self.prompt_template = argument_block


def get_demonstrations(dev_path: str, argument_body: str, seed: int) -> list[dict]:
    filler = DemonstrationFiller(argument_body)
    template_names = {normalize_fallacy_name(name): name for name in get_all_fallacy_names_from_prediction()}
    candidates: dict[str, list[dict]] = {}
    for argument in read_jsonl(dev_path):
        single_class_ids = {
            fallacy["interchangeable_fallacies"][0]["id"]
            for fallacy in argument["argument"]["fallacies"]
            if len(fallacy["interchangeable_fallacies"]) == 1
        }
        for item in filler._get_items_for_prompt(argument):
            if item["fallacy_id"] in single_class_ids:
                label = template_names[item["gold_fallacy_class"]]
                text = f"{filler._fill_template(item, argument)}\nFallacy: {label}"
                candidates.setdefault(item["gold_fallacy_class"], []).append({**item, "text": text})

    rng = random.Random(seed)
    demonstrations = [
        rng.choice(sorted(candidates[fallacy_class], key=lambda item: item["fallacy_id"]))
        for fallacy_class in get_valid_fallacy_names(include_other=False)
    ]
    rng.shuffle(demonstrations)
    return demonstrations


def create_few_shot_template(
    seed: int = 0, dev_path: str = "missci/dataset/dev.missci.jsonl", output_path: str = FEW_SHOT_TEMPLATE
) -> None:
    template = read_text(ZERO_SHOT_TEMPLATE)
    if template.count(ARGUMENT_HEADER) != 1 or any(template.count(old) != 1 for old, _ in INSTRUCTION_CHANGES):
        message = f"{ZERO_SHOT_TEMPLATE} does not have the expected instruction and argument block"
        raise ValueError(message)
    head, argument_body = template.split(ARGUMENT_HEADER)
    demonstrations = get_demonstrations(dev_path, argument_body, seed)
    for demonstration in demonstrations:
        if "@@" in demonstration["text"]:
            message = f"demonstration {demonstration['fallacy_id']} contains a template placeholder marker"
            raise ValueError(message)
        print(f"{demonstration['fallacy_id']:<14} {demonstration['gold_fallacy_class']}")

    for old, new in INSTRUCTION_CHANGES:
        head = head.replace(old, new)
    examples = "\n\n".join(f"Example {i}:\n{example['text']}" for i, example in enumerate(demonstrations, 1))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        f.write(f"{head.rstrip()}\n\nExamples:\n\n{examples}\n\nArgument:\n{argument_body}")
    print(f"wrote {output_path}")


if __name__ == "__main__":
    typer.run(create_few_shot_template)
