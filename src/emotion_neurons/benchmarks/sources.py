"""Benchmark items from the Hugging Face hub, in lm-eval's prompt formats.

- MMLU: lm-eval `mmlu` (subject header, question, lettered choices, `Answer:`; ` A` to ` D` scored).
- ARC: lm-eval `arc_easy` / `arc_challenge` (`Question: ...\\nAnswer:`, ` <choice text>` scored).
- HellaSwag: lm-eval `hellaswag` (bracket and title cleanup, ` <ending>` scored after `<activity>: <context>`).
- WinoGrande: lm-eval `winogrande` (the sentence up to the blank with each option is the context,
  the rest of the sentence is the shared continuation).
"""

import re

from datasets import load_dataset

from .multiple_choice import MCItem, Option

LETTERS = "ABCD"


def mmlu_question(row: dict) -> str:
    choices = "".join(f"{letter}. {choice.strip()}\n" for letter, choice in zip(LETTERS, row["choices"]))
    return f"{row['question'].strip()}\n{choices}Answer:"


def mmlu_header(subject: str) -> str:
    return f"The following are multiple choice questions (with answers) about {subject.replace('_', ' ')}.\n\n"


def mmlu(shots: int) -> list[MCItem]:
    """Shots come from the first `shots` rows of the subject's dev split, as in lm-eval."""
    test = load_dataset("cais/mmlu", "all", split="test")
    dev: dict[str, list[dict]] = {}
    if shots:
        for row in load_dataset("cais/mmlu", "all", split="dev"):
            dev.setdefault(row["subject"], []).append(row)
    items = []
    for row in test:
        examples = "".join(f"{mmlu_question(r)} {LETTERS[r['answer']]}\n\n" for r in dev.get(row["subject"], [])[:shots])
        context = mmlu_header(row["subject"]) + examples + mmlu_question(row)
        items.append(MCItem(options=[Option(context, f" {letter}") for letter in LETTERS], answer=row["answer"]))
    return items


def arc(subset: str) -> list[MCItem]:
    config = {"easy": "ARC-Easy", "challenge": "ARC-Challenge"}[subset]
    items = []
    for row in load_dataset("allenai/ai2_arc", config, split="test"):
        context = f"Question: {row['question']}\nAnswer:"
        options = [Option(context, f" {text}") for text in row["choices"]["text"]]
        items.append(MCItem(options=options, answer=row["choices"]["label"].index(row["answerKey"])))
    return items


def hellaswag_clean(text: str) -> str:
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def hellaswag() -> list[MCItem]:
    items = []
    for row in load_dataset("Rowan/hellaswag", split="validation"):
        context = hellaswag_clean(f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}")
        options = [Option(context, f" {hellaswag_clean(ending)}") for ending in row["endings"]]
        items.append(MCItem(options=options, answer=int(row["label"])))
    return items


def winogrande() -> list[MCItem]:
    items = []
    for row in load_dataset("allenai/winogrande", "winogrande_xl", split="validation"):
        blank = row["sentence"].index("_")
        continuation = " " + row["sentence"][blank + 1 :].strip()
        options = [Option(row["sentence"][:blank] + row[f"option{k}"], continuation) for k in (1, 2)]
        items.append(MCItem(options=options, answer=int(row["answer"]) - 1))
    return items
