"""Day 32 · The verdict

You trained a fine-tune. Did it help? Three models labelled the 36 newest issues (quests/day32/data.py):
  baseline  TF-IDF + logistic regression
  base      the untrained LLM with a good prompt
  finetune  your LoRA fine-tune
Answer with numbers, not vibes. Run `python quest.py 32` after each TODO.
"""
from quests.day32.data import COST_PER_1K, ISSUES  # noqa: F401

LABELS = ["bug", "feature", "question"]
MODELS = ["baseline", "base", "finetune"]


def accuracy(model: str) -> float:
    """TODO 32.1 · Share of issues where the model's label equals the true label (0 to 1)."""
    correct = 0
    for issue in ISSUES:
        if issue[model] == issue['label']:
            correct += 1
    total = len(ISSUES)
    return correct / total



def f1(model: str, label: str) -> float:
    """TODO 32.2 · F1 for one label: 2·P·R / (P + R), where
      precision P = correct predictions of `label` / all predictions of `label`
      recall    R = correct predictions of `label` / all issues truly `label`
    Return 0.0 if P + R is 0."""
    predicted = 0
    actual = 0
    correct = 0
    for issue in ISSUES:
        if issue[model] == label:
            predicted += 1
        if issue['label'] == label:
            actual += 1
        if issue[model] == label and issue['label'] == label:
            correct += 1
    if correct == 0:
        return 0.0
    P = correct / predicted 
    R = correct / actual 
    return 2 * P * R / (P + R)

def macro_f1(model: str) -> float:
    """TODO 32.3 · The plain average of f1 over the three labels. Better than accuracy when classes differ in size."""
    total = 0
    for i in LABELS:
        total += f1(model, i)
    return total / len(LABELS)

def verdict() -> str:
    """TODO 32.4 · Pick the model to ship:
      the one with the highest macro F1, BUT if a cheaper model (COST_PER_1K) is within 0.02 macro F1
      of the best, ship the cheaper one instead. Return its name."""
    best = 0
    for m in MODELS:
        score = macro_f1(m)
        if score > best:
            best = score
    close = []
    for m in MODELS:
        farak = best - macro_f1(m)
        if farak <= 0.02:
            close.append(m)
    winner = close[0]
    for m in close:
        if COST_PER_1K[m] < COST_PER_1K[winner]:
            winner = m
    return winner
