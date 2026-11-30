"""Сравнение чекпойнтов большинством validation-метрик."""

import math

DIRECTIONS = {
    "bleu": 1,
    "chrf": 1,
    "cer": -1,
    "wer": -1,
    "loss": -1,
    "exact_match": 1,
    "token_precision_micro": 1,
    "token_recall_micro": 1,
    "token_f1_macro_types": 1,
    "token_f1_macro_examples": 1,
    "aligned_token_accuracy": 1,
}
RULE_NAME = f"majority_{len(DIRECTIONS) // 2 + 1}_of_{len(DIRECTIONS)}"


class MajoritySelection:
    def __init__(self, state=None):
        state = state or {}
        self.best = (
            {key: state["best"][key] for key in DIRECTIONS}
            if state.get("best") is not None
            else None
        )
        self.version = int(state.get("version", 0))
        self.bad_rounds = int(state.get("bad_rounds", 0))

    def consider(self, metrics):
        candidate = {key: float(metrics["eval_" + key]) for key in DIRECTIONS}
        if not all(math.isfinite(value) for value in candidate.values()):
            raise ValueError("Неконечная validation-метрика")
        required = len(DIRECTIONS) // 2 + 1
        improved, regressed, tied = [], [], []
        if self.best is not None:
            for key, direction in DIRECTIONS.items():
                delta = direction * (candidate[key] - self.best[key])
                (improved if delta > 1e-8 else regressed if delta < -1e-8 else tied).append(key)
        initial = self.best is None
        accepted = initial or len(improved) >= required
        if accepted:
            self.best = candidate
            self.version += 1
            self.bad_rounds = 0
        else:
            self.bad_rounds += 1
        return {
            "accepted": accepted,
            "initial": initial,
            "wins": len(improved),
            "required": required,
            "improved": improved,
            "regressed": regressed,
            "tied": tied,
            "candidate": candidate,
            "selected_version": self.version,
        }

    def state(self):
        return {
            "best": self.best,
            "version": self.version,
            "bad_rounds": self.bad_rounds,
            "rule": RULE_NAME,
        }
