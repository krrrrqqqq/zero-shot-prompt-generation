"""Candidate generation, dev evaluation, random and adaptive search.

Definitions used in the paper:
- zero-shot generation: the generator receives only the task description
  (no demonstrations, no inputs, no labels, no scores);
- random search: further zero-shot candidates, no feedback; the best on dev
  is chosen with the selection rule;
- adaptive search: the generator also sees earlier candidates with their
  aggregated dev accuracy (OPRO-style), never individual items or labels.
"""
import re

from .tasks import TASKS, build_user_message

ZS_META = (
    "You are writing an instruction for a different AI language model. The model will read your "
    "instruction, then one task input, and must output the answer.\n\n"
    "Task description: {desc}\n\n"
    "Write one clear instruction of one to four sentences that tells the model how to solve this kind of "
    "input and to reply with only the final answer. Output only the instruction text, nothing else."
)

ADAPT_META = (
    "You are improving an instruction for a different AI language model. The model reads the "
    "instruction, then one task input, and must output the answer.\n\n"
    "Task description: {desc}\n\n"
    "Below are previous instructions with their accuracy on a development set, from lowest to highest "
    "(higher is better):\n\n{history}\n\n"
    "Write a new instruction of one to four sentences that is different from all instructions above and "
    "is likely to reach a higher accuracy. It must tell the model to reply with only the final answer. "
    "Output only the instruction text, nothing else."
)


def clean_instruction(text):
    t = text.strip()
    t = re.sub(r"^(here is|here's)[^:\n]*:\s*", "", t, flags=re.I)
    t = re.sub(r"^(instruction|new instruction)\s*:\s*", "", t, flags=re.I)
    t = t.strip().strip('"').strip("'").strip()
    return t[:800]


class Runner:
    def __init__(self, cfg, gen, tgt, log, task, dev, seed):
        self.cfg, self.gen, self.tgt, self.log = cfg, gen, tgt, log
        self.task, self.dev, self.seed = task, dev, seed
        self.spec = TASKS[task]
        self.cache = {}  # (instruction, split) -> per-item results
        self.gen_counter = 0

    # ---------- generator ----------
    def _generate(self, meta, condition, round_):
        b = self.cfg["budget"]
        for attempt in range(b["max_generator_retries_per_candidate"] + 1):
            s = self.seed * 100000 + self.gen_counter
            self.gen_counter += 1
            r = self.gen.generate([meta], self.cfg["generator_decoding"], seed=s)[0]
            instr = clean_instruction(r["text"])
            self.log.write({"role": "generator", "task": self.task, "seed": self.seed, "condition": condition,
                            "round": round_, "gen_seed": s, "attempt": attempt, "meta_prompt": meta,
                            "raw": r["text"], "instruction": instr, "prompt_tokens": r["prompt_tokens"],
                            "completion_tokens": r["completion_tokens"], "seconds": r["seconds"]})
            if len(instr) >= 10:
                return instr, r
        return instr or "Answer the question.", r

    def zero_shot_candidate(self, condition, round_=0):
        meta = ZS_META.format(desc=self.spec["description"])
        return self._generate(meta, condition, round_)

    def adaptive_candidate(self, scored, round_):
        k = self.cfg["budget"]["adaptive_topk_shown"]
        top = sorted(scored, key=lambda c: (c["dev_acc"], -c["idx"]))[-k:]
        hist = "\n\n".join(f"Instruction: {c['instruction']}\nAccuracy: {round(100 * c['dev_acc'])}%" for c in top)
        meta = ADAPT_META.format(desc=self.spec["description"], history=hist)
        return self._generate(meta, "adaptive", round_)

    # ---------- target ----------
    def evaluate(self, instruction, items, split, condition, cand_id):
        key = (instruction, split, tuple(it["id"] for it in items))
        if key in self.cache:
            # identical instruction already evaluated on these items (greedy decoding is
            # deterministic): reuse outputs, log a copy for this condition at zero cost
            out = []
            for r in self.cache[key]:
                c = {**r, "condition": condition, "cand_id": cand_id, "cached": True,
                     "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}
                self.log.write(c)
                out.append(c)
            return out, True
        out, bs = [], self.cfg["batch_size"]
        for i in range(0, len(items), bs):
            chunk = items[i:i + bs]
            msgs = [build_user_message(instruction, it["input"]) for it in chunk]
            res = self.tgt.generate(msgs, self.cfg["target_decoding"])
            for it, r in zip(chunk, res):
                strict, lenient = self.spec["parse"](r["text"])
                rec = {"role": "target", "task": self.task, "seed": self.seed, "condition": condition,
                       "cand_id": cand_id, "split": split, "item_id": it["id"], "family": it["family"],
                       "target": it["target"], "output": r["text"], "pred_strict": strict, "pred_lenient": lenient,
                       "correct_strict": strict == it["target"], "correct_lenient": lenient == it["target"],
                       "format_valid": strict is not None, "prompt_tokens": r["prompt_tokens"],
                       "completion_tokens": r["completion_tokens"], "seconds": r["seconds"], "cached": False}
                self.log.write(rec)
                out.append(rec)
        self.cache[key] = out
        return out, False


def acc(recs, field="correct_lenient"):
    return sum(r[field] for r in recs) / len(recs) if recs else float("nan")


def tokens(recs):
    return sum(r["prompt_tokens"] + r["completion_tokens"] for r in recs)


def select(cands):
    """Shared selection rule: highest dev accuracy, ties -> earliest index."""
    return max(cands, key=lambda c: (c["dev_acc"], -c["idx"]))


def run_task_seed(cfg, gen, tgt, log, task, dev, seed):
    """Run zero-shot pool, random search and adaptive search on dev only.
    Returns frozen choices and a dev-side search log. Test is never touched here."""
    b = cfg["budget"]
    R = Runner(cfg, gen, tgt, log, task, dev, seed)
    trace = []

    def add(instr, gtok, origin, round_, idx, condition):
        recs, cached = R.evaluate(instr, dev, "dev", condition, f"{task}-s{seed}-{origin}-{idx}")
        c = {"idx": idx, "origin": origin, "round": round_, "instruction": instr, "dev_acc": acc(recs),
             "dev_acc_strict": acc(recs, "correct_strict"),
             "dev_format_valid": acc(recs, "format_valid"),
             "gen_tokens": gtok, "dev_target_tokens": tokens(recs), "dev_calls": len(recs), "cache_hit": cached}
        trace.append({**c, "task": task, "seed": seed, "condition": condition})
        return c

    # 1) shared zero-shot pool (no feedback). Candidate 0 = frozen zero-shot baseline.
    pool = []
    for i in range(b["initial_pool"]):
        instr, r = R.zero_shot_candidate("pool")
        pool.append(add(instr, r["prompt_tokens"] + r["completion_tokens"], "pool", 0, i, "pool"))
    zero_shot = pool[0]

    extra = b["max_dev_evaluations_per_condition"] - b["initial_pool"]
    assert extra == sum(b["adaptive_new_per_round"]), "random and adaptive budgets must match"

    # 2) random (non-adaptive) search: more zero-shot draws, same number of evaluations
    rnd = list(pool)
    for j in range(extra):
        instr, r = R.zero_shot_candidate("random")
        rnd.append(add(instr, r["prompt_tokens"] + r["completion_tokens"], "random", 0, len(rnd), "random"))

    # 3) adaptive search: up to 3 rounds conditioned on aggregated dev accuracy only
    ada = list(pool)
    for rd, n_new in enumerate(b["adaptive_new_per_round"], start=1):
        for _ in range(n_new):
            instr, r = R.adaptive_candidate(ada, rd)
            ada.append(add(instr, r["prompt_tokens"] + r["completion_tokens"], "adaptive", rd, len(ada), "adaptive"))

    choice = {
        "zero_shot": zero_shot,
        "random": select(rnd),
        "adaptive": select(ada),
    }
    return choice, {"pool": pool, "random": rnd, "adaptive": ada}, trace, R
