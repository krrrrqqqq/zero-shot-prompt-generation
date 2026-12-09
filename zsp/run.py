"""Command-line entry point. Phases must be run in order:

  python -m zsp.run prepare   # download BBH, stratified split, seal test ids
  python -m zsp.run pilot     # 10 spare items: parser + leakage checks, timing
  python -m zsp.run dev       # zero-shot pool, random, adaptive (dev only); freezes prompts
  python -m zsp.run test      # one evaluation of the 4 frozen conditions on the sealed test
  python -m zsp.run report    # statistics, tables, figures, results.json (no model calls)

Add --mock to use the deterministic fake backend (pipeline test only).
"""
import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time

from .data import check_seal, load_bbh, seal, stratified_split
from .tasks import TASKS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def P(out, *a):
    return os.path.join(out, *a)


def load_cfg():
    with open(os.path.join(ROOT, "config.json")) as f:
        return json.load(f)


def backends(cfg, mock):
    if mock:
        from .backends import MockBackend
        return MockBackend("generator"), MockBackend("target")
    from .backends import HFBackend
    g = HFBackend(cfg["generator_model"], cfg["dtype"])
    t = g if cfg["target_model"] == cfg["generator_model"] else HFBackend(cfg["target_model"], cfg["dtype"])
    return g, t


def env_info(gen=None, tgt=None):
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        import torch, transformers
        info.update(torch=torch.__version__, transformers=transformers.__version__,
                    cuda=torch.cuda.is_available(),
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception:
        pass
    if gen is not None:
        info.update(generator=gen.model_id, generator_revision=gen.revision, target=tgt.model_id, target_revision=tgt.revision)
    return info


def load_splits(out):
    with open(P(out, "splits.json")) as f:
        return json.load(f)


def prepare(cfg, out, args):
    splits, manifest = {}, {"bbh": {}}
    for task in cfg["tasks"]:
        items, sha = load_bbh(task, cfg, P(out, "data"))
        dev, test = stratified_split(items, cfg["n_dev"], cfg["n_test"], cfg["split_seed"])
        used = {it["id"] for it in dev + test}
        spare = [it for it in items if it["id"] not in used]
        random.Random(cfg["split_seed"] + 1).shuffle(spare)
        pilot = spare[:cfg["n_pilot"]]
        splits[task] = {"dev": dev, "test": test, "pilot": pilot}
        fam = lambda L: {f: sum(1 for it in L if it["family"] == f) for f in sorted({it["family"] for it in items})}
        lab = lambda L: {y: sum(1 for it in L if it["target"] == y) for y in sorted({it["target"] for it in L})}
        manifest["bbh"][task] = {"url": cfg["bbh_url"].format(task=task), "sha256": sha, "n_items": len(items),
                                 "families_all": fam(items), "families_dev": fam(dev), "families_test": fam(test),
                                 "labels_dev": lab(dev), "labels_test": lab(test),
                                 "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(P(out, "splits.json"), "w") as f:
        json.dump(splits, f, indent=1, ensure_ascii=False)
    test_ids = [it["id"] for t in splits.values() for it in t["test"]]
    h = seal(test_ids, P(out, "sealed_test_ids.json"))
    manifest["sealed_test_sha256"] = h
    manifest["manual_prompts"] = {t: TASKS[t]["manual"] for t in cfg["tasks"]}
    manifest["manual_prompts_sha256"] = hashlib.sha256(json.dumps(manifest["manual_prompts"], sort_keys=True).encode()).hexdigest()
    with open(P(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps({t: {k: v for k, v in m.items() if k.startswith(("n_", "families_d", "families_t", "labels"))} for t, m in manifest["bbh"].items()}, indent=1))
    print("sealed test sha256:", h)


def pilot(cfg, out, args):
    from .backends import CallLog
    from .search import Runner, acc
    splits = load_splits(out)
    gen, tgt = backends(cfg, args.mock)
    if args.mock:
        _mock_oracle(splits)
    log = CallLog(P(out, "calls_pilot.jsonl"))
    rep = {"env": env_info(gen, tgt), "tasks": {}}
    for task in cfg["tasks"]:
        R = Runner(cfg, gen, tgt, log, task, splits[task]["pilot"], seed=999)
        t0 = time.time()
        recs, _ = R.evaluate(TASKS[task]["manual"], splits[task]["pilot"], "pilot", "manual", "manual")
        t_target = time.time() - t0
        t0 = time.time()
        instr, _ = R.zero_shot_candidate("pilot")
        t_gen = time.time() - t0
        # leakage check: no instruction may contain any dev/test input or its label next to it
        leak = any(it["input"][:40] in instr for s in ("dev", "test") for it in splits[task][s])
        rep["tasks"][task] = {
            "manual_acc_pilot": acc(recs), "format_valid_pilot": acc(recs, "format_valid"),
            "parser_disagreements": [(r["output"], r["pred_strict"], r["pred_lenient"]) for r in recs if r["pred_strict"] != r["pred_lenient"]],
            "seconds_per_target_call": t_target / len(recs), "seconds_per_generator_call": t_gen,
            "example_zero_shot_instruction": instr, "leakage_detected": leak,
            "outputs": [r["output"] for r in recs],
        }
    with open(P(out, "pilot_report.json"), "w") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
    print(json.dumps(rep, indent=1, ensure_ascii=False)[:4000])


def _mock_oracle(splits):
    from .backends import MockBackend
    for t in splits.values():
        for s in t.values():
            for it in s:
                MockBackend.ORACLE[it["input"].strip()] = it["target"]


def dev(cfg, out, args):
    from .backends import CallLog
    from .search import run_task_seed
    splits = load_splits(out)
    gen, tgt = backends(cfg, args.mock)
    if args.mock:
        _mock_oracle(splits)
    log = CallLog(P(out, "calls_dev.jsonl"))
    frozen, search_rows = {"env": env_info(gen, tgt), "choices": {}}, []
    for seed in cfg["replicate_seeds"]:
        for task in cfg["tasks"]:
            t0 = time.time()
            choice, cands, trace, _ = run_task_seed(cfg, gen, tgt, log, task, splits[task]["dev"], seed)
            for c in trace:
                c["wall_seconds_task_seed"] = None
            search_rows += trace
            frozen["choices"][f"{task}|{seed}"] = {
                "manual": {"instruction": TASKS[task]["manual"]},
                **{k: {kk: v[kk] for kk in ("idx", "origin", "round", "instruction", "dev_acc", "dev_acc_strict", "dev_format_valid")} for k, v in choice.items()},
                "wall_seconds": time.time() - t0,
            }
            print(task, seed, {k: round(v["dev_acc"], 3) for k, v in choice.items()})
    blob = json.dumps(frozen["choices"], sort_keys=True).encode()
    frozen["sha256"] = hashlib.sha256(blob).hexdigest()
    with open(P(out, "frozen_prompts.json"), "w") as f:
        json.dump(frozen, f, indent=1, ensure_ascii=False)
    import csv
    keys = ["task", "seed", "condition", "idx", "origin", "round", "dev_acc", "dev_acc_strict", "dev_format_valid",
            "gen_tokens", "dev_target_tokens", "dev_calls", "cache_hit", "instruction"]
    with open(P(out, "search_log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(search_rows)
    print("frozen prompts sha256:", frozen["sha256"])


def test(cfg, out, args):
    from .backends import CallLog
    from .search import Runner
    splits = load_splits(out)
    test_ids = [it["id"] for t in cfg["tasks"] for it in splits[t]["test"]]
    check_seal(test_ids, P(out, "sealed_test_ids.json"))
    if os.path.exists(P(out, "calls_test.jsonl")) and not args.force:
        raise SystemExit("Test already evaluated once (calls_test.jsonl exists). Use report, or --force for a documented re-run.")
    with open(P(out, "frozen_prompts.json")) as f:
        frozen = json.load(f)
    blob = json.dumps(frozen["choices"], sort_keys=True).encode()
    assert hashlib.sha256(blob).hexdigest() == frozen["sha256"], "frozen prompts were modified"
    gen, tgt = backends(cfg, args.mock)
    if args.mock:
        _mock_oracle(splits)
    log = CallLog(P(out, "calls_test.jsonl"))
    for key, ch in frozen["choices"].items():
        task, seed = key.split("|")
        R = Runner(cfg, gen, tgt, log, task, None, int(seed))
        for cond in ("manual", "zero_shot", "random", "adaptive"):
            if cond == "manual" and int(seed) != cfg["replicate_seeds"][0]:
                continue  # deterministic: evaluated once, reused for every seed
            R.evaluate(ch[cond]["instruction"], splits[task]["test"], "test", cond, f"{key}|{cond}")
        print("test done:", key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["prepare", "pilot", "dev", "test", "report"])
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "main"))
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg()
    os.makedirs(args.out, exist_ok=True)
    if args.phase == "report":
        from .report import report
        report(cfg, args.out)
    else:
        globals()[args.phase](cfg, args.out, args)


if __name__ == "__main__":
    main()
