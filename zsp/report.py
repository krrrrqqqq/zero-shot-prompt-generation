"""Statistics, tables and figures from saved logs only (no model calls).

Primary contrast: test accuracy adaptive - random, pooled over tasks,
95% paired bootstrap stratified by task (resampling items within task).
H1: zero_shot - manual, non-inferiority if the lower CI bound > -delta.
"""
import csv
import json
import math
import os
from collections import defaultdict

import numpy as np

CONDS = ["manual", "zero_shot", "random", "adaptive"]
CONTRASTS = [("adaptive", "random"), ("zero_shot", "manual"), ("random", "zero_shot"),
             ("adaptive", "zero_shot"), ("adaptive", "manual"), ("random", "manual")]


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def boot_ci(diff_by_task, B, seed, level):
    rng = np.random.default_rng(seed)
    tasks = sorted(diff_by_task)
    arrs = [np.asarray(diff_by_task[t], float) for t in tasks]
    n = sum(len(a) for a in arrs)
    point = sum(a.sum() for a in arrs) / n
    tot = np.zeros(B)
    for a in arrs:
        idx = rng.integers(0, len(a), size=(B, len(a)))
        tot += a[idx].sum(axis=1)
    stats = tot / n
    lo, hi = np.quantile(stats, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(point), float(lo), float(hi)


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def report(cfg, out):
    A = cfg["analysis"]
    seeds, tasks = cfg["replicate_seeds"], cfg["tasks"]
    test = [r for r in read_jsonl(os.path.join(out, "calls_test.jsonl")) if r["role"] == "target"]
    dev_calls = read_jsonl(os.path.join(out, "calls_dev.jsonl"))
    with open(os.path.join(out, "frozen_prompts.json")) as f:
        frozen = json.load(f)
    with open(os.path.join(out, "search_log.csv")) as f:
        slog = list(csv.DictReader(f))

    # correctness[(seed, task, cond)][item_id] -> record
    T = defaultdict(dict)
    for r in test:
        T[(r["seed"], r["task"], r["condition"])][r["item_id"]] = r
    for s in seeds:  # manual evaluated once; reuse
        for t in tasks:
            T[(s, t, "manual")] = T[(seeds[0], t, "manual")]

    res = {"config": cfg, "env": frozen.get("env"), "frozen_sha256": frozen.get("sha256"), "seeds": {}}
    for s in seeds:
        S = {"accuracy": {}, "per_task": {}, "contrasts": {}, "contrasts_strict": {}, "per_task_contrasts": {},
             "dev_test_gap": {}, "cost": {}, "prompts": {}}
        for c in CONDS:
            for field, tag in (("correct_lenient", "accuracy"), ("correct_strict", "accuracy_strict"), ("format_valid", "format_valid")):
                by_task = {t: [T[(s, t, c)][i][field] for i in sorted(T[(s, t, c)])] for t in tasks}
                pooled = [x for t in tasks for x in by_task[t]]
                S.setdefault(tag, {})[c] = {"k": int(sum(pooled)), "n": len(pooled), "acc": sum(pooled) / len(pooled)}
                for t in tasks:
                    S["per_task"].setdefault(t, {}).setdefault(c, {})[tag] = {"k": int(sum(by_task[t])), "n": len(by_task[t])}
        for field, key in (("correct_lenient", "contrasts"), ("correct_strict", "contrasts_strict")):
            for a, b in CONTRASTS:
                diff, bb, cc = {}, 0, 0
                for t in tasks:
                    ids = sorted(T[(s, t, a)])
                    da = [int(T[(s, t, a)][i][field]) for i in ids]
                    db = [int(T[(s, t, b)][i][field]) for i in ids]
                    diff[t] = [x - y for x, y in zip(da, db)]
                    bb += sum(1 for x, y in zip(da, db) if x and not y)
                    cc += sum(1 for x, y in zip(da, db) if y and not x)
                    if key == "contrasts":
                        pt, lo, hi = boot_ci({t: diff[t]}, A["bootstrap_resamples"], A["bootstrap_seed"], A["ci_level"])
                        S["per_task_contrasts"].setdefault(f"{a}-{b}", {})[t] = {"diff": pt, "lo": lo, "hi": hi}
                pt, lo, hi = boot_ci(diff, A["bootstrap_resamples"], A["bootstrap_seed"], A["ci_level"])
                S[key][f"{a}-{b}"] = {"diff": pt, "lo": lo, "hi": hi, "a_only_correct": bb, "b_only_correct": cc,
                                      "mcnemar_p": mcnemar_exact(bb, cc), "n": sum(len(v) for v in diff.values())}
        d = A["non_inferiority_delta"]
        h1 = S["contrasts"]["zero_shot-manual"]
        S["H1"] = {"delta": d, "lower_bound": h1["lo"], "non_inferior": h1["lo"] > -d}
        h2 = S["contrasts"]["adaptive-random"]
        S["H2"] = {"diff": h2["diff"], "lo": h2["lo"], "hi": h2["hi"], "supported": h2["lo"] > 0}

        # dev-test gap of the selected candidate
        for t in tasks:
            ch = frozen["choices"][f"{t}|{s}"]
            for c in ("zero_shot", "random", "adaptive"):
                recs = T[(s, t, c)].values()
                ta = sum(r["correct_lenient"] for r in recs) / len(recs)
                S["dev_test_gap"].setdefault(t, {})[c] = {"dev": ch[c]["dev_acc"], "test": ta, "gap": ch[c]["dev_acc"] - ta}
                S["prompts"].setdefault(t, {})[c] = ch[c]["instruction"]
            S["prompts"][t]["manual"] = ch["manual"]["instruction"]

        # search cost (dev side). Pool cost is charged to both random and adaptive.
        cost = {c: {"generator_calls": 0, "generator_tokens": 0, "dev_target_calls": 0, "dev_target_tokens": 0, "seconds": 0.0} for c in CONDS}
        for r in dev_calls:
            if r["seed"] != s or r.get("cached"):
                continue
            conds = {"pool": ["random", "adaptive"], "random": ["random"], "adaptive": ["adaptive"]}[r["condition"]]
            for c in conds:
                if r["role"] == "generator":
                    cost[c]["generator_calls"] += 1
                    cost[c]["generator_tokens"] += r["prompt_tokens"] + r["completion_tokens"]
                else:
                    cost[c]["dev_target_calls"] += 1
                    cost[c]["dev_target_tokens"] += r["prompt_tokens"] + r["completion_tokens"]
                cost[c]["seconds"] += r["seconds"]
        # zero-shot baseline: the generator call(s) that produced pool candidate 0 of each task, no dev evaluation
        firsts = {}
        for r in dev_calls:
            if r["seed"] == s and r["role"] == "generator" and r["condition"] == "pool":
                firsts.setdefault(r["task"], []).append(r)
        for t, recs in firsts.items():
            for r in recs:
                cost["zero_shot"]["generator_calls"] += 1
                cost["zero_shot"]["generator_tokens"] += r["prompt_tokens"] + r["completion_tokens"]
                cost["zero_shot"]["seconds"] += r["seconds"]
                if len(r["instruction"]) >= 10:
                    break
        for c in CONDS:
            cost[c]["search_tokens"] = cost[c]["generator_tokens"] + cost[c]["dev_target_tokens"]
            k = S["accuracy"][c]["k"]
            cost[c]["test_correct"] = k
        for a, b in (("adaptive", "random"), ("random", "zero_shot"), ("adaptive", "zero_shot")):
            dk = cost[a]["test_correct"] - cost[b]["test_correct"]
            dt = cost[a]["search_tokens"] - cost[b]["search_tokens"]
            cost[f"{a}_vs_{b}"] = {"extra_tokens": dt, "extra_correct": dk,
                                   "tokens_per_extra_correct": (dt / dk) if dk > 0 else None}
        S["cost"] = cost
        res["seeds"][str(s)] = S

    # best-so-far dev curve (search trace order)
    curves = defaultdict(list)
    for row in slog:
        curves[(row["task"], int(row["seed"]), row["condition"])].append(row)
    res["dev_curves"] = {}
    for (t, s, c) in list(curves):
        if c in ("random", "adaptive"):
            curves[(t, s, c)] = curves.get((t, s, "pool"), []) + curves[(t, s, c)]
    for (t, s, c), rows in curves.items():
        res["dev_curves"][f"{t}|{s}|{c}"] = [{"idx": int(r["idx"]), "dev_acc": float(r["dev_acc"]),
                                             "tokens": int(r["gen_tokens"]) + (0 if r["cache_hit"] == "True" else int(r["dev_target_tokens"]))} for r in rows]

    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    write_tables(res, cfg, out)
    try:
        figures(res, cfg, out)
    except Exception as e:
        print("figures skipped:", e)
    print(open(os.path.join(out, "tables.md")).read())


def pct(x):
    return f"{100 * x:.1f}"


def write_tables(res, cfg, out):
    s0 = str(cfg["primary_seed"])
    S = res["seeds"][s0]
    L = [f"# Results (primary seed {s0}; lenient parser unless stated)\n"]
    L.append("## Table A. Test accuracy, pooled over tasks\n")
    L.append("| Condition | Correct / n | Accuracy, % | Strict-parser accuracy, % | Format-valid, % |")
    L.append("|---|---|---|---|---|")
    for c in CONDS:
        a, st, fv = S["accuracy"][c], S["accuracy_strict"][c], S["format_valid"][c]
        L.append(f"| {c} | {a['k']} / {a['n']} | {pct(a['acc'])} | {pct(st['acc'])} | {pct(fv['acc'])} |")
    L.append("\n## Table B. Paired contrasts on test (95% stratified paired bootstrap)\n")
    L.append("| Contrast | Diff, pp | 95% CI, pp | Only A correct | Only B correct | McNemar exact p | Strict-parser diff, pp (95% CI) |")
    L.append("|---|---|---|---|---|---|---|")
    for k, v in S["contrasts"].items():
        w = S["contrasts_strict"][k]
        L.append(f"| {k} | {pct(v['diff'])} | [{pct(v['lo'])}, {pct(v['hi'])}] | {v['a_only_correct']} | {v['b_only_correct']} | {v['mcnemar_p']:.3f} | {pct(w['diff'])} [{pct(w['lo'])}, {pct(w['hi'])}] |")
    L.append(f"\nH1 (non-inferiority, delta = {pct(S['H1']['delta'])} pp): lower bound {pct(S['H1']['lower_bound'])} pp -> non-inferior = {S['H1']['non_inferior']}")
    L.append(f"H2 (adaptive > random): diff {pct(S['H2']['diff'])} pp [{pct(S['H2']['lo'])}, {pct(S['H2']['hi'])}] -> supported = {S['H2']['supported']}\n")
    L.append("## Table C. Per-task test accuracy, %\n")
    L.append("| Task | n | manual | zero_shot | random | adaptive | adaptive-random, pp [95% CI] |")
    L.append("|---|---|---|---|---|---|---|")
    for t, d in S["per_task"].items():
        accs = [pct(d[c]["accuracy"]["k"] / d[c]["accuracy"]["n"]) for c in CONDS]
        pc = S["per_task_contrasts"]["adaptive-random"][t]
        L.append(f"| {t} | {d['manual']['accuracy']['n']} | " + " | ".join(accs) + f" | {pct(pc['diff'])} [{pct(pc['lo'])}, {pct(pc['hi'])}] |")
    L.append("\n## Table D. Dev-test gap of the selected instruction, pp (dev - test)\n")
    L.append("| Task | zero_shot | random | adaptive |")
    L.append("|---|---|---|---|")
    for t, d in S["dev_test_gap"].items():
        L.append(f"| {t} | " + " | ".join(f"{pct(d[c]['dev'])} - {pct(d[c]['test'])} = {pct(d[c]['gap'])}" for c in ("zero_shot", "random", "adaptive")) + " |")
    L.append("\n## Table E. Search cost (all tasks, dev side)\n")
    L.append("| Condition | Generator calls | Generator tokens | Dev target calls | Dev target tokens | Total search tokens | GPU seconds |")
    L.append("|---|---|---|---|---|---|---|")
    for c in CONDS:
        v = S["cost"][c]
        L.append(f"| {c} | {v['generator_calls']} | {v['generator_tokens']} | {v['dev_target_calls']} | {v['dev_target_tokens']} | {v['search_tokens']} | {v['seconds']:.0f} |")
    for k in ("adaptive_vs_random", "random_vs_zero_shot", "adaptive_vs_zero_shot"):
        v = S["cost"][k]
        L.append(f"\n{k}: extra tokens {v['extra_tokens']}, extra correct test items {v['extra_correct']}, tokens per extra correct item {v['tokens_per_extra_correct']}")
    L.append("\n## Table F. Replicates (generator seeds): pooled test accuracy, %\n")
    L.append("| Seed | manual | zero_shot | random | adaptive | adaptive-random, pp [95% CI] | zero_shot-manual, pp [95% CI] |")
    L.append("|---|---|---|---|---|---|---|")
    for s, Sx in res["seeds"].items():
        ar, zm = Sx["contrasts"]["adaptive-random"], Sx["contrasts"]["zero_shot-manual"]
        L.append(f"| {s} | " + " | ".join(pct(Sx["accuracy"][c]["acc"]) for c in CONDS) +
                 f" | {pct(ar['diff'])} [{pct(ar['lo'])}, {pct(ar['hi'])}] | {pct(zm['diff'])} [{pct(zm['lo'])}, {pct(zm['hi'])}] |")
    L.append("\n## Table G. Frozen instructions (primary seed)\n")
    for t, d in S["prompts"].items():
        L.append(f"**{t}**\n")
        for c in CONDS:
            L.append(f"- {c}: {d[c]}")
        L.append("")
    with open(os.path.join(out, "tables.md"), "w") as f:
        f.write("\n".join(L))


def figures(res, cfg, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s0 = str(cfg["primary_seed"])
    S = res["seeds"][s0]
    fig, ax = plt.subplots(figsize=(3.5, 2.6), dpi=200)
    for c, m in zip(CONDS, "osD^"):
        x = S["cost"][c]["search_tokens"] / 1000
        y = 100 * S["accuracy"][c]["acc"]
        n = S["accuracy"][c]["n"]
        se = 100 * 1.96 * math.sqrt(S["accuracy"][c]["acc"] * (1 - S["accuracy"][c]["acc"]) / n)
        ax.errorbar(x, y, yerr=se, fmt=m, capsize=2, label=c, color="black", mfc="white" if c in ("manual", "random") else "black")
    ax.set_xlabel("Search cost, thousand tokens (generator + dev target)")
    ax.set_ylabel("Pooled test accuracy, %")
    ax.legend(fontsize=6, frameon=False)
    ax.tick_params(labelsize=6)
    ax.xaxis.label.set_size(7); ax.yaxis.label.set_size(7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_quality_vs_cost.png"))
    plt.close(fig)

    tasks = cfg["tasks"]
    fig, axes = plt.subplots(1, len(tasks), figsize=(7.2, 2.2), dpi=200, sharey=True)
    for ax, t in zip(np.atleast_1d(axes), tasks):
        for c, ls in (("random", "--"), ("adaptive", "-")):
            pts = res["dev_curves"].get(f"{t}|{s0}|{c}", [])
            xs, ys, cum, best = [], [], 0, 0
            for p in pts:
                cum += p["tokens"]; best = max(best, p["dev_acc"])
                xs.append(cum / 1000); ys.append(100 * best)
            ax.step(xs, ys, where="post", ls=ls, color="black", label=c)
        ax.set_title(t, fontsize=7)
        ax.set_xlabel("Cumulative search tokens, thousands", fontsize=6)
        ax.tick_params(labelsize=6)
    np.atleast_1d(axes)[0].set_ylabel("Best dev accuracy so far, %", fontsize=6)
    np.atleast_1d(axes)[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_dev_search_curves.png"))
    plt.close(fig)
