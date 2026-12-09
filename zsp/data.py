"""Load BBH task files and make a stratified dev/test split.

The split is stratified by (family, label) so that dev and test share the
composition of each task. Test ids are written once, hashed, and the hash
is checked before every test evaluation ("sealed test").
"""
import hashlib
import json
import os
import random
import urllib.request
from collections import defaultdict

from .tasks import TASKS


def load_bbh(task, cfg, data_dir):
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, f"{task}.json")
    if not os.path.exists(path):
        url = cfg["bbh_url"].format(task=task)
        urllib.request.urlretrieve(url, path)
    with open(path, "rb") as f:
        raw = f.read()
    sha = hashlib.sha256(raw).hexdigest()
    ex = json.loads(raw)["examples"]
    spec = TASKS[task]
    items = []
    for i, e in enumerate(ex):
        items.append({
            "id": f"{task}-{i:04d}",
            "task": task,
            "input": e["input"],
            "target": spec["normalize_target"](e["target"]),
            "family": spec["family"](e["input"]),
        })
    return items, sha


def stratified_split(items, n_dev, n_test, seed):
    rng = random.Random(seed)
    strata = defaultdict(list)
    for it in items:
        strata[(it["family"], it["target"])].append(it)
    for k in sorted(strata):
        rng.shuffle(strata[k])
    n = len(items)
    keys = sorted(strata)
    # proportional allocation with largest-remainder rounding
    def alloc(total):
        quotas = {k: total * len(strata[k]) / n for k in keys}
        base = {k: int(q) for k, q in quotas.items()}
        rest = total - sum(base.values())
        for k in sorted(keys, key=lambda k: quotas[k] - base[k], reverse=True)[:rest]:
            base[k] += 1
        return base
    a_dev, a_test = alloc(n_dev), alloc(n_test)
    dev, test = [], []
    for k in keys:
        pool = strata[k]
        nd, nt = a_dev[k], a_test[k]
        if nd + nt > len(pool):
            nt = max(0, len(pool) - nd)
        dev += pool[:nd]
        test += pool[nd:nd + nt]
    # top up if a small stratum ran short
    used = {it["id"] for it in dev + test}
    spare = [it for it in items if it["id"] not in used]
    rng.shuffle(spare)
    while len(test) < n_test and spare:
        test.append(spare.pop())
    dev.sort(key=lambda it: it["id"])
    test.sort(key=lambda it: it["id"])
    return dev, test


def seal(test_ids, path):
    blob = json.dumps(sorted(test_ids)).encode()
    h = hashlib.sha256(blob).hexdigest()
    with open(path, "w") as f:
        json.dump({"test_ids": sorted(test_ids), "sha256": h}, f, indent=1)
    return h


def check_seal(test_ids, path):
    with open(path) as f:
        d = json.load(f)
    h = hashlib.sha256(json.dumps(sorted(test_ids)).encode()).hexdigest()
    if h != d["sha256"] or sorted(test_ids) != d["test_ids"]:
        raise RuntimeError("Sealed test ids changed: refusing to evaluate on test.")
    return h
