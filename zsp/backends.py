"""Model backends. Every call is logged with token counts and wall time.

HFBackend runs a local Hugging Face checkpoint. MockBackend is a
deterministic stand-in used only to test the pipeline end to end; its
outputs have no scientific meaning.
"""
import hashlib
import json
import random
import time


class CallLog:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "a")

    def write(self, rec):
        self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.f.flush()


class HFBackend:
    def __init__(self, model_id, dtype="float16", revision=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dt = getattr(torch, dtype)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if dev == "cpu":
            dt = torch.float32
        import transformers
        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        dkw = {"dtype": dt} if (major, minor) >= (4, 56) else {"torch_dtype": dt}
        self.model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, **dkw).to(dev)
        self.model.eval()
        self.device = dev
        try:
            from huggingface_hub import HfApi
            self.revision = HfApi().model_info(model_id, revision=revision).sha
        except Exception:
            self.revision = revision or "unknown"

    def _render(self, user_msg):
        return self.tok.apply_chat_template(
            [{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True)

    def generate(self, user_msgs, decoding, seed=None):
        torch = self.torch
        texts = [self._render(m) for m in user_msgs]
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        kw = dict(max_new_tokens=decoding["max_new_tokens"], do_sample=decoding.get("do_sample", False),
                  pad_token_id=self.tok.pad_token_id)
        if kw["do_sample"]:
            kw.update(temperature=decoding["temperature"], top_p=decoding["top_p"])
        else:
            kw.update(temperature=None, top_p=None, top_k=None)
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(**enc, **kw)
        dt = time.time() - t0
        gen = out[:, enc["input_ids"].shape[1]:]
        res = []
        for i in range(len(user_msgs)):
            ids = gen[i]
            n_out = int((ids != self.tok.pad_token_id).sum())
            res.append({
                "text": self.tok.decode(ids, skip_special_tokens=True),
                "prompt_tokens": int(enc["attention_mask"][i].sum()),
                "completion_tokens": n_out,
                "seconds": dt / len(user_msgs),
            })
        return res


class MockBackend:
    """Deterministic fake model for pipeline tests only."""

    def __init__(self, role):
        self.role = role
        self.model_id = f"mock-{role}"
        self.revision = "mock"

    def generate(self, user_msgs, decoding, seed=None):
        res = []
        for m in user_msgs:
            h = int(hashlib.md5((m + str(seed)).encode()).hexdigest(), 16)
            rng = random.Random(h)
            if self.role == "generator":
                verbs = ["Solve", "Work out", "Carefully evaluate", "Think step by step and determine"]
                tails = ["Reply with only the answer.", "Give just the final answer.",
                         "Answer briefly.", "Explain your reasoning, then answer."]
                text = f"{rng.choice(verbs)} the task described. {rng.choice(tails)}"
            else:
                text = self._answer(m, rng)
            res.append({"text": text, "prompt_tokens": len(m.split()), "completion_tokens": len(text.split()),
                        "seconds": 0.0})
        return res

    @staticmethod
    def _answer(m, rng):
        # quality depends weakly on the instruction wording, to exercise selection
        instr = m.split("\n\nQuestion:")[0]
        q = m.split("Question:")[1]
        skill = 0.45 + (int(hashlib.md5(instr.encode()).hexdigest(), 16) % 30) / 100
        truth = MockBackend.oracle(q)
        if truth is None:
            return "I am not sure."
        wrong = {"True": "False", "False": "True", "Yes": "No", "No": "Yes"}.get(truth, str(int(truth) + 1) if truth.isdigit() else truth)
        ans = truth if rng.random() < skill else wrong
        return ans if "only" in instr or "just" in instr else f"The answer is {ans}."

    @staticmethod
    def oracle(q):
        q = q.replace("\nAnswer:", "").strip()
        if q.endswith(" is"):
            try:
                return str(eval(q[:-3]))
            except Exception:
                return None
        return MockBackend.ORACLE.get(q)

    ORACLE = {}
