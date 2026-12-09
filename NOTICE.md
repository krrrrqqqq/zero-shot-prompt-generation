# Third-party data and models

- `runs/main/splits.json` and the files in `results/` contain items from BIG-Bench Hard
  (M. Suzgun et al., 2023; https://github.com/suzgunmirac/BIG-Bench-Hard), distributed under the MIT licence.
  BBH is derived from BIG-bench (Srivastava et al., 2023, Apache 2.0). The BBH files carry a canary string;
  please do not use these files as training data.
- Model outputs in `results/calls_*.jsonl` were produced by Qwen/Qwen2.5-1.5B-Instruct (generator) and
  HuggingFaceTB/SmolLM2-1.7B-Instruct (target), both released under Apache 2.0. Weights are not included.
