# Faithfulness over Accuracy: Rethinking KV Cache Compression

Code and paper for "Faithfulness over Accuracy: Rethinking KV Cache Compression" (2026).

## Setup

```bash
pip install -r requirements.txt
python download_data.py          # downloads LongBench tasks to lb_data_raw/data/
```

Models (`meta-llama/Llama-3.1-8B`, `mistralai/Mistral-7B-v0.3`, and their Instruct
variants) are loaded from HuggingFace on first use; set `HF_TOKEN` if needed.

## Reproducing results

### WTV and F_out faithfulness (base models)

```bash
python kl_faith_eval_ystar.py --model meta-llama/Llama-3.1-8B \
    --output lb_results_base/tv_llama_f65.json
```

### Ground-truth accuracy

```bash
python gt_eval_compression.py --model meta-llama/Llama-3.1-8B \
    --output_dir lb_results_base/gt_snapkv_rerotated
```

### Instruct model (absolute token budgets)

```bash
python kl_faith_eval_instruct.py --model meta-llama/Llama-3.1-8B-Instruct \
    --budget 256 --output lb_results_base/tv_instruct_llama_b256.json

python gt_eval_instruct.py --model meta-llama/Llama-3.1-8B-Instruct \
    --budget 256 --output_dir lb_results_base/gt_instruct_llama_b256
```

### Synthetic gap-structure analysis

```bash
python gap_structure_eval.py --output lb_results_base/gap_structure.json
```

### Per-step WTV trajectory

```bash
python perStep_kl_eval.py --output lb_results_base/perstep_kl_rerotated.json
```

### Timing

```bash
python time_kvpress.py --model meta-llama/Llama-3.1-8B
python time_instruct.py --model meta-llama/Llama-3.1-8B-Instruct --budgets 256,1024
```

### Long-running jobs

`queue_runner.sh` runs jobs from `lb_results_base/queue.txt` sequentially:

```bash
bash queue_runner.sh &
```

## Compiling the paper

```bash
xelatex paper_wtv.tex && bibtex paper_wtv && xelatex paper_wtv.tex && xelatex paper_wtv.tex
```

Requires XeLaTeX with `fontspec`, `unicode-math`, and standard LaTeX packages.

## Files

| File | Purpose |
|---|---|
| `paper_wtv.tex` | Paper source |
| `kl_faith_eval_ystar.py` | WTV + F_out faithfulness eval (base models) |
| `kl_faith_eval_instruct.py` | WTV + F_out eval for instruction-tuned models |
| `kl_faith_eval.py` | Shared configs and method definitions |
| `gt_eval_compression.py` | Ground-truth LongBench accuracy (base models) |
| `gt_eval_instruct.py` | Ground-truth accuracy (instruct models) |
| `longbench_eval.py` | Scoring functions (F1, ROUGE-L, etc.) |
| `gap_structure_eval.py` | Synthetic gap-structure analysis (§6.3) |
| `perStep_kl_eval.py` | Per-step WTV trajectory (§6) |
| `time_kvpress.py` | TTFT/TPT timing, base models |
| `time_instruct.py` | TTFT/TPT timing, instruct models |
| `time_full_prefill.py` | Full-context timing baseline |
| `llama_pruned.py` | Custom attention patching (legacy PCFG path) |
| `head_filter.py` | Per-head KV filtering support |
| `download_data.py` | Download LongBench tasks from HuggingFace |
| `queue_runner.sh` | Sequential job queue runner |
