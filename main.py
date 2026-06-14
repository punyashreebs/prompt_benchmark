import json
import os
import pandas as pd
from tqdm import tqdm
import time

from prompts.templates import get_prompt, get_all_strategies
from benchmark.runner import run_prompt
from benchmark.evaluator import extract_label, evaluate
from benchmark.metrics import compute_metrics

# ── Load dataset ──────────────────────────────────────────
with open("data/dataset.json", "r") as f:
    dataset = json.load(f)

strategies = get_all_strategies()
all_results = []

print("\n🚀 Starting benchmark...\n")

# ── Run all strategies over all samples ───────────────────
for strategy in strategies:
    print(f"▶ Running strategy: {strategy.upper()}")

    for sample in tqdm(dataset, desc=f"  {strategy}"):
        prompt   = get_prompt(strategy, sample["text"])
        result   = run_prompt(prompt)
        predicted = extract_label(result["output"], strategy)
        correct   = evaluate(predicted, sample["label"])

        all_results.append({
            "strategy"      : strategy,
            "id"            : sample["id"],
            "text"          : sample["text"],
            "true_label"    : sample["label"],
            "predicted"     : predicted,
            "correct"       : correct,
            "raw_output"    : result["output"],
            "latency_ms"    : result["latency_ms"],
            "input_tokens"  : result["input_tokens"],
            "output_tokens" : result["output_tokens"],
            "total_tokens"  : result["total_tokens"]
        })

        time.sleep(0.5)   # avoid hitting rate limits

    print(f"   ✅ Done\n")

# ── Save raw results ──────────────────────────────────────
os.makedirs("results", exist_ok=True)

raw_df = pd.DataFrame(all_results)
raw_df.to_csv("results/raw_results.csv", index=False)
print("💾 Raw results saved to results/raw_results.csv")

# ── Compute and display summary ───────────────────────────
summary_df = compute_metrics(all_results)
summary_df.to_csv("results/summary.csv", index=False)

print("\n📊 Benchmark Summary:")
print("=" * 70)
print(summary_df.to_string(index=False))
print("=" * 70)
print("\n💾 Summary saved to results/summary.csv")
print("\n✅ Benchmark complete! Run the dashboard next: streamlit run dashboard/app.py")