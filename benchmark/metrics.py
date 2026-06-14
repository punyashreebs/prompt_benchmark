import pandas as pd

def compute_metrics(results: list) -> pd.DataFrame:
    """
    Takes raw results list and returns a summary DataFrame
    grouped by strategy.
    """
    df = pd.DataFrame(results)

    summary = df.groupby("strategy").agg(
        total_samples      = ("correct", "count"),
        correct            = ("correct", "sum"),
        accuracy           = ("correct", "mean"),
        avg_latency_ms     = ("latency_ms", "mean"),
        avg_input_tokens   = ("input_tokens", "mean"),
        avg_output_tokens  = ("output_tokens", "mean"),
        avg_total_tokens   = ("total_tokens", "mean")
    ).reset_index()

    summary["accuracy"] = (summary["accuracy"] * 100).round(2)
    summary["avg_latency_ms"] = summary["avg_latency_ms"].round(2)
    summary["avg_total_tokens"] = summary["avg_total_tokens"].round(1)

    return summary
