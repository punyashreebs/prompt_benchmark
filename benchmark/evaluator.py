import re

def extract_label(output: str, strategy: str) -> str:
    output_clean = output.lower().strip()

    if strategy == "chain_of_thought":
        # Try to find the LAST occurrence of final sentiment
        matches = re.findall(r"final sentiment:\s*(positive|negative|neutral)", output_clean)
        if matches:
            return matches[-1]  # take the last one in case model repeats it

    # For zero_shot and few_shot — find first valid label
    for label in ["positive", "negative", "neutral"]:
        if re.search(rf"\b{label}\b", output_clean):
            return label

    return "unknown"


def evaluate(predicted: str, actual: str) -> bool:
    return predicted.strip().lower() == actual.strip().lower()