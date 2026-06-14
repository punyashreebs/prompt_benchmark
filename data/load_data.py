import json

def load_dataset(path="data/dataset.json"):
    with open(path, "r") as f:
        data = json.load(f)
    print(f"✅ Loaded {len(data)} samples")
    print(f"   Positive: {sum(1 for d in data if d['label'] == 'positive')}")
    print(f"   Negative: {sum(1 for d in data if d['label'] == 'negative')}")
    print(f"   Neutral:  {sum(1 for d in data if d['label'] == 'neutral')}")
    return data

if __name__ == "__main__":
    load_dataset()