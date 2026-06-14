import json
import os
from dotenv import load_dotenv
from groq import Groq
from prompts.templates import get_prompt
from benchmark.evaluator import extract_label

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

with open("data/dataset.json") as f:
    dataset = json.load(f)

# Test just 3 neutral samples
neutral_samples = [d for d in dataset if d["label"] == "neutral"][:3]

for sample in neutral_samples:
    prompt = get_prompt("chain_of_thought", sample["text"])
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=300
    )
    raw = response.choices[0].message.content.strip()
    extracted = extract_label(raw, "chain_of_thought")

    print(f"\nText: {sample['text']}")
    print(f"True label: {sample['label']}")
    print(f"Extracted: {extracted}")
    print(f"Raw output:\n{raw}")
    print("-" * 60)