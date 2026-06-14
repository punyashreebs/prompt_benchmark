import os
import time
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def run_prompt(prompt: str, model: str = "llama-3.3-70b-versatile") -> dict:
    """
    Sends a single prompt to Groq and returns the response + metadata.
    """
    start = time.time()

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,        # deterministic output for benchmarking
        max_tokens=200
    )

    end = time.time()

    return {
        "output": response.choices[0].message.content.strip(),
        "latency_ms": round((end - start) * 1000, 2),
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens
    }