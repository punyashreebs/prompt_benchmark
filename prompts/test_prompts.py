from templates import get_prompt, get_all_strategies

sample_text = "Terrible experience. The item broke after one day."

for strategy in get_all_strategies():
    print(f"\n{'='*60}")
    print(f"STRATEGY: {strategy.upper()}")
    print('='*60)
    print(get_prompt(strategy, sample_text))