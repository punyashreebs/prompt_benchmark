def get_prompt(strategy: str, text: str) -> str:
    """
    Returns a prompt string based on the chosen strategy.
    Strategies: 'zero_shot', 'few_shot', 'chain_of_thought'
    """

    if strategy == "zero_shot":
        return f"""Classify the sentiment of the following text.
Reply with exactly one word: positive, negative, or neutral.

Text: {text}
Sentiment:"""

    elif strategy == "few_shot":
        return f"""Classify the sentiment of the following text.
Reply with exactly one word: positive, negative, or neutral.

Here are some examples:

Text: "The product exceeded all my expectations. Absolutely love it!"
Sentiment: positive

Text: "Terrible experience. The item broke after one day."
Sentiment: negative

Text: "It works as described. Nothing special."
Sentiment: neutral

Text: "Worst purchase I have ever made. Complete waste of money."
Sentiment: negative

Text: "Really happy with this purchase. Great value for money."
Sentiment: positive

Now classify this:
Text: {text}
Sentiment:"""

    elif strategy == "chain_of_thought":
        return f"""Classify the sentiment of this product review as positive, negative, or neutral.

Rules:
- positive = clearly happy, satisfied, recommending
- negative = clearly unhappy, disappointed, complaining  
- neutral = factual, neither happy nor unhappy, just describing

Think briefly, then end with EXACTLY this line (nothing after it):
Final sentiment: positive
OR Final sentiment: negative  
OR Final sentiment: neutral

Review: {text}

My reasoning and final answer:"""

    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def get_all_strategies():
    return ["zero_shot", "few_shot", "chain_of_thought"]