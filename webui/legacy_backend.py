"""The GPT-2-style MaxGPT models (1, 2, 3, 3.5) for the web UI: their prompt format and their
sampling loop. Kept out of app.py so both can be tested without Streamlit
(maxgpt-ultra/scripts/test_webui_backend.py).

Two things here differ from each model's own sample.py, on purpose:

  * The prompt ends with "ASSISTANT: ", with the space. The training text was
    "USER: ...\\nASSISTANT: reply", and the models' tokenizers learned the end of a question
    together with "ASSISTANT: " as one piece. Without the space the prompt ends in pieces the
    models never saw there, and the reply starts in the middle of a sentence ("capital of France
    is ..." where it should be "The capital of France is ...").
  * The repetition penalty reads the reply so far and not the prompt. Reading the prompt pushed
    down the user's own words, so a question about tea was answered about coffee.
"""
from __future__ import annotations

from typing import Generator

import torch

from ultra_backend import penalize_repeats

STOP_STRING = "USER:"


def render(history: list[dict], user_input: str) -> str:
    """The conversation as these models were trained to read it, ready for the reply."""
    parts = [f"USER: {t['user']}\nASSISTANT: {t['assistant']}\n" for t in history]
    parts.append(f"USER: {user_input}\nASSISTANT: ")
    return "".join(parts)


def render_chat(history: list[dict], user_input: str, tokenizer,
                context_window: int, max_new_tokens: int) -> tuple[str, int]:
    """render(), dropping the oldest turns until the prompt leaves room for the reply.
    Returns (prompt, turns dropped)."""
    budget = max(1, context_window - max_new_tokens)
    turns, dropped = list(history), 0
    while True:
        prompt = render(turns, user_input)
        if len(tokenizer.encode(prompt)) <= budget or not turns:
            return prompt, dropped
        turns.pop(0)
        dropped += 1


def stream(model, tokenizer, prompt: str, device: str, context_window: int, *,
           max_new_tokens: int, temperature: float, top_k: int | None,
           repetition_penalty: float = 1.2, repetition_window: int = 64,
           stop_string: str = STOP_STRING) -> Generator[str, None, None]:
    """Yield the reply piece by piece and stop when the model starts the user's next turn.
    The last few characters are held back until it is clear they are not the start of the
    stop string, so "USER:" never flashes on screen."""
    tokens = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    generated: list[int] = []
    decoded, shown = "", 0
    holdback = len(stop_string)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            window = tokens[:, -context_window:] if tokens.size(1) > context_window else tokens
            logits, _ = model(window)
            logits = penalize_repeats(logits[:, -1, :], generated, repetition_penalty, repetition_window)
            logits = logits / temperature
            if top_k is not None:
                top_values, _ = torch.topk(logits, top_k, dim=-1)
                logits = torch.where(logits < top_values[:, -1].unsqueeze(-1), float("-inf"), logits)
            next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
            tokens = torch.cat([tokens, next_token], dim=1)
            generated.append(int(next_token.item()))
            decoded = tokenizer.decode(generated)
            stop = decoded.find(stop_string)
            if stop >= 0:
                if stop > shown:
                    yield decoded[shown:stop]
                return
            safe = max(shown, len(decoded) - holdback)
            if safe > shown:
                yield decoded[shown:safe]
                shown = safe
    if shown < len(decoded):
        yield decoded[shown:]
