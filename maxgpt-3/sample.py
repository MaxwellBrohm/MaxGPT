import torch
from config import Config
from model import Transformer
from tokenizer import BPETokenizer

def generate(model, tokenizer, prompt, max_new_tokens, temperature, top_k, device,
             repetition_penalty=1.2, repetition_window=64):
    """
    Generate text by sampling tokens autoregressively.

    model: the trained Transformer
    tokenizer: trained BPETokenizer (loaded with merges/vocab)
    prompt: starting text (string)
    max_new_tokens: how many tokens to generate (in addition to the prompt)
    temperature: randomness knob (1.0 = default, lower = more focused)
    top_k: only consider top K candidates each step (e.g., 50)
    repetition_penalty: divide logits of recently-seen tokens by this factor before
                        sampling. >1.0 discourages repetition. 1.2 is mild, 1.5 is heavy.
                        Set to 1.0 to disable.
    repetition_window: only look at the last N tokens when deciding what's "recent"
    """

    model.eval()    # Make sure we're in eval mode

    # Encode the prompt → list of token IDs
    token_ids = tokenizer.encode(prompt)
    prompt_len = len(token_ids)   # the repetition penalty below counts only what comes after

    # Convert to tensor of shape (1, T) — batch size 1
    tokens = torch.tensor([token_ids], dtype=torch.long, device=device)

    context_window = model.context_window

    with torch.no_grad():    # We're not training, don't track gradients
        for _ in range(max_new_tokens):
            # If sequence is longer than context window, crop to last context_window tokens
            # (model can only see this many at once)
            if tokens.size(1) > context_window:
                input_tokens = tokens[:, -context_window:]
            else:
                input_tokens = tokens

            # Forward pass
            logits, _ = model(input_tokens)
            # logits shape: (1, T, vocab_size)

            # We only care about the LAST position's prediction
            # (what comes after the entire sequence so far)
            logits = logits[:, -1, :]    # shape: (1, vocab_size)

            # === REPETITION PENALTY ===
            # Look at last `repetition_window` tokens. For any token that appeared
            # in that window, modify its logit so it's less likely to be picked again.
            # Standard "HuggingFace-style" implementation: divide positive logits,
            # multiply negative logits — both push the value toward more-negative,
            # i.e., less likely after softmax.
            # This fixes the low-entropy loops where a small model gets stuck
            # repeating the same token over and over (e.g., "Bitcoin.com / Bitcoin.com").
            # Only the reply so far counts, never the prompt: counting the prompt pushed down the
            # user's own words, so a question about tea was answered about coffee. Changed
            # 2026-12-08; the evaluations in this folder were run before that (see the README).
            reply = tokens[0, prompt_len:]
            if repetition_penalty != 1.0 and reply.numel() > 0:
                recent = reply[-repetition_window:]
                unique_recent = torch.unique(recent)
                recent_logits = logits[0, unique_recent]
                penalized = torch.where(
                    recent_logits > 0,
                    recent_logits / repetition_penalty,
                    recent_logits * repetition_penalty,
                )
                logits[0, unique_recent] = penalized

            # Apply temperature scaling
            logits = logits / temperature

            # Apply top-k filtering: zero out all but top K
            if top_k is not None:
                top_values, _ = torch.topk(logits, top_k, dim=-1)
                # The smallest of the top K becomes our threshold
                threshold = top_values[:, -1].unsqueeze(-1)
                # Set everything below threshold to -infinity (so softmax gives them 0)
                logits = torch.where(logits < threshold, float("-inf"), logits)

            # Softmax → probabilities
            probs = torch.softmax(logits, dim=-1)

            # Sample one token from the distribution
            next_token = torch.multinomial(probs, num_samples=1)
            # shape: (1, 1)

            # Append to our sequence
            tokens = torch.cat([tokens, next_token], dim=1)
    
    # Decode back to text
    all_token_ids = tokens[0].tolist()    # remove batch dim
    text = tokenizer.decode(all_token_ids)
    return text

def main():
    config = Config()
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    
    # Load tokenizer
    tokenizer = BPETokenizer()
    tokenizer.load(config.data_dir + "/tokenizer.json")
    
    # Build model architecture (same as training)
    model = Transformer(
        vocab_size=config.vocab_size,
        context_window=config.context_window,
        hidden_dim=config.hidden_dim,
        num_heads=config.num_heads,
        num_blocks=config.num_blocks,
    )
    
    # Load trained weights
    # weights_only=False because checkpoint contains the Config dataclass, not just weights.
    # Safe because we created the file ourselves.
    checkpoint = torch.load(config.checkpoint_dir + "/final.pt", map_location=device, weights_only=False)
    state_dict = checkpoint["model_state"]
    # Strip torch.compile's "_orig_mod." prefix if the checkpoint was saved from a
    # compiled model. (train.py's older code didn't strip it on save, so existing
    # final.pt files have prefixed keys. This .replace() is a no-op if not present.)
    state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model = model.to(device)
    
    print(f"Loaded model from step {checkpoint['step']}")
    print("Chat with MaxGPT-3. Type 'quit' to exit.\n")
    
    # Simple chat loop
    while True:
        user_input = input("USER: ")
        if user_input.strip().lower() in ["quit", "exit"]:
            break
        
        # Format prompt in the same format as training data. The space after "ASSISTANT:" matters:
        # the training text was "ASSISTANT: reply", and the tokenizer learned the end of a question
        # together with "ASSISTANT: " as one piece. Without the space the prompt ends in pieces the
        # model never saw there and the reply starts in the middle of a sentence (fixed 2026-12-08).
        prompt = f"USER: {user_input}\nASSISTANT: "
        
        # Generate
        full_text = generate(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=200,
            temperature=0.8,
            top_k=50,
            device=device,
        )
        
        # full_text contains both the prompt and the generated text
        # Extract just the new part (after the prompt)
        generated = full_text[len(prompt):]
        
        # Optionally stop at next "USER:" since our format puts user turns there
        if "USER:" in generated:
            generated = generated.split("USER:")[0]
        
        print(f"ASSISTANT: {generated}\n")

if __name__ == "__main__":
    main()