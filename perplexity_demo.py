"""
perplexity_demo.py — Compute per-token perplexity and burstiness for AI text detection.
Companion code for "On Detecting AI Writing" blog post.

Requirements:
    pip install transformers torch

Usage:
    python perplexity_demo.py
    python perplexity_demo.py --text "Your custom text here"
    python perplexity_demo.py --file myessay.txt
"""

import argparse
import math
import statistics
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer


# ── Model setup ──────────────────────────────────────────────────
MODEL_NAME = "gpt2"

def load_model():
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
    model.eval()
    return tokenizer, model


# ── Perplexity ───────────────────────────────────────────────────
def compute_perplexity(text: str, tokenizer, model) -> dict:
    """
    Compute overall perplexity and per-token log-probabilities
    using GPT-2 as the reference model.

    Perplexity = exp( -1/N * Σ log P(x_i | x_<i) )

    Lower perplexity → more predictable → more likely AI.
    """
    tokens = tokenizer.encode(text, return_tensors="pt")
    n_tokens = tokens.shape[1]

    with torch.no_grad():
        outputs = model(tokens, labels=tokens)
        loss = outputs.loss.item()
        logits = outputs.logits

    # Per-token log-probabilities
    shift_logits = logits[:, :-1, :]
    shift_labels = tokens[:, 1:]
    log_probs = torch.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs.gather(
        2, shift_labels.unsqueeze(-1)
    ).squeeze(-1)[0]

    token_strings = [tokenizer.decode([t]) for t in tokens[0][1:]]

    perplexity = math.exp(loss)

    return {
        "perplexity": round(perplexity, 2),
        "avg_log_prob": round(-loss, 4),
        "n_tokens": n_tokens,
        "tokens": [
            {"token": tok.strip() or repr(tok), "log_prob": round(lp.item(), 4)}
            for tok, lp in zip(token_strings, token_log_probs)
        ],
    }


# ── Burstiness ───────────────────────────────────────────────────
def compute_burstiness(text: str) -> dict:
    """
    Compute burstiness as the coefficient of variation of sentence lengths.
    Higher burstiness → more varied rhythm → more likely human.
    """
    # Simple sentence splitting on . ! ?
    import re
    sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
    lengths = [len(s.split()) for s in sentences]

    if len(lengths) < 2:
        return {"burstiness": 0.0, "sentence_lengths": lengths, "n_sentences": len(lengths)}

    mean_len = statistics.mean(lengths)
    std_len = statistics.stdev(lengths)
    cv = std_len / mean_len if mean_len > 0 else 0.0

    return {
        "burstiness": round(cv, 4),
        "mean_sentence_length": round(mean_len, 1),
        "std_sentence_length": round(std_len, 1),
        "sentence_lengths": lengths,
        "n_sentences": len(lengths),
    }


# ── Simple classifier ────────────────────────────────────────────
def simple_verdict(perplexity: float, burstiness: float) -> str:
    """
    A naive threshold-based classifier for demonstration.
    Real detectors use learned decision boundaries.
    """
    # These thresholds are illustrative, not production-grade
    if perplexity < 40 and burstiness < 0.3:
        return "Likely AI-generated"
    elif perplexity > 100 and burstiness > 0.5:
        return "Likely human-written"
    else:
        return "Uncertain / borderline"


# ── Display ──────────────────────────────────────────────────────
def display_token_heatmap(tokens, top_n=30):
    """Show tokens colored by surprise level."""
    print("\n  Token-level surprise (first {} tokens):".format(min(top_n, len(tokens))))
    print("  " + "─" * 56)
    for t in tokens[:top_n]:
        lp = t["log_prob"]
        # Color coding
        if lp > -2.0:
            label = "LOW "  # very predictable
        elif lp > -5.0:
            label = "MED "
        else:
            label = "HIGH"  # surprising
        bar_len = max(1, int(abs(lp) * 3))
        bar = "█" * min(bar_len, 30)
        print(f"    {label}  {t['token']:<15s}  logP={lp:>7.3f}  {bar}")


def analyze_text(text: str, label: str, tokenizer, model):
    """Run full analysis pipeline on a text."""
    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print(f"{'=' * 60}")

    # Preview
    preview = text[:120] + ("..." if len(text) > 120 else "")
    print(f"  Text: \"{preview}\"")

    # Perplexity
    ppl = compute_perplexity(text, tokenizer, model)
    print(f"\n  Perplexity:     {ppl['perplexity']}")
    print(f"  Avg log-prob:   {ppl['avg_log_prob']}")
    print(f"  Token count:    {ppl['n_tokens']}")

    # Burstiness
    burst = compute_burstiness(text)
    print(f"\n  Burstiness (CV): {burst['burstiness']}")
    print(f"  Sentences:       {burst['n_sentences']}")
    print(f"  Sentence lens:   {burst['sentence_lengths']}")
    print(f"  Mean ± SD:       {burst['mean_sentence_length']} ± {burst['std_sentence_length']}")

    # Verdict
    verdict = simple_verdict(ppl["perplexity"], burst["burstiness"])
    print(f"\n  ► Naive verdict: {verdict}")

    # Token heatmap
    display_token_heatmap(ppl["tokens"])

    return ppl, burst


# ── Main ─────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="AI text detection demo")
    parser.add_argument("--text", type=str, help="Text to analyze")
    parser.add_argument("--file", type=str, help="File to analyze")
    args = parser.parse_args()

    print("Loading GPT-2 model...")
    tokenizer, model = load_model()
    print("Model loaded.\n")

    if args.text:
        analyze_text(args.text, "User-provided text", tokenizer, model)
        return

    if args.file:
        with open(args.file, "r") as f:
            text = f.read()
        analyze_text(text, f"File: {args.file}", tokenizer, model)
        return

    # Default: compare AI-like vs human-like samples
    ai_text = (
        "The impact of climate change on global agriculture is a significant "
        "concern for policymakers and researchers worldwide. Rising temperatures "
        "and changing precipitation patterns are expected to affect crop yields "
        "in many regions. Adaptation strategies include developing drought-resistant "
        "crop varieties, improving irrigation infrastructure, and implementing "
        "sustainable farming practices. International cooperation will be essential "
        "to address the challenges posed by a changing climate."
    )

    human_text = (
        "Look, I know everyone keeps saying the farms are in trouble. And yeah, "
        "they probably are. But my uncle's been growing corn since '84 and he says "
        "the real problem isn't the heat — it's the banks. They won't lend to small "
        "operations anymore. So you've got families who've worked the land for three "
        "generations and they can't get a loan for seed. That's not climate change. "
        "That's policy. And don't get me started on the water rights mess in the "
        "valley. Last summer? Absolute chaos."
    )

    mixed_text = (
        "Climate change presents significant challenges for modern agriculture. "
        "But honestly, the numbers don't tell the whole story. My neighbor lost "
        "his entire peach crop last April — not because of warming trends, but "
        "because a freak late frost hit after two weeks of 80-degree weather. "
        "Adaptation strategies must account for increased climate variability "
        "and extreme weather events."
    )

    ppl_ai, burst_ai = analyze_text(ai_text, "SAMPLE 1: AI-like text", tokenizer, model)
    ppl_hu, burst_hu = analyze_text(human_text, "SAMPLE 2: Human-like text", tokenizer, model)
    ppl_mx, burst_mx = analyze_text(mixed_text, "SAMPLE 3: Mixed text", tokenizer, model)

    # Summary comparison
    print(f"\n{'=' * 60}")
    print("  COMPARISON SUMMARY")
    print(f"{'=' * 60}")
    print(f"  {'Sample':<20s}  {'PPL':>8s}  {'Burst':>8s}  {'Verdict'}")
    print(f"  {'─'*20}  {'─'*8}  {'─'*8}  {'─'*25}")
    for label, p, b in [
        ("AI-like", ppl_ai, burst_ai),
        ("Human-like", ppl_hu, burst_hu),
        ("Mixed", ppl_mx, burst_mx),
    ]:
        v = simple_verdict(p["perplexity"], b["burstiness"])
        print(f"  {label:<20s}  {p['perplexity']:>8.1f}  {b['burstiness']:>8.4f}  {v}")

    print(f"\n  Perplexity ratio (human / AI): {ppl_hu['perplexity'] / ppl_ai['perplexity']:.1f}x")
    print(f"  Burstiness ratio (human / AI): {burst_hu['burstiness'] / max(burst_ai['burstiness'], 0.001):.1f}x")
    print()


if __name__ == "__main__":
    main()
