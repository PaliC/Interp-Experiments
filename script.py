"""
RLM vs Standard LM: SAE Feature Activation Diff Analysis
=========================================================
Compare SAE feature activations between a standard LM prompt and an
RLM-scaffolded prompt on a needle-in-the-haystack task using Gemma 2 9B-IT
with Gemma Scope SAEs.

Usage:
    python rlm_sae_diff.py [--num_lines 500] [--seed 42] [--layer 20] [--width 16k] [--topk 10]
"""

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import argparse
import random
import textwrap

import numpy as np
import pandas as pd
import plotly.express as px
import torch
from sae_lens import SAE, HookedSAETransformer
import dotenv
import huggingface_hub

dotenv.load_dotenv()
huggingface_hub.login(token=os.getenv("HF_TOKEN"))


# ---------------------------------------------------------------------------
# RLM System Prompt (from alexzhang13/rlm @ ee149fc)
# ---------------------------------------------------------------------------
RLM_SYSTEM_PROMPT = textwrap.dedent("""\
You are tasked with answering a query with associated context. You can access, \
transform, and analyze this context interactively in a REPL environment that can \
recursively query sub-LLMs, which you are strongly encouraged to use as much as \
possible. You will be queried iteratively until you provide a final answer.

The REPL environment is initialized with:
1. A `context` variable that contains extremely important information about your query.
2. A `llm_query` function that allows you to query an LLM (that can handle around 500K chars) inside your REPL environment.
3. A `llm_query_batched` function that allows you to query multiple prompts concurrently: `llm_query_batched(prompts: List[str]) -> List[str]`.
4. A `SHOW_VARS()` function that returns all variables you have created in the REPL.
5. The ability to use `print()` statements to view the output of your REPL code and continue your reasoning.

You will only be able to see truncated outputs from the REPL environment, so you \
should use the query LLM function on variables you want to analyze.

When you want to execute Python code in the REPL environment, wrap it in triple \
backticks with 'repl' language identifier.

IMPORTANT: When you are done, you MUST provide a final answer inside a FINAL function. \
You have two options:
1. Use FINAL(your final answer here) to provide the answer directly
2. Use FINAL_VAR(variable_name) to return a variable you have created in the REPL

Think step by step carefully, plan, and execute this plan immediately in your response.
""")


# ---------------------------------------------------------------------------
# Needle-in-the-Haystack generator (adapted from rlm-minimal/main.py)
# ---------------------------------------------------------------------------
def generate_niah_prompt(
    num_lines: int = 500, seed: int = 42
) -> tuple[str, str, str]:
    """Returns (context_str, query_str, ground_truth_answer)."""
    random.seed(seed)
    answer = str(random.randint(1_000_000, 9_999_999))

    words = ["blah", "random", "text", "data", "content", "information", "sample"]
    lines = []
    for _ in range(num_lines):
        n = random.randint(3, 8)
        lines.append(" ".join(random.choice(words) for _ in range(n)))

    magic_pos = random.randint(num_lines // 3, 2 * num_lines // 3)
    lines[magic_pos] = f"The magic number is {answer}"

    return "\n".join(lines), "I'm looking for a magic number. What is it?", answer


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------
def build_standard_prompt(context: str, query: str) -> str:
    return f"Context:\n{context}\n\nQuestion: {query}"


def build_rlm_prompt(context: str, query: str) -> str:
    user_turn = (
        "You have not interacted with the REPL environment or seen your prompt / "
        "context yet. Your next action should be to look through and figure out how "
        "to answer the prompt, so don't just provide a final answer yet.\n\n"
        f'Think step-by-step on what to do using the REPL environment (which contains '
        f'the context) to answer the original prompt: "{query}".\n\n'
        "Continue using the REPL environment, which has the `context` variable, "
        "and querying sub-LLMs by writing to ```repl``` tags, and determine your "
        "answer. Your next action:"
    )
    return f"{RLM_SYSTEM_PROMPT}\n{user_turn}\n\nContext:\n{context}\n\nQuestion: {query}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(args):
    print(f"[*] CUDA device: {torch.cuda.get_device_name(0)}")
    print(f"[*] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # --- Generate prompts ---
    context, query, ground_truth = generate_niah_prompt(args.num_lines, args.seed)
    print(f"[*] NIAH: {args.num_lines} lines, ground truth = {ground_truth}")

    standard_prompt = build_standard_prompt(context, query)
    rlm_prompt = build_rlm_prompt(context, query)

    print(f"[*] Standard prompt tokens (approx): {len(standard_prompt) // 4}")
    print(f"[*] RLM prompt tokens (approx):      {len(rlm_prompt) // 4}")

    # --- Load model ---
    print("[*] Loading Gemma 2 9B-IT...")
    model = HookedSAETransformer.from_pretrained_no_processing(
        "gemma-2-9b-it", device="cuda", dtype="bfloat16"
    )

    # --- Load SAE ---
    sae_release = "gemma-scope-9b-it-res-canonical"
    sae_id = f"layer_{args.layer}/width_{args.width}/canonical"
    print(f"[*] Loading SAE: {sae_release} / {sae_id}")

    sae = SAE.from_pretrained(
        release=sae_release, sae_id=sae_id, device="cuda"
    )

    cache_key = f"blocks.{args.layer}.hook_resid_post.hook_sae_acts_post"
    print(f"[*] Cache key: {cache_key}")

    # --- Run both prompts ---
    prompts = [standard_prompt, rlm_prompt]
    print("[*] Running forward pass with SAE cache...")

    with torch.no_grad():
        _, cache = model.run_with_cache_with_saes(
            prompts,
            saes=[sae],
            names_filter=lambda name: "sae" in name,
        )

    sae_keys = [(k, v.shape) for k, v in cache.items() if "sae" in k]
    print(f"[*] Cached SAE tensors: {sae_keys}")

    # --- Extract features at final token ---
    standard_feats = cache[cache_key][0, -1, :].cpu().float().numpy()
    rlm_feats = cache[cache_key][1, -1, :].cpu().float().numpy()

    # --- Build dataframe ---
    df = pd.DataFrame({
        "standard": standard_feats,
        "rlm": rlm_feats,
    }, index=[f"feature_{i}" for i in range(sae.cfg.d_sae)])
    df["diff"] = df["rlm"] - df["standard"]

    # --- Summary stats ---
    n_active_std = (df["standard"] > 0).sum()
    n_active_rlm = (df["rlm"] > 0).sum()
    n_active_both = ((df["standard"] > 0) & (df["rlm"] > 0)).sum()
    n_only_rlm = ((df["standard"] == 0) & (df["rlm"] > 0)).sum()
    n_only_std = ((df["standard"] > 0) & (df["rlm"] == 0)).sum()

    print(f"\n{'='*60}")
    print(f"  Feature Activation Summary (layer {args.layer})")
    print(f"{'='*60}")
    print(f"  Active in standard:  {n_active_std}")
    print(f"  Active in RLM:       {n_active_rlm}")
    print(f"  Active in both:      {n_active_both}")
    print(f"  Only in RLM:         {n_only_rlm}")
    print(f"  Only in standard:    {n_only_std}")
    print(f"{'='*60}\n")

    # --- Top-k diff features ---
    diff_tensor = torch.tensor(df["diff"].values)
    vals, inds = torch.topk(torch.abs(diff_tensor), args.topk)

    print(f"Top-{args.topk} features by |activation diff|:")
    print(f"{'Feature':>10} {'Diff':>10} {'Standard':>10} {'RLM':>10}")
    print("-" * 44)
    for val, ind in zip(vals, inds):
        idx = ind.item()
        print(
            f"  {idx:>8} {df['diff'].iloc[idx]:>10.3f} "
            f"{df['standard'].iloc[idx]:>10.3f} {df['rlm'].iloc[idx]:>10.3f}"
        )

    # --- Plot ---
    fig = px.line(
        df, title=f"SAE Feature Activations: Standard vs RLM (layer {args.layer})",
        labels={"index": "Feature", "value": "Activation"},
    )
    fig.update_xaxes(showticklabels=False)
    fig.write_html("/tmp/rlm_sae_diff.html")
    print(f"\n[*] Plot saved to /tmp/rlm_sae_diff.html")

    # --- Neuronpedia dashboards for top features ---
    neuronpedia_id = getattr(sae.cfg, "neuronpedia_id", None)
    if neuronpedia_id is None:
        try:
            neuronpedia_id = sae.cfg.metadata.get("neuronpedia_id", None)
        except Exception:
            pass

    if neuronpedia_id:
        sae_release_np, sae_id_np = neuronpedia_id.split("/", 1)
        print(f"\n[*] Neuronpedia: {sae_release_np} / {sae_id_np}")
        print(f"    Top feature dashboards:")
        for val, ind in zip(vals, inds):
            idx = ind.item()
            url = f"https://neuronpedia.org/{neuronpedia_id}/{idx}"
            direction = "RLM > STD" if df["diff"].iloc[idx] > 0 else "STD > RLM"
            print(f"    Feature {idx:>6} (diff={df['diff'].iloc[idx]:+.3f}, {direction}): {url}")
    else:
        print("[*] Neuronpedia ID not found in SAE config, skipping dashboard links.")

    # --- Save results ---
    out_path = "/tmp/rlm_sae_diff_results.csv"
    top_df = df.iloc[[ind.item() for ind in inds]].copy()
    top_df["abs_diff"] = top_df["diff"].abs()
    top_df.sort_values("abs_diff", ascending=False).to_csv(out_path)
    print(f"[*] Top-{args.topk} results saved to {out_path}")

    # --- Cleanup ---
    del cache
    torch.cuda.empty_cache()

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RLM vs Standard SAE feature diff")
    parser.add_argument("--num_lines", type=int, default=500, help="NIAH haystack size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--layer", type=int, default=20, help="Residual stream layer")
    parser.add_argument("--width", type=str, default="16k", help="SAE width")
    parser.add_argument("--topk", type=int, default=10, help="Top-k features to report")
    args = parser.parse_args()
    main(args)