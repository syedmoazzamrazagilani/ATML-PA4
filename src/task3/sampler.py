from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import chisquare
from transformers.cache_utils import DynamicCache

from src.common.env import get_kv_layer, num_cache_layers, set_kv_layer
from src.common.timing import clear_cuda, measure_cuda_fn


def crop_cache_inplace(cache: DynamicCache, max_len: int) -> None:
    """Truncate a transformers==4.57.1 DynamicCache in-place to max_len tokens."""
    for i in range(num_cache_layers(cache)):
        k, v = get_kv_layer(cache, i)
        if k.shape[-2] > max_len:
            set_kv_layer(
                cache, i,
                k[:, :, :max_len, :].contiguous(),
                v[:, :, :max_len, :].contiguous(),
            )


def logits_to_probs(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Temperature-adjusted full-vocabulary probability distribution in FP32."""
    x = logits.float()
    if temperature != 1.0:
        x = x / float(temperature)
    return F.softmax(x, dim=-1)


def sample_from_probs(probs: torch.Tensor, generator: Optional[torch.Generator] = None) -> int:
    """Sample a single token index from a 1D probability vector."""
    p = probs.clamp_min(0.0)
    s = p.sum()
    if not torch.isfinite(s) or s <= 0:
        return int(probs.argmax().item())
    p = p / s
    return int(torch.multinomial(p, num_samples=1, generator=generator).item())


def compute_positive_residual(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Normalized positive residual r(y) = [p(y) - q(y)]_+ / sum_z [p(z) - q(z)]_+."""
    diff = torch.clamp(p - q, min=0.0)
    z = diff.sum()
    if not torch.isfinite(z) or z <= 1e-12:
        return p / p.sum().clamp_min(1e-12)
    return diff / z


def exact_speculative_round_step(
    proposals: List[int],
    draft_probs: List[torch.Tensor],
    target_probs: List[torch.Tensor],
    generator: Optional[torch.Generator] = None,
    eos_token_id: Optional[int] = None,
    eos_aware: bool = True,
    max_emit: int = 10**9,
    broken_residual_use_p: bool = False,
) -> Dict[str, Any]:
    """
    Core mathematical kernel for one exact speculative sampling verification round.
    Shared by BOTH the 100k-trial Markov chi-squared test and the real Qwen LLM sampler.

    Args:
      proposals: [x_1, ..., x_k] proposed by draft (k >= 1)
      draft_probs: [q_0, ..., q_{k-1}] where q_j = q(. | h, x_1..x_j)
      target_probs: [p_0, ..., p_k] where p_j = p(. | h, x_1..x_j), and p_k is bonus dist
      broken_residual_use_p: if True, deliberately replaces r(y) with p(y) (negative control)
    """
    k = len(proposals)
    assert len(draft_probs) == k and len(target_probs) == k + 1

    emitted: List[int] = []
    accepted = 0
    examined = 0
    rejected = False
    bonus_emitted = False
    stopped_eos = False

    for j in range(k):
        if len(emitted) >= max_emit:
            break
        x = proposals[j]
        p_j = target_probs[j]
        q_j = draft_probs[j]
        examined += 1

        px = float(p_j[x].item())
        qx = float(q_j[x].item())
        accept_prob = 1.0 if qx <= 0.0 else min(1.0, px / qx)
        u = float(torch.rand((), generator=generator, device=p_j.device).item())

        if u < accept_prob:
            emitted.append(x)
            accepted += 1
            if eos_aware and eos_token_id is not None and x == eos_token_id:
                stopped_eos = True
                break
        else:
            rejected = True
            res_dist = p_j if broken_residual_use_p else compute_positive_residual(p_j, q_j)
            y = sample_from_probs(res_dist, generator=generator)
            emitted.append(y)
            if eos_aware and eos_token_id is not None and y == eos_token_id:
                stopped_eos = True
            break

    # Full-acceptance bonus token path
    if (not rejected) and (not stopped_eos) and (len(emitted) < max_emit):
        y_bonus = sample_from_probs(target_probs[k], generator=generator)
        emitted.append(y_bonus)
        bonus_emitted = True
        if eos_aware and eos_token_id is not None and y_bonus == eos_token_id:
            stopped_eos = True

    return {
        "emitted": emitted,
        "proposed": k,
        "examined": examined,
        "accepted": accepted,
        "rejected": rejected,
        "bonus_emitted": bonus_emitted,
        "stopped_eos": stopped_eos,
    }


# =============================================================================
# Step 1a: 100,000-Trial Multi-Step 3-Symbol Markov Chi-Squared Validation
# =============================================================================

def run_markov_chi2_validation(
    n_trials: int = 100_000,
    seed: int = 6304,
) -> Dict[str, Any]:
    """
    Validate exact speculative sampling on a 3-symbol, length-3 Markov process
    (27 joint sequence outcomes, every expected count >= 10).
    Requires:
      - Exact sampler NOT rejected at p < 0.01 (across gamma=2 and gamma=3)
      - Deliberately broken sampler (residual = p) REJECTED at p < 0.01
    """
    # Stationary-ish 3-state Markov target P and mismatched draft Q
    # Initial dist (step 0) and transition matrices (step 1 & 2) chosen so min P(s0,s1,s2)*100k >= 200
    p_init = torch.tensor([0.45, 0.35, 0.20], dtype=torch.float64)
    p_trans = torch.tensor([
        [0.50, 0.30, 0.20],
        [0.25, 0.50, 0.25],
        [0.30, 0.25, 0.45],
    ], dtype=torch.float64)

    # Draft deliberately disagrees significantly with target so rejections are frequent
    q_init = torch.tensor([0.20, 0.55, 0.25], dtype=torch.float64)
    q_trans = torch.tensor([
        [0.20, 0.55, 0.25],
        [0.55, 0.20, 0.25],
        [0.25, 0.55, 0.20],
    ], dtype=torch.float64)

    def get_p(prefix: List[int]) -> torch.Tensor:
        return p_init if len(prefix) == 0 else p_trans[prefix[-1]]

    def get_q(prefix: List[int]) -> torch.Tensor:
        return q_init if len(prefix) == 0 else q_trans[prefix[-1]]

    # Exact analytical joint distribution over all 27 length-3 sequences
    exact_probs = np.zeros(27, dtype=np.float64)
    for a in range(3):
        for b in range(3):
            for c in range(3):
                idx = a * 9 + b * 3 + c
                exact_probs[idx] = float(p_init[a] * p_trans[a, b] * p_trans[b, c])
    expected_counts = exact_probs * float(n_trials)
    assert expected_counts.min() >= 10.0, f"Expected count below 10: {expected_counts.min()}"

    def simulate_sampler(gamma: int, broken: bool, run_seed: int) -> Dict[str, Any]:
        gen = torch.Generator().manual_seed(run_seed)
        counts = np.zeros(27, dtype=np.int64)
        total_acc = 0
        total_exam = 0
        total_bonus = 0

        for _ in range(n_trials):
            seq: List[int] = []
            while len(seq) < 3:
                k = min(gamma, 3 - len(seq))
                props: List[int] = []
                q_list: List[torch.Tensor] = []
                cur = list(seq)
                for _ in range(k):
                    qj = get_q(cur)
                    xj = sample_from_probs(qj, generator=gen)
                    q_list.append(qj)
                    props.append(xj)
                    cur.append(xj)

                p_list: List[torch.Tensor] = []
                cur_t = list(seq)
                for j in range(k):
                    p_list.append(get_p(cur_t))
                    cur_t.append(props[j])
                p_list.append(get_p(cur_t))

                rnd = exact_speculative_round_step(
                    props, q_list, p_list,
                    generator=gen, eos_token_id=None, eos_aware=False,
                    max_emit=3 - len(seq), broken_residual_use_p=broken,
                )
                seq.extend(rnd["emitted"])
                total_acc += rnd["accepted"]
                total_exam += rnd["examined"]
                total_bonus += int(rnd["bonus_emitted"])

            idx = seq[0] * 9 + seq[1] * 3 + seq[2]
            counts[idx] += 1

        stat, pval = chisquare(f_obs=counts, f_exp=expected_counts)
        emp_probs = counts / float(n_trials)
        tv_joint = 0.5 * float(np.abs(emp_probs - exact_probs).sum())
        return {
            "gamma": gamma,
            "broken_residual_use_p": broken,
            "n_trials": n_trials,
            "chi2_stat": float(stat),
            "p_value": float(pval),
            "df": 26,
            "min_expected_count": float(expected_counts.min()),
            "joint_tv_vs_exact": tv_joint,
            "empirical_accept_rate": total_acc / max(total_exam, 1),
            "bonus_rounds": total_bonus,
            "empirical_joint_probs": [round(float(x), 6) for x in emp_probs],
            "exact_joint_probs": [round(float(x), 6) for x in exact_probs],
        }

    # Test exact sampler at gamma=2 (tests multi-round + bonus + truncation) and gamma=3 (full-horizon)
    exact_g2 = simulate_sampler(gamma=2, broken=False, run_seed=seed)
    exact_g3 = simulate_sampler(gamma=3, broken=False, run_seed=seed + 1)
    broken_g2 = simulate_sampler(gamma=2, broken=True, run_seed=seed + 2)

    assert exact_g2["p_value"] >= 0.01, f"Exact sampler (gamma=2) rejected! p={exact_g2['p_value']}"
    assert exact_g3["p_value"] >= 0.01, f"Exact sampler (gamma=3) rejected! p={exact_g3['p_value']}"
    assert broken_g2["p_value"] < 0.01, f"Broken negative control NOT rejected! p={broken_g2['p_value']}"

    # Additional unit tests: EOS early stop & 1-token truncation edge cases
    gen_edge = torch.Generator().manual_seed(seed + 99)
    p_eos = torch.tensor([0.1, 0.1, 0.8], dtype=torch.float64)
    q_eos = torch.tensor([0.1, 0.1, 0.8], dtype=torch.float64)
    r_eos = exact_speculative_round_step(
        [2, 0], [q_eos, q_eos], [p_eos, p_eos, p_eos],
        generator=gen_edge, eos_token_id=2, eos_aware=True, max_emit=10,
    )
    assert r_eos["emitted"] == [2] and r_eos["stopped_eos"] and not r_eos["bonus_emitted"]

    r_trunc = exact_speculative_round_step(
        [0], [q_eos], [p_eos, p_eos],
        generator=gen_edge, eos_token_id=2, eos_aware=True, max_emit=1,
    )
    assert len(r_trunc["emitted"]) == 1 and not r_trunc["bonus_emitted"]

    print(
        f"[Task 3 Step 1] Markov chi2 PASS | exact(g=2) p={exact_g2['p_value']:.4f} (TV={exact_g2['joint_tv_vs_exact']:.5f}) | "
        f"exact(g=3) p={exact_g3['p_value']:.4f} | broken(r=p) p={broken_g2['p_value']:.2e} (REJECTED)",
        flush=True,
    )
    return {
        "exact_gamma2": exact_g2,
        "exact_gamma3": exact_g3,
        "broken_control_gamma2": broken_g2,
        "eos_and_truncation_unit_tests_passed": True,
    }


# =============================================================================
# Real-Model Target-Only & Exact Speculative Decoding (With 4-Part Round Timer)
# =============================================================================

@torch.no_grad()
def target_only_generate(
    target_model: torch.nn.Module,
    prompt_ids: List[int],
    max_new_tokens: int,
    eos_token_id: int,
    temperature: float = 1.0,
    eos_aware: bool = True,
    seed: int = 6304,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Same-condition target-only autoregressive reference with separate prefill & decode timing."""
    gen = torch.Generator(device=device).manual_seed(seed)
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t_pf0 = time.perf_counter()
    out = target_model(input_ids=inp, use_cache=True)
    cache = out.past_key_values
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

    t_dec0 = time.perf_counter()
    emitted: List[int] = []
    target_decode_passes = 0
    stopped_eos = False

    next_probs = logits_to_probs(out.logits[0, -1], temperature=temperature)
    next_tok = sample_from_probs(next_probs, generator=gen)
    emitted.append(next_tok)
    if eos_aware and next_tok == eos_token_id:
        stopped_eos = True

    cur_pos = len(prompt_ids)
    while (not stopped_eos) and (len(emitted) < max_new_tokens):
        tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        pos_ids = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
        cache_pos = torch.tensor([cur_pos], dtype=torch.long, device=device)
        out = target_model(
            input_ids=tok_t,
            past_key_values=cache,
            position_ids=pos_ids,
            cache_position=cache_pos,
            use_cache=True,
        )
        target_decode_passes += 1
        cur_pos += 1
        next_probs = logits_to_probs(out.logits[0, -1], temperature=temperature)
        next_tok = sample_from_probs(next_probs, generator=gen)
        emitted.append(next_tok)
        if eos_aware and next_tok == eos_token_id:
            stopped_eos = True

    torch.cuda.synchronize()
    decode_ms = (time.perf_counter() - t_dec0) * 1000.0
    total_ms = prefill_ms + decode_ms
    peak_bytes = int(torch.cuda.max_memory_allocated())

    return {
        "generated_ids": emitted,
        "num_output_tokens": len(emitted),
        "target_passes": 1 + target_decode_passes,
        "target_decode_passes": target_decode_passes,
        "stopped_eos": stopped_eos,
        "truncated": (not stopped_eos) and (len(emitted) == max_new_tokens),
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "total_ms": total_ms,
        "decode_tokens_per_sec": len(emitted) / max(decode_ms / 1000.0, 1e-9),
        "end_to_end_tokens_per_sec": len(emitted) / max(total_ms / 1000.0, 1e-9),
        "peak_allocated_bytes": peak_bytes,
    }


@torch.no_grad()
def speculative_generate(
    target_model: torch.nn.Module,
    draft_model: torch.nn.Module,
    prompt_ids: List[int],
    gamma: int,
    max_new_tokens: int,
    eos_token_id: int,
    temperature: float = 1.0,
    eos_aware: bool = True,
    seed: int = 6304,
    detailed_round_timing: bool = True,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Exact speculative decoding with synchronized 4-part per-round timing decomposition:
      1. draft_proposal_ms
      2. target_verify_ms
      3. accept_residual_ms
      4. cache_mgmt_ms (rollback/advancement)
      plus separate prefill_ms and host_other_ms.

    Cache invariant at start of each round (seq has length L >= 1):
      - target_cache holds keys/values for seq[:L-1] (length L-1)
      - draft_cache holds keys/values for seq[:d_len] (d_len in {L-1, L-2})
    """
    assert len(prompt_ids) >= 2, "Prompt must have at least 2 tokens."
    gen = torch.Generator(device=device).manual_seed(seed)

    seq: List[int] = list(prompt_ids)
    L0 = len(seq)
    prefix_init = torch.tensor([prompt_ids[:-1]], dtype=torch.long, device=device)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t_pf0 = time.perf_counter()
    target_cache = target_model(input_ids=prefix_init, use_cache=True).past_key_values
    draft_cache = draft_model(input_ids=prefix_init, use_cache=True).past_key_values
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

    t_dec0 = time.perf_counter()
    emitted: List[int] = []
    total_proposed = 0
    total_examined = 0
    total_accepted = 0
    total_draft_passes = 0
    total_target_verify_passes = 0
    total_bonus_tokens = 0
    accepted_per_round: List[int] = []
    stopped_eos = False

    # 4-part round timing accumulators (ms)
    draft_ms = 0.0
    verify_ms = 0.0
    accept_ms = 0.0
    cache_ms = 0.0

    def _sync():
        if detailed_round_timing:
            torch.cuda.synchronize()

    while (not stopped_eos) and (len(emitted) < max_new_tokens):
        L = len(seq)
        rem = max_new_tokens - len(emitted)
        k_max = min(gamma, rem)

        # ---- Part 1: Draft proposal passes ----
        _sync()
        t0 = time.perf_counter()
        proposals: List[int] = []
        draft_probs: List[torch.Tensor] = []

        d_len = draft_cache.get_seq_length()
        d_inp_ids = seq[d_len:]  # length 1 (normal/after rejection) or 2 (after full-accept bonus)
        d_inp = torch.tensor([d_inp_ids], dtype=torch.long, device=device)
        d_pos = torch.arange(d_len, L, device=device).unsqueeze(0)
        d_cpos = torch.arange(d_len, L, device=device)

        d_out = draft_model(
            input_ids=d_inp,
            past_key_values=draft_cache,
            position_ids=d_pos,
            cache_position=d_cpos,
            use_cache=True,
        )
        total_draft_passes += 1
        q_0 = logits_to_probs(d_out.logits[0, -1], temperature=temperature)
        x_0 = sample_from_probs(q_0, generator=gen)
        draft_probs.append(q_0)
        proposals.append(x_0)

        if not (eos_aware and x_0 == eos_token_id):
            for step_j in range(1, k_max):
                cur_d_pos = L + step_j - 1
                tok_in = torch.tensor([[proposals[-1]]], dtype=torch.long, device=device)
                p_in = torch.tensor([[cur_d_pos]], dtype=torch.long, device=device)
                cp_in = torch.tensor([cur_d_pos], dtype=torch.long, device=device)
                d_out = draft_model(
                    input_ids=tok_in,
                    past_key_values=draft_cache,
                    position_ids=p_in,
                    cache_position=cp_in,
                    use_cache=True,
                )
                total_draft_passes += 1
                q_j = logits_to_probs(d_out.logits[0, -1], temperature=temperature)
                x_j = sample_from_probs(q_j, generator=gen)
                draft_probs.append(q_j)
                proposals.append(x_j)
                if eos_aware and x_j == eos_token_id:
                    break
        _sync()
        draft_ms += (time.perf_counter() - t0) * 1000.0

        k = len(proposals)

        # ---- Part 2: Single batched target verification pass ----
        _sync()
        t1 = time.perf_counter()
        t_tokens = [seq[-1]] + proposals  # length k + 1 at positions L-1 .. L+k-1
        t_inp = torch.tensor([t_tokens], dtype=torch.long, device=device)
        t_pos = torch.arange(L - 1, L + k, device=device).unsqueeze(0)
        t_cpos = torch.arange(L - 1, L + k, device=device)
        t_out = target_model(
            input_ids=t_inp,
            past_key_values=target_cache,
            position_ids=t_pos,
            cache_position=t_cpos,
            use_cache=True,
        )
        total_target_verify_passes += 1
        _sync()
        verify_ms += (time.perf_counter() - t1) * 1000.0

        # ---- Part 3: Stochastic acceptance / positive-residual / bonus sampling ----
        _sync()
        t2 = time.perf_counter()
        t_probs_all = logits_to_probs(t_out.logits[0], temperature=temperature)  # [k+1, V]
        target_probs = [t_probs_all[j] for j in range(k + 1)]
        rnd = exact_speculative_round_step(
            proposals,
            draft_probs,
            target_probs,
            generator=gen,
            eos_token_id=eos_token_id,
            eos_aware=eos_aware,
            max_emit=rem,
            broken_residual_use_p=False,
        )
        _sync()
        accept_ms += (time.perf_counter() - t2) * 1000.0

        # ---- Part 4: Cache rollback / advancement ----
        _sync()
        t3 = time.perf_counter()
        new_toks = rnd["emitted"]
        emitted.extend(new_toks)
        seq.extend(new_toks)

        total_proposed += rnd["proposed"]
        total_examined += rnd["examined"]
        total_accepted += rnd["accepted"]
        total_bonus_tokens += int(rnd["bonus_emitted"])
        accepted_per_round.append(rnd["accepted"])
        stopped_eos = rnd["stopped_eos"]

        new_L = len(seq)
        # Restore exact cache invariant for next round:
        #   target_cache length = new_L - 1
        #   draft_cache length  <= new_L - 1 (equals new_L - 1 after reject, new_L - 2 after bonus)
        if not stopped_eos and len(emitted) < max_new_tokens:
            crop_cache_inplace(target_cache, new_L - 1)
            crop_cache_inplace(draft_cache, new_L - 1)
        _sync()
        cache_ms += (time.perf_counter() - t3) * 1000.0

    torch.cuda.synchronize()
    decode_ms = (time.perf_counter() - t_dec0) * 1000.0
    total_ms = prefill_ms + decode_ms
    peak_bytes = int(torch.cuda.max_memory_allocated())
    accounted_ms = draft_ms + verify_ms + accept_ms + cache_ms
    host_other_ms = max(0.0, decode_ms - accounted_ms)

    n_out = len(emitted)
    n_rounds = max(total_target_verify_passes, 1)
    return {
        "generated_ids": emitted,
        "num_output_tokens": n_out,
        "gamma": gamma,
        "rounds": total_target_verify_passes,
        "proposed": total_proposed,
        "examined": total_examined,
        "accepted": total_accepted,
        "bonus_tokens": total_bonus_tokens,
        "accepted_over_examined": total_accepted / max(total_examined, 1),
        "accepted_over_proposed": total_accepted / max(total_proposed, 1),
        "mean_accepted_prefix_per_verify": total_accepted / float(n_rounds),
        "target_passes_per_output_token": total_target_verify_passes / max(n_out, 1),
        "draft_passes": total_draft_passes,
        "draft_passes_per_output_token": total_draft_passes / max(n_out, 1),
        "stopped_eos": stopped_eos,
        "truncated": (not stopped_eos) and (n_out == max_new_tokens),
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "total_ms": total_ms,
        "round_time_decomp_ms": {
            "draft_proposal_ms": draft_ms,
            "target_verify_ms": verify_ms,
            "accept_residual_ms": accept_ms,
            "cache_mgmt_ms": cache_ms,
            "host_other_ms": host_other_ms,
        },
        "decode_tokens_per_sec": n_out / max(decode_ms / 1000.0, 1e-9),
        "end_to_end_tokens_per_sec": n_out / max(total_ms / 1000.0, 1e-9),
        "peak_allocated_bytes": peak_bytes,
    }


# =============================================================================
# Step 1b: Real-Model Split-Prefill & Cache-Rollback Consistency Check
# =============================================================================

@torch.no_grad()
def validate_real_model_cache_consistency(
    target_model: torch.nn.Module,
    draft_model: torch.nn.Module,
    tokenizer: Any,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Verify on real Qwen models before timing:
      1. Target split-prefill + cache rollback reproduces direct full-forward logits within FP16 ULP tolerance.
      2. Speculative decoding with draft == target has 100% acceptance (0 rejections) and finite logits.
    """
    prompt = "Solve step by step: What is 17 * 23?"
    prompt_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
    )
    res = speculative_generate(
        target_model, draft_model, prompt_ids, gamma=4, max_new_tokens=16,
        eos_token_id=tokenizer.eos_token_id, temperature=1.0, eos_aware=True, seed=6304, device=device,
    )
    full_seq = prompt_ids + res["generated_ids"]
    full_t = torch.tensor([full_seq], dtype=torch.long, device=device)
    logits_direct = target_model(input_ids=full_t, use_cache=False).logits[0, -1].float()

    L_cut = len(full_seq) - 1
    dummy_ext = full_seq + [100, 101, 102]
    cache = target_model(input_ids=torch.tensor([dummy_ext], dtype=torch.long, device=device), use_cache=True).past_key_values
    crop_cache_inplace(cache, L_cut)
    assert cache.get_seq_length() == L_cut
    logits_rolled = target_model(
        input_ids=torch.tensor([[full_seq[-1]]], dtype=torch.long, device=device),
        past_key_values=cache,
        position_ids=torch.tensor([[L_cut]], dtype=torch.long, device=device),
        cache_position=torch.tensor([L_cut], dtype=torch.long, device=device),
        use_cache=True,
    ).logits[0, -1].float()

    diff = (logits_direct - logits_rolled).abs()
    max_diff = float(diff.max().item())
    mean_diff = float(diff.mean().item())
    p_direct = F.softmax(logits_direct, dim=-1)
    p_rolled = F.softmax(logits_rolled, dim=-1)
    prob_tv = float(0.5 * (p_direct - p_rolled).abs().sum().item())
    top1_agree = bool(int(logits_direct.argmax().item()) == int(logits_rolled.argmax().item()))

    # Self-speculation check (draft == target -> must accept 100% of examined tokens)
    self_res = speculative_generate(
        target_model, target_model, prompt_ids, gamma=4, max_new_tokens=16,
        eos_token_id=tokenizer.eos_token_id, temperature=1.0, eos_aware=True, seed=6304, device=device,
    )
    assert self_res["accepted"] == self_res["examined"], (
        f"Self-speculation rejected proposals: {self_res['accepted']}/{self_res['examined']}"
    )
    assert max_diff < 0.25 and mean_diff < 0.02 and prob_tv < 0.01, (
        f"Cache rollback mismatch: max_diff={max_diff}, mean_diff={mean_diff}, tv={prob_tv}"
    )

    check = {
        "rollback_vs_direct_max_abs_logit_diff": max_diff,
        "rollback_vs_direct_mean_abs_logit_diff": mean_diff,
        "rollback_vs_direct_prob_tv": prob_tv,
        "rollback_vs_direct_top1_agree": top1_agree,
        "self_spec_accepted": self_res["accepted"],
        "self_spec_examined": self_res["examined"],
        "self_spec_100pct_accept": self_res["accepted"] == self_res["examined"],
        "sample_real_draft_accept_rate": res["accepted_over_examined"],
    }
    print(
        f"[Task 3 Step 1] Real-model cache check PASS | rollback max_diff={max_diff:.5f} "
        f"(mean={mean_diff:.5f}, TV={prob_tv:.6f}, top1={top1_agree}) | "
        f"self-spec accept={self_res['accepted']}/{self_res['examined']} (100%)",
        flush=True,
    )
    return check

# =============================================================================
# Isolated Cost Microbenchmark (c, v_gamma) & Analytical Speedup / Break-Even
# =============================================================================

def analytical_speedup(alpha: float, gamma: int, c: float, v_gamma: float) -> float:
    num = 1.0 + sum(alpha ** j for j in range(1, gamma + 1))
    den = gamma * c + v_gamma
    return num / max(den, 1e-12)


def solve_breakeven_alpha(gamma: int, c: float, v_gamma: float) -> Optional[float]:
    """Smallest alpha in [0, 1] such that analytical_speedup(alpha, gamma, c, v_gamma) > 1.0."""
    rhs = gamma * c + v_gamma
    if 1.0 > rhs:
        return 0.0
    if 1.0 + gamma <= rhs:
        return None  # No break-even alpha exists in [0, 1]
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if 1.0 + sum(mid ** j for j in range(1, gamma + 1)) > rhs:
            hi = mid
        else:
            lo = mid
    return float(hi)


@torch.no_grad()
def measure_isolated_step_costs(
    target_model: torch.nn.Module,
    draft_model: torch.nn.Module,
    prompt_lengths: Tuple[int, ...] = (64, 256, 512),
    gammas: Tuple[int, ...] = (2, 4),
    warmup: int = 3,
    reps: int = 10,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Measure isolated single-step target latency, single-step draft latency, and
    (gamma+1)-token target verification latency at fixed prompt lengths to compute c and v_gamma.
    """
    vocab = target_model.config.vocab_size
    gen = torch.Generator(device=device).manual_seed(6304)
    results = []

    for L in prompt_lengths:
        clear_cuda()
        prefix = torch.randint(10, min(vocab, 50000), (1, L), generator=gen, device=device)
        tok1 = torch.randint(10, min(vocab, 50000), (1, 1), generator=gen, device=device)

        t_base_cache = target_model(input_ids=prefix, use_cache=True).past_key_values
        d_base_cache = draft_model(input_ids=prefix, use_cache=True).past_key_values

        def _t_step1():
            crop_cache_inplace(t_base_cache, L)
            return target_model(
                input_ids=tok1,
                past_key_values=t_base_cache,
                position_ids=torch.tensor([[L]], device=device),
                cache_position=torch.tensor([L], device=device),
                use_cache=True,
            )

        def _d_step1():
            crop_cache_inplace(d_base_cache, L)
            return draft_model(
                input_ids=tok1,
                past_key_values=d_base_cache,
                position_ids=torch.tensor([[L]], device=device),
                cache_position=torch.tensor([L], device=device),
                use_cache=True,
            )

        t1_stats = measure_cuda_fn(_t_step1, warmup=warmup, reps=reps)
        d1_stats = measure_cuda_fn(_d_step1, warmup=warmup, reps=reps)
        c_val = d1_stats["mean_ms"] / max(t1_stats["mean_ms"], 1e-9)

        gamma_stats: Dict[str, Any] = {}
        for g in gammas:
            tok_g = torch.randint(10, min(vocab, 50000), (1, g + 1), generator=gen, device=device)
            pos_g = torch.arange(L, L + g + 1, device=device).unsqueeze(0)
            cpos_g = torch.arange(L, L + g + 1, device=device)

            def _t_ver():
                crop_cache_inplace(t_base_cache, L)
                return target_model(
                    input_ids=tok_g,
                    past_key_values=t_base_cache,
                    position_ids=pos_g,
                    cache_position=cpos_g,
                    use_cache=True,
                )

            vg_stats = measure_cuda_fn(_t_ver, warmup=warmup, reps=reps)
            v_ratio = vg_stats["mean_ms"] / max(t1_stats["mean_ms"], 1e-9)
            be_alpha = solve_breakeven_alpha(g, c_val, v_ratio)
            gamma_stats[f"gamma_{g}"] = {
                "target_verify_ms": vg_stats["mean_ms"],
                "target_verify_std_ms": vg_stats["std_ms"],
                "v_gamma": v_ratio,
                "breakeven_alpha": be_alpha,
            }

        rec = {
            "prompt_len": L,
            "target_step1_ms": t1_stats["mean_ms"],
            "target_step1_std_ms": t1_stats["std_ms"],
            "draft_step1_ms": d1_stats["mean_ms"],
            "draft_step1_std_ms": d1_stats["std_ms"],
            "c_draft_over_target": c_val,
            "gammas": gamma_stats,
        }
        results.append(rec)
        print(
            f"  [Isolated Cost] L={L:3d} | target={t1_stats['mean_ms']:.2f}ms draft={d1_stats['mean_ms']:.2f}ms "
            f"(c={c_val:.3f}) | v2={gamma_stats['gamma_2']['v_gamma']:.3f} (a*={gamma_stats['gamma_2']['breakeven_alpha']}) | "
            f"v4={gamma_stats['gamma_4']['v_gamma']:.3f} (a*={gamma_stats['gamma_4']['breakeven_alpha']})",
            flush=True,
        )
        del t_base_cache, d_base_cache
        clear_cuda()

    return {"by_prompt_length": results}
