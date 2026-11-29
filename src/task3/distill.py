from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.common.data_loader import read_jsonl, write_jsonl
from src.common.env import save_json, set_seed
from src.common.timing import clear_cuda


MATH_CAP = 192
SHORT_CAP = 32
ACCUM_TARGET_TOKENS = 256
LR = 3e-4
WEIGHT_DECAY = 0.01
GRAD_CLIP_NORM = 1.0


def verify_tokenizer_agreement(target_tok: Any, draft_tok: Any) -> Dict[str, Any]:
    """Verify token IDs and chat-template outputs agree identically between target and draft."""
    test_prompts = [
        "Janet's ducks lay 16 eggs per day. How much does she make at $2 per egg?",
        "Extract the date in YYYY-MM-DD format: Meeting scheduled on November 30, 2026.",
        "Compute 12345 + 67890 with symbols π and €.",
    ]
    for p in test_prompts:
        t_ids = target_tok.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=True, add_generation_prompt=True
        )
        d_ids = draft_tok.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=True, add_generation_prompt=True
        )
        assert t_ids == d_ids, f"Target/draft chat-template mismatch on prompt: {p}"
    assert target_tok.eos_token_id == draft_tok.eos_token_id, "EOS token ID mismatch!"
    return {
        "agreed": True,
        "num_checked_prompts": len(test_prompts),
        "eos_token_id": int(target_tok.eos_token_id),
        "vocab_size": int(len(target_tok)),
    }


def format_chat_prompt_ids(tokenizer: Any, prompt_text: str) -> List[int]:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        tokenize=True,
        add_generation_prompt=True,
    )


def build_training_prompt_pools(
    gsm8k_train_rows: List[Dict[str, Any]],
    short_train_rows: List[Dict[str, Any]],
    tokenizer: Any,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    math_prompts = []
    for r in gsm8k_train_rows:
        q = r["example"]["question"]
        math_prompts.append({
            "id": f"GSM8K-TR-{int(r['order']):04d}",
            "domain": "math",
            "prompt": q,
            "prompt_ids": format_chat_prompt_ids(tokenizer, q),
            "max_new_tokens": MATH_CAP,
        })
    short_prompts = []
    for r in short_train_rows:
        q = r["input"]
        short_prompts.append({
            "id": str(r["id"]),
            "domain": "short",
            "family": str(r.get("family", "")),
            "prompt": q,
            "prompt_ids": format_chat_prompt_ids(tokenizer, q),
            "max_new_tokens": SHORT_CAP,
        })
    return math_prompts, short_prompts


def build_seeded_round_robin_schedule(
    math_prompts: List[Dict[str, Any]],
    short_prompts: List[Dict[str, Any]],
    seed: int,
) -> Tuple[List[int], List[int]]:
    """Fixed, seeded permutation index order within each quota category."""
    rng_m = random.Random(seed * 101 + 17)
    rng_s = random.Random(seed * 101 + 31)
    m_order = list(range(len(math_prompts)))
    s_order = list(range(len(short_prompts)))
    rng_m.shuffle(m_order)
    rng_s.shuffle(s_order)
    return m_order, s_order


@torch.no_grad()
def _batched_sample_responses(
    model: torch.nn.Module,
    tokenizer: Any,
    items: List[Dict[str, Any]],
    max_new_tokens: int,
    seed_base: int,
    batch_size: int = 16,
    device: str = "cuda",
) -> List[Dict[str, Any]]:
    """Generate T=1.0, top_p=1.0, top_k=0 rollouts with left padding for fast offline teacher prep."""
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    results: List[Dict[str, Any]] = []

    for b_start in range(0, len(items), batch_size):
        batch = items[b_start : b_start + batch_size]
        max_len = max(len(x["prompt_ids"]) for x in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
        for i, x in enumerate(batch):
            L = len(x["prompt_ids"])
            input_ids[i, max_len - L :] = torch.tensor(x["prompt_ids"], dtype=torch.long, device=device)
            attn_mask[i, max_len - L :] = 1

        rollout_seed = seed_base + b_start
        set_seed(rollout_seed)
        gen_out = model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
        cont = gen_out[:, max_len:].cpu().tolist()
        for x, seq in zip(batch, cont):
            # Trim tokens strictly AFTER the first EOS token (keeping the first EOS token)
            if eos_id in seq:
                eos_idx = seq.index(eos_id)
                resp_ids = seq[: eos_idx + 1]
                term = "eos"
            else:
                resp_ids = seq
                term = "max_new_tokens"
            if len(resp_ids) == 0:
                resp_ids = [eos_id]
                term = "empty_eos_fallback"
            results.append({
                "source_id": x["id"],
                "domain": x["domain"],
                "rollout_seed": rollout_seed,
                "prompt_ids": x["prompt_ids"],
                "response_token_ids": resp_ids,
                "termination_reason": term,
                "response_length": len(resp_ids),
            })
    return results


def prepare_off_policy_teacher_pool(
    teacher_model: torch.nn.Module,
    tokenizer: Any,
    math_prompts: List[Dict[str, Any]],
    short_prompts: List[Dict[str, Any]],
    cache_path: Path,
    smoke_test: bool = False,
    device: str = "cuda",
) -> Tuple[Dict[str, Dict[str, Any]], float]:
    """
    Prepare (or reload) the frozen teacher-response collection for off-policy distillation.
    Returns (pool_by_source_id, generation_wall_time_s).
    """
    meta_path = cache_path.with_suffix(".meta.json")
    if not smoke_test and cache_path.exists() and meta_path.exists():
        rows = read_jsonl(cache_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(f"[Task 3] Loaded cached teacher rollout pool ({len(rows)} prompts, gen_time={meta['gen_time_s']:.1f}s).", flush=True)
        return {r["source_id"]: r for r in rows}, float(meta["gen_time_s"])

    print(
        f"[Task 3] Generating frozen teacher rollout pool ({len(math_prompts)} math + {len(short_prompts)} short)...",
        flush=True,
    )
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    math_rollouts = _batched_sample_responses(
        teacher_model, tokenizer, math_prompts, max_new_tokens=MATH_CAP,
        seed_base=630400, batch_size=16, device=device,
    )
    short_rollouts = _batched_sample_responses(
        teacher_model, tokenizer, short_prompts, max_new_tokens=SHORT_CAP,
        seed_base=630500, batch_size=32, device=device,
    )
    torch.cuda.synchronize()
    gen_time_s = time.perf_counter() - t0

    all_rows = math_rollouts + short_rollouts
    write_jsonl(cache_path, all_rows)
    save_json(meta_path, {
        "num_math": len(math_rollouts),
        "num_short": len(short_rollouts),
        "total_math_tokens": sum(r["response_length"] for r in math_rollouts),
        "total_short_tokens": sum(r["response_length"] for r in short_rollouts),
        "gen_time_s": gen_time_s,
    })
    print(
        f"[Task 3] Teacher rollout pool ready in {gen_time_s:.1f}s | "
        f"math_toks={sum(r['response_length'] for r in math_rollouts):,} "
        f"short_toks={sum(r['response_length'] for r in short_rollouts):,}",
        flush=True,
    )
    return {r["source_id"]: r for r in all_rows}, gen_time_s


def create_lora_student(
    draft_model_id: str,
    draft_rev: str,
    seed: int,
    device: str = "cuda",
) -> Tuple[torch.nn.Module, Dict[str, int]]:
    """
    Initialize fresh FP16 frozen 0.5B backbone + FP32 LoRA adapters (r=8, alpha=16, dropout=0,
    q/k/v/o_proj) so GradScaler unscaling operates strictly on FP32 trainable parameters.
    """
    set_seed(seed)
    base = AutoModelForCausalLM.from_pretrained(
        draft_model_id,
        revision=draft_rev,
        dtype=torch.float16,
        attn_implementation="sdpa",
    ).to(device)
    base.config.use_cache = False

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    student = get_peft_model(base, lora_cfg)
    # Cast trainable LoRA adapters to FP32 (required for FP32 optimizer states & GradScaler)
    for p in student.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    total_params = sum(p.numel() for p in student.parameters())
    trainable_params = sum(p.numel() for p in student.parameters() if p.requires_grad)
    return student, {"total_params": total_params, "trainable_adapter_params": trainable_params}


def compute_forward_kl_sum_microbatch(
    teacher_model: torch.nn.Module,
    student_model: torch.nn.Module,
    prompt_ids: List[int],
    resp_ids: List[int],
    device: str = "cuda",
) -> Tuple[torch.Tensor, float, float]:
    """
    Compute exact full-vocabulary forward KL sum over supervised response prefixes:
      sum_{t=0}^{n-1} D_KL(p_T(. | prompt, resp[:t]) || q_phi(. | prompt, resp[:t]))
    Returns (kl_sum_tensor_with_grad, teacher_score_time_s, student_fwd_time_s).
    """
    n = len(resp_ids)
    assert n >= 1
    m = len(prompt_ids)
    # Input = prompt + resp[:-1] has length m + n - 1; logits[:, m-1:, :] has length n
    full_ids = prompt_ids + resp_ids[:-1]
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        t_logits = teacher_model(input_ids=inp, use_cache=False).logits[:, m - 1 :, :]  # [1, n, V]
        log_p_t = F.log_softmax(t_logits.float(), dim=-1)
    torch.cuda.synchronize()
    teacher_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    with torch.amp.autocast("cuda", dtype=torch.float16):
        s_logits = student_model(input_ids=inp, use_cache=False).logits[:, m - 1 :, :]  # [1, n, V]

    # Chunk along response positions (64 tokens/chunk) to keep FP32 softmax peak VRAM minimal on T4
    kl_sum = torch.zeros((), device=device, dtype=torch.float32)
    chunk = 64
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        log_q = F.log_softmax(s_logits[:, s:e, :].float(), dim=-1)
        kl_chunk = F.kl_div(log_q, log_p_t[:, s:e, :], reduction="sum", log_target=True)
        kl_sum = kl_sum + kl_chunk

    torch.cuda.synchronize()
    student_fwd_s = time.perf_counter() - t1
    return kl_sum, teacher_s, student_fwd_s


def train_distillation_run(
    method: str,
    seed: int,
    teacher_model: torch.nn.Module,
    draft_model_id: str,
    draft_rev: str,
    tokenizer: Any,
    math_prompts: List[Dict[str, Any]],
    short_prompts: List[Dict[str, Any]],
    teacher_pool: Optional[Dict[str, Dict[str, Any]]],
    teacher_pool_gen_time_s: float,
    adapter_save_dir: Path,
    math_quota: int = 30_000,
    short_quota: int = 10_000,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Run one off-policy or on-policy LoRA forward-KL distillation training run
    matching the exact teacher-scored token quota (30k math + 10k short = 40k).
    """
    assert method in ("off_policy", "on_policy")
    clear_cuda()
    student, param_counts = create_lora_student(draft_model_id, draft_rev, seed=seed, device=device)
    trainable_params = [p for p in student.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda")

    m_order, s_order = build_seeded_round_robin_schedule(math_prompts, short_prompts, seed=seed)
    m_ptr = 0
    s_ptr = 0
    math_scored = 0
    short_scored = 0
    total_quota = math_quota + short_quota

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    # Timing & accounting trackers
    teacher_score_time_s = 0.0
    student_rollout_time_s = 0.0
    student_fwd_bwd_time_s = 0.0
    optim_updates = 0
    skipped_updates = 0
    presentations: List[Dict[str, Any]] = []
    loss_curve: List[Dict[str, Any]] = []

    accum_tokens = 0
    accum_kl_val = 0.0
    presentation_idx = 0

    torch.cuda.reset_peak_memory_stats()
    t_run0 = time.perf_counter()

    def _next_category() -> Optional[str]:
        m_rem = math_quota - math_scored
        s_rem = short_quota - short_scored
        if m_rem <= 0 and s_rem <= 0:
            return None
        if m_rem <= 0:
            return "short"
        if s_rem <= 0:
            return "math"
        # Proportional interleaving keeping math:short progress matched (3:1)
        m_frac = math_scored / float(math_quota)
        s_frac = short_scored / float(short_quota)
        return "math" if m_frac <= s_frac else "short"

    def _do_optimizer_step() -> None:
        nonlocal optim_updates, skipped_updates, accum_tokens, accum_kl_val
        if accum_tokens <= 0:
            return
        scaler.unscale_(optimizer)
        # Rescale accumulated gradients from (/256) to exact (/accum_tokens)
        corr = float(ACCUM_TARGET_TOKENS) / float(accum_tokens)
        grads_finite = True
        for p in trainable_params:
            if p.grad is not None:
                p.grad.mul_(corr)
                if not torch.isfinite(p.grad).all():
                    grads_finite = False

        if grads_finite:
            torch.nn.utils.clip_grad_norm_(trainable_params, GRAD_CLIP_NORM)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < scale_before:
                skipped_updates += 1
            else:
                optim_updates += 1
        else:
            skipped_updates += 1
            scaler.update()

        optimizer.zero_grad(set_to_none=True)
        loss_curve.append({
            "update": optim_updates,
            "skipped_updates_cum": skipped_updates,
            "scored_tokens_total": math_scored + short_scored,
            "math_scored": math_scored,
            "short_scored": short_scored,
            "step_tokens": accum_tokens,
            "mean_token_kl": accum_kl_val / float(accum_tokens),
            "lr": float(optimizer.param_groups[0]["lr"]),
        })
        accum_tokens = 0
        accum_kl_val = 0.0

    # Buffer for batched on-policy short-form rollouts (B=4 max 128 tokens <= 256 -> strictly fresh on-policy)
    student.train()
    optimizer.zero_grad(set_to_none=True)

    while True:
        cat = _next_category()
        if cat is None:
            break

        if cat == "math":
            item = math_prompts[m_order[m_ptr % len(m_order)]]
            m_ptr += 1
            rem_cat = math_quota - math_scored
            cap = MATH_CAP
        else:
            item = short_prompts[s_order[s_ptr % len(s_order)]]
            s_ptr += 1
            rem_cat = short_quota - short_scored
            cap = SHORT_CAP

        presentation_idx += 1
        rollout_seed = seed * 100_003 + presentation_idx

        if method == "off_policy":
            assert teacher_pool is not None
            rec = teacher_pool[item["id"]]
            resp_ids_full = rec["response_token_ids"]
            term_reason = rec["termination_reason"]
            used_seed = rec["rollout_seed"]
        else:
            # On-policy: generate fresh rollout from current student checkpoint (no grad)
            student.eval()
            student.config.use_cache = True
            torch.cuda.synchronize()
            tg0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                p_t = torch.tensor([item["prompt_ids"]], dtype=torch.long, device=device)
                set_seed(rollout_seed)
                gen_seq = student.generate(
                    input_ids=p_t,
                    max_new_tokens=cap,
                    do_sample=True,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=0,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )[0, p_t.shape[1] :].cpu().tolist()
            torch.cuda.synchronize()
            student_rollout_time_s += time.perf_counter() - tg0
            student.config.use_cache = False
            student.train()

            if eos_id in gen_seq:
                resp_ids_full = gen_seq[: gen_seq.index(eos_id) + 1]
                term_reason = "eos"
            else:
                resp_ids_full = gen_seq
                term_reason = "max_new_tokens"
            if len(resp_ids_full) == 0:
                resp_ids_full = [eos_id]
                term_reason = "empty_eos_fallback"
            used_seed = rollout_seed

        # Enforce exact category token quota (truncate mid-response if needed)
        truncated_by_quota = False
        if len(resp_ids_full) > rem_cat:
            resp_ids = resp_ids_full[:rem_cat]
            truncated_by_quota = True
        else:
            resp_ids = resp_ids_full

        n_toks = len(resp_ids)

        # Forward KL + backward (accumulating scaled by 1/256)
        kl_sum, t_s, s_fwd_s = compute_forward_kl_sum_microbatch(
            teacher_model, student, item["prompt_ids"], resp_ids, device=device,
        )
        teacher_score_time_s += t_s

        torch.cuda.synchronize()
        tb0 = time.perf_counter()
        scaler.scale(kl_sum / float(ACCUM_TARGET_TOKENS)).backward()
        torch.cuda.synchronize()
        student_fwd_bwd_time_s += s_fwd_s + (time.perf_counter() - tb0)

        kl_scalar = float(kl_sum.detach().item())
        accum_tokens += n_toks
        accum_kl_val += kl_scalar
        if cat == "math":
            math_scored += n_toks
        else:
            short_scored += n_toks

        presentations.append({
            "presentation_idx": presentation_idx,
            "source_id": item["id"],
            "domain": cat,
            "rollout_seed": used_seed,
            "full_response_len": len(resp_ids_full),
            "scored_tokens": n_toks,
            "termination_reason": term_reason,
            "truncated_by_quota": truncated_by_quota,
            "mean_kl": kl_scalar / float(n_toks),
            "response_token_ids": resp_ids,
        })

        if accum_tokens >= ACCUM_TARGET_TOKENS:
            _do_optimizer_step()
            if optim_updates % 25 == 0:
                print(
                    f"  [Distill {method:10s} s={seed}] upd={optim_updates:3d} | "
                    f"toks={math_scored+short_scored:5d}/{total_quota} "
                    f"(M={math_scored}, S={short_scored}) | kl={loss_curve[-1]['mean_token_kl']:.4f}",
                    flush=True,
                )

    # Flush final short update if remaining accumulated tokens > 0
    if accum_tokens > 0:
        _do_optimizer_step()

    total_train_loop_s = time.perf_counter() - t_run0
    peak_gpu_bytes = int(torch.cuda.max_memory_allocated())

    # Save LoRA adapter + presentation log
    adapter_save_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(str(adapter_save_dir))
    write_jsonl(adapter_save_dir / "presentations.jsonl.gz", presentations)

    # Verify merged vs unmerged logits on a fixed 2-prompt batch, and measure merge time
    verify_prompts = [math_prompts[0]["prompt_ids"], short_prompts[0]["prompt_ids"]]
    max_v = max(len(x) for x in verify_prompts)
    v_ids = torch.full((2, max_v), pad_id, dtype=torch.long, device=device)
    v_mask = torch.zeros((2, max_v), dtype=torch.long, device=device)
    for i, x in enumerate(verify_prompts):
        v_ids[i, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
        v_mask[i, : len(x)] = 1

    student.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        unmerged_logits = student(input_ids=v_ids, attention_mask=v_mask, use_cache=False).logits.float().cpu()

    torch.cuda.synchronize()
    tm0 = time.perf_counter()
    merged_model = student.merge_and_unload()
    merged_model = merged_model.to(dtype=torch.float16).eval()
    torch.cuda.synchronize()
    merge_time_s = time.perf_counter() - tm0

    with torch.no_grad():
        merged_logits = merged_model(input_ids=v_ids, attention_mask=v_mask, use_cache=False).logits.float().cpu()
    merge_diff = (unmerged_logits - merged_logits).abs()
    merge_check = {
        "max_abs_logit_diff": float(merge_diff.max().item()),
        "mean_abs_logit_diff": float(merge_diff.mean().item()),
        "top1_last_token_agree": bool(
            (unmerged_logits[:, -1, :].argmax(-1) == merged_logits[:, -1, :].argmax(-1)).all().item()
        ),
    }

    merged_dir = adapter_save_dir.parent / f"{adapter_save_dir.name}_merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(merged_dir))

    del merged_model, student, optimizer, scaler
    clear_cuda()

    offline_prep_s = teacher_pool_gen_time_s if method == "off_policy" else 0.0
    total_end_to_end_cost_s = offline_prep_s + total_train_loop_s + merge_time_s

    summary = {
        "method": method,
        "seed": seed,
        "param_counts": param_counts,
        "math_scored_tokens": math_scored,
        "short_scored_tokens": short_scored,
        "total_scored_tokens": math_scored + short_scored,
        "num_presentations": len(presentations),
        "mean_math_resp_len": float(
            sum(p["full_response_len"] for p in presentations if p["domain"] == "math")
            / max(sum(1 for p in presentations if p["domain"] == "math"), 1)
        ),
        "mean_short_resp_len": float(
            sum(p["full_response_len"] for p in presentations if p["domain"] == "short")
            / max(sum(1 for p in presentations if p["domain"] == "short"), 1)
        ),
        "optimizer_updates": optim_updates,
        "skipped_updates": skipped_updates,
        "costs_seconds": {
            "offline_teacher_pool_gen_s": offline_prep_s,
            "student_rollout_gen_s": student_rollout_time_s,
            "teacher_scoring_s": teacher_score_time_s,
            "student_fwd_bwd_s": student_fwd_bwd_time_s,
            "train_loop_wall_s": total_train_loop_s,
            "adapter_merge_s": merge_time_s,
            "total_end_to_end_s": total_end_to_end_cost_s,
        },
        "peak_gpu_allocated_bytes": peak_gpu_bytes,
        "merge_verification": merge_check,
        "adapter_dir": str(adapter_save_dir),
        "merged_dir": str(merged_dir),
        "loss_curve": loss_curve,
    }
    print(
        f"[Distill {method:10s} s={seed}] DONE | updates={optim_updates} (skip={skipped_updates}) | "
        f"wall={total_train_loop_s:.1f}s (e2e={total_end_to_end_cost_s:.1f}s) | "
        f"merge max_diff={merge_check['max_abs_logit_diff']:.5f} | "
        f"final_kl={loss_curve[-1]['mean_token_kl']:.4f}",
        flush=True,
    )
    return summary
