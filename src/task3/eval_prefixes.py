from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from src.common.data_loader import PA4Data, read_jsonl, write_jsonl
from src.common.env import save_json, set_seed
from src.common.timing import clear_cuda
from src.task3.distill import format_chat_prompt_ids
from src.task3.sampler import speculative_generate


POS_BINS_PRIMARY = [(1, 16), (17, 32), (33, 64)]
POS_BINS_ALL = [(1, 16), (17, 32), (33, 64), (65, 192)]


def load_eval_prompts(data: PA4Data, tokenizer: Any) -> List[Dict[str, Any]]:
    """
    Load the 120 held-out Task 3 test prompts:
      - 60 GSM8K test questions (domain='math')
      - 60 short-form test instructions split into 'short_familiar' (30) vs 'short_shifted' (30).
    """
    train_families = {str(r.get("family", "")) for r in data.short_train()}
    prompts: List[Dict[str, Any]] = []

    for r in data.gsm8k_test():
        q = r["example"]["question"]
        pid = f"GSM8K-{int(r['order']):04d}"
        prompts.append({
            "prompt_id": pid,
            "domain": "math",
            "workload": "math",
            "family": "gsm8k",
            "prompt": q,
            "prompt_ids": format_chat_prompt_ids(tokenizer, q),
            "gold_answer": r["example"]["answer"],
        })

    n_fam = 0
    n_shift = 0
    short_rows = data.short_test()
    for r in short_rows:
        fam = str(r.get("family", ""))
        meta_str = " ".join(
            str(v).lower() for k, v in r.items() if k not in ("input", "answer", "prompt")
        )
        if any(tok in meta_str for tok in ("shift", "unseen", "novel", "transfer", "ood")):
            wl = "short_shifted"
        elif any(tok in meta_str for tok in ("familiar", "seen", "in_dist")):
            wl = "short_familiar"
        else:
            wl = "short_familiar" if fam in train_families else "short_shifted"

        if wl == "short_familiar":
            n_fam += 1
        else:
            n_shift += 1

        prompts.append({
            "prompt_id": str(r["id"]),
            "domain": "short",
            "workload": wl,
            "family": fam,
            "prompt": r["input"],
            "prompt_ids": format_chat_prompt_ids(tokenizer, r["input"]),
            "gold_answer": str(r["answer"]),
        })

    assert n_fam == 30 and n_shift == 30, (
        f"Expected 30 short_familiar + 30 short_shifted, got {n_fam}/{n_shift}. "
        f"Sample rows: {[ {k: v for k, v in r.items() if k != 'input'} for r in short_rows[:3] ]}"
    )
    return prompts

def _sample_bank_positions(pid: str, bank_name: str, seq_len: int) -> List[int]:
    """Exact 4-bin position sampling convention matching atml-pa4-datasets/scripts/setup_data.py."""
    rng = random.Random(f"PA4-banks-v1:6304:{pid}:{bank_name}")
    positions: List[int] = []
    for lo, hi, n in [(1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16)]:
        cands = list(range(lo, min(hi, seq_len) + 1))
        if cands:
            positions.extend(sorted(rng.sample(cands, min(n, len(cands)))))
    return positions


@torch.no_grad()
def generate_exact_spec_prefix_bank(
    target_model: torch.nn.Module,
    orig_draft_model: torch.nn.Module,
    tokenizer: Any,
    eval_prompts: List[Dict[str, Any]],
    out_path: Path,
    gamma: int = 4,
    max_new_tokens: int = 192,
    smoke_test: bool = False,
    device: str = "cuda",
) -> List[Dict[str, Any]]:
    """
    Generate the exact-speculative prefix consistency bank (original 0.5B draft, gamma=4)
    using our student-written exact speculative sampler.
    """
    if not smoke_test and out_path.exists():
        rows = read_jsonl(out_path)
        print(f"[Task 3 Prefixes] Loaded cached exact_spec bank ({len(rows)} records).", flush=True)
        return rows

    bank_name = f"exact_spec_original_gamma{gamma}"
    print(f"[Task 3 Prefixes] Generating {bank_name} bank on {len(eval_prompts)} prompts...", flush=True)
    t0 = time.perf_counter()
    records: List[Dict[str, Any]] = []
    eos_id = tokenizer.eos_token_id

    for j, item in enumerate(eval_prompts):
        seed = 6304 + 10007 * j + 456
        res = speculative_generate(
            target_model,
            orig_draft_model,
            item["prompt_ids"],
            gamma=gamma,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_id,
            temperature=1.0,
            eos_aware=True,
            seed=seed,
            detailed_round_timing=False,
            device=device,
        )
        seq = res["generated_ids"]
        positions = _sample_bank_positions(item["prompt_id"], bank_name, len(seq))
        for pos in positions:
            records.append({
                "prompt_id": item["prompt_id"],
                "domain": item["domain"],
                "workload": item["workload"],
                "bank": bank_name,
                "producing_checkpoint": f"exact_spec_orig_draft_gamma{gamma}",
                "position": pos,
                "prompt": item["prompt"],
                "response_prefix_token_ids": seq[: pos - 1],
                "source_length": len(seq),
                "source_generation_seed": seed,
            })
        if (j + 1) % 30 == 0 or (j + 1) == len(eval_prompts):
            print(f"  [{bank_name}] {j+1}/{len(eval_prompts)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    write_jsonl(out_path, records)
    return records


@torch.no_grad()
def generate_student_policy_prefix_bank(
    student_model: torch.nn.Module,
    tokenizer: Any,
    eval_prompts: List[Dict[str, Any]],
    bank_name: str,
    producing_checkpoint: str,
    out_path: Path,
    max_new_tokens: int = 192,
    batch_size: int = 16,
    seed_offset: int = 700,
    smoke_test: bool = False,
    device: str = "cuda",
) -> List[Dict[str, Any]]:
    """Generate frozen rollout prefix bank from a trained student's own policy (T=1, top_p=1)."""
    if not smoke_test and out_path.exists():
        rows = read_jsonl(out_path)
        print(f"[Task 3 Prefixes] Loaded cached {bank_name} bank ({len(rows)} records).", flush=True)
        return rows

    print(f"[Task 3 Prefixes] Generating {bank_name} ({producing_checkpoint}) on {len(eval_prompts)} prompts...", flush=True)
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    records: List[Dict[str, Any]] = []

    for b_start in range(0, len(eval_prompts), batch_size):
        batch = eval_prompts[b_start : b_start + batch_size]
        max_len = max(len(x["prompt_ids"]) for x in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
        for i, x in enumerate(batch):
            L = len(x["prompt_ids"])
            input_ids[i, max_len - L :] = torch.tensor(x["prompt_ids"], dtype=torch.long, device=device)
            attn_mask[i, max_len - L :] = 1

        gen_seed = 6304 + seed_offset + b_start * 13
        set_seed(gen_seed)
        gen_out = student_model.generate(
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
        for x, raw_seq in zip(batch, cont):
            if eos_id in raw_seq:
                seq = raw_seq[: raw_seq.index(eos_id) + 1]
            else:
                seq = raw_seq
            if len(seq) == 0:
                seq = [eos_id]
            positions = _sample_bank_positions(x["prompt_id"], bank_name, len(seq))
            for pos in positions:
                records.append({
                    "prompt_id": x["prompt_id"],
                    "domain": x["domain"],
                    "workload": x["workload"],
                    "bank": bank_name,
                    "producing_checkpoint": producing_checkpoint,
                    "position": pos,
                    "prompt": x["prompt"],
                    "response_prefix_token_ids": seq[: pos - 1],
                    "source_length": len(seq),
                    "source_generation_seed": gen_seed,
                })

    write_jsonl(out_path, records)
    return records


def _pos_bin_label(pos: int) -> str:
    for lo, hi in POS_BINS_ALL:
        if lo <= pos <= hi:
            return f"[{lo},{hi}]"
    return f">{POS_BINS_ALL[-1][1]}"


def _init_stat_bucket() -> Dict[str, float]:
    return {
        "count": 0,
        "fwd_kl_sum": 0.0,
        "rev_kl_sum": 0.0,
        "tv_sum": 0.0,
        "exp_accept_sum": 0.0,
        "greedy_agree_sum": 0.0,
    }


def _finalize_bucket(b: Dict[str, float]) -> Dict[str, Any]:
    n = int(b["count"])
    if n == 0:
        return {"count": 0}
    return {
        "count": n,
        "forward_kl": b["fwd_kl_sum"] / n,
        "reverse_kl": b["rev_kl_sum"] / n,
        "tv": b["tv_sum"] / n,
        "expected_accept": b["exp_accept_sum"] / n,
        "greedy_agree": b["greedy_agree_sum"] / n,
    }


@torch.no_grad()
def evaluate_drafts_on_prefix_banks(
    target_model: torch.nn.Module,
    draft_specs: List[Tuple[str, str, Optional[str]]],
    tokenizer: Any,
    eval_prompts: List[Dict[str, Any]],
    all_bank_records: List[Dict[str, Any]],
    out_dir: Path,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Evaluate all drafts on identical frozen prefix banks:
      draft_specs: list of (draft_name, model_path_or_id, revision_or_None)
    Uses single forward pass per (bank, prompt_id) after verifying strict prefix nesting.
    """
    prompt_map = {p["prompt_id"]: p for p in eval_prompts}

    # Group records by bank -> prompt_id
    by_bank_prompt: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for r in all_bank_records:
        pid = r["prompt_id"]
        if pid not in prompt_map:
            continue
        by_bank_prompt.setdefault(r["bank"], {}).setdefault(pid, []).append(r)

    bank_names = sorted(by_bank_prompt.keys())
    print(f"[Task 3 Prefixes] Evaluating {len(draft_specs)} drafts across {len(bank_names)} banks: {bank_names}", flush=True)

    # Verify prefix nesting once and prepare compact per-(bank, prompt_id) evaluation items
    grouped_eval: Dict[str, List[Dict[str, Any]]] = {}
    bank_length_stats: Dict[str, Dict[str, Any]] = {}

    for bname in bank_names:
        items = []
        lengths_all = []
        lengths_by_wl: Dict[str, List[int]] = {}
        for pid, rows in sorted(by_bank_prompt[bname].items()):
            rows_sorted = sorted(rows, key=lambda x: int(x["position"]))
            longest = rows_sorted[-1]["response_prefix_token_ids"]
            nested_ok = True
            for r in rows_sorted:
                pref = r["response_prefix_token_ids"]
                if len(pref) != int(r["position"]) - 1 or longest[: len(pref)] != pref:
                    nested_ok = False
                    break
            assert nested_ok, f"Prefix nesting failed for bank={bname}, prompt_id={pid}"
            wl = prompt_map[pid]["workload"]
            src_len = int(rows_sorted[0].get("source_length", len(longest) + 1))
            lengths_all.append(src_len)
            lengths_by_wl.setdefault(wl, []).append(src_len)
            items.append({
                "prompt_id": pid,
                "workload": wl,
                "prompt_ids": prompt_map[pid]["prompt_ids"],
                "longest_prefix": longest,
                "positions": [int(r["position"]) for r in rows_sorted],
            })
        grouped_eval[bname] = items
        bank_length_stats[bname] = {
            "num_prompts": len(items),
            "num_positions": sum(len(x["positions"]) for x in items),
            "mean_source_length": float(np.mean(lengths_all)) if lengths_all else 0.0,
            "by_workload_mean_length": {k: float(np.mean(v)) for k, v in sorted(lengths_by_wl.items())},
        }

    # Select 4 fixed prompts (2 math, 1 familiar short, 1 shifted short) on teacher bank for aligned disagreements
    disagree_pids = set()
    for wl_target, need in [("math", 2), ("short_familiar", 1), ("short_shifted", 1)]:
        cnt = 0
        for it in grouped_eval.get("teacher", []):
            if it["workload"] == wl_target:
                disagree_pids.add(it["prompt_id"])
                cnt += 1
                if cnt >= need:
                    break
    disagree_records: Dict[Tuple[str, int], Dict[str, Any]] = {}

    # Compute teacher log-probs on the fly per bank, one draft at a time (keeps VRAM < 5 GB)
    # Optimization: evaluate all drafts on a bank? Even faster: cache teacher log-probs on CPU?
    # Note: 120 prompts * 32 positions * 151k vocab * 2 bytes = 1.1 GB -> fits easily on CPU, or just run teacher per draft (120 fwd passes = 6s!).
    # Running teacher per draft takes only ~6s per bank and uses ZERO extra RAM.
    results_by_draft: Dict[str, Dict[str, Any]] = {}

    for draft_name, model_ref, rev in draft_specs:
        clear_cuda()
        t_d0 = time.perf_counter()
        if rev is not None:
            draft_model = AutoModelForCausalLM.from_pretrained(
                model_ref, revision=rev, dtype=torch.float16, attn_implementation="sdpa",
            ).to(device).eval()
        else:
            draft_model = AutoModelForCausalLM.from_pretrained(
                model_ref, dtype=torch.float16, attn_implementation="sdpa",
            ).to(device).eval()

        draft_res: Dict[str, Any] = {}
        for bname in bank_names:
            overall_1_64 = _init_stat_bucket()
            overall_all = _init_stat_bucket()
            by_workload_1_64: Dict[str, Dict[str, float]] = {}
            by_pos_bin: Dict[str, Dict[str, float]] = {}
            by_wl_pos: Dict[str, Dict[str, float]] = {}

            for it in grouped_eval[bname]:
                p_ids = it["prompt_ids"]
                L_p = len(p_ids)
                full_ids = p_ids + it["longest_prefix"]
                inp = torch.tensor([full_ids], dtype=torch.long, device=device)
                pos_list = it["positions"]
                idx_t = torch.tensor([L_p + pos - 2 for pos in pos_list], dtype=torch.long, device=device)

                t_logits = target_model(input_ids=inp, use_cache=False).logits[0, idx_t, :].float()  # [M, V]
                d_logits = draft_model(input_ids=inp, use_cache=False).logits[0, idx_t, :].float()  # [M, V]

                log_p = F.log_softmax(t_logits, dim=-1)
                log_q = F.log_softmax(d_logits, dim=-1)
                p = log_p.exp()
                q = log_q.exp()

                fwd_kl = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
                rev_kl = (q * (log_q - log_p)).sum(dim=-1).clamp_min(0.0)
                tv = 0.5 * (p - q).abs().sum(dim=-1)
                exp_acc = 1.0 - tv
                t_top1 = t_logits.argmax(dim=-1)
                d_top1 = d_logits.argmax(dim=-1)
                agree = (t_top1 == d_top1).float()

                wl = it["workload"]
                if wl not in by_workload_1_64:
                    by_workload_1_64[wl] = _init_stat_bucket()

                for j, pos in enumerate(pos_list):
                    fk = float(fwd_kl[j].item())
                    rk = float(rev_kl[j].item())
                    tv_v = float(tv[j].item())
                    ea = float(exp_acc[j].item())
                    ag = float(agree[j].item())
                    pbin = _pos_bin_label(pos)
                    wp_key = f"{wl}|{pbin}"

                    for bkt in (
                        overall_all,
                        by_pos_bin.setdefault(pbin, _init_stat_bucket()),
                        by_wl_pos.setdefault(wp_key, _init_stat_bucket()),
                    ):
                        bkt["count"] += 1
                        bkt["fwd_kl_sum"] += fk
                        bkt["rev_kl_sum"] += rk
                        bkt["tv_sum"] += tv_v
                        bkt["exp_accept_sum"] += ea
                        bkt["greedy_agree_sum"] += ag

                    if pos <= 64:
                        for bkt in (overall_1_64, by_workload_1_64[wl]):
                            bkt["count"] += 1
                            bkt["fwd_kl_sum"] += fk
                            bkt["rev_kl_sum"] += rk
                            bkt["tv_sum"] += tv_v
                            bkt["exp_accept_sum"] += ea
                            bkt["greedy_agree_sum"] += ag

                    # Capture aligned disagreements on curated teacher-bank subset (first 3 positions <= 32)
                    if bname == "teacher" and it["prompt_id"] in disagree_pids and j < 3:
                        dkey = (it["prompt_id"], pos)
                        if dkey not in disagree_records:
                            prefix_text = tokenizer.decode(it["longest_prefix"][: pos - 1], skip_special_tokens=False)
                            disagree_records[dkey] = {
                                "prompt_id": it["prompt_id"],
                                "workload": wl,
                                "position": pos,
                                "response_prefix_tail": prefix_text[-120:],
                                "teacher_top1_token": tokenizer.decode([int(t_top1[j].item())]),
                                "teacher_top1_prob": round(float(p[j, t_top1[j]].item()), 4),
                                "drafts": {},
                            }
                        disagree_records[dkey]["drafts"][draft_name] = {
                            "draft_top1_token": tokenizer.decode([int(d_top1[j].item())]),
                            "draft_top1_prob": round(float(q[j, d_top1[j]].item()), 4),
                            "forward_kl": round(fk, 4),
                            "tv": round(tv_v, 4),
                            "expected_accept": round(ea, 4),
                            "greedy_agree": bool(ag > 0.5),
                        }

            draft_res[bname] = {
                "overall_pos_1_64": _finalize_bucket(overall_1_64),
                "overall_all_positions": _finalize_bucket(overall_all),
                "by_workload_pos_1_64": {k: _finalize_bucket(v) for k, v in sorted(by_workload_1_64.items())},
                "by_position_bin": {k: _finalize_bucket(v) for k, v in sorted(by_pos_bin.items())},
                "by_workload_and_pos_bin": {k: _finalize_bucket(v) for k, v in sorted(by_wl_pos.items())},
            }

        results_by_draft[draft_name] = draft_res
        t_ov = draft_res.get("teacher", {}).get("overall_pos_1_64", {})
        print(
            f"  [Prefixes] {draft_name:20s} ({time.perf_counter()-t_d0:.1f}s) | "
            f"teacher(1-64): fwdKL={t_ov.get('forward_kl', 0):.4f} revKL={t_ov.get('reverse_kl', 0):.4f} "
            f"TV={t_ov.get('tv', 0):.4f} 1-TV={t_ov.get('expected_accept', 0):.4f}",
            flush=True,
        )
        del draft_model
        clear_cuda()

    # Distributional consistency check: teacher vs exact_spec_original_gamma4
    consistency_check = {}
    spec_bank_key = next((k for k in bank_names if k.startswith("exact_spec_original")), None)
    if "teacher" in bank_names and spec_bank_key is not None:
        for dname in results_by_draft:
            t_m = results_by_draft[dname]["teacher"]["overall_pos_1_64"]
            s_m = results_by_draft[dname][spec_bank_key]["overall_pos_1_64"]
            consistency_check[dname] = {
                "teacher_expected_accept": t_m.get("expected_accept"),
                "exact_spec_expected_accept": s_m.get("expected_accept"),
                "diff_expected_accept": (s_m.get("expected_accept", 0.0) - t_m.get("expected_accept", 0.0)),
                "teacher_forward_kl": t_m.get("forward_kl"),
                "exact_spec_forward_kl": s_m.get("forward_kl"),
                "teacher_mean_len": bank_length_stats["teacher"]["mean_source_length"],
                "exact_spec_mean_len": bank_length_stats[spec_bank_key]["mean_source_length"],
            }

    payload = {
        "bank_length_stats": bank_length_stats,
        "by_draft": results_by_draft,
        "teacher_vs_exact_spec_consistency": consistency_check,
        "aligned_prefix_disagreements": list(disagree_records.values()),
    }
    save_json(out_dir / "prefix_bank_evaluation.json", payload)
    return payload
