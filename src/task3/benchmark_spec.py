from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from src.common.env import save_json, set_seed
from src.common.metrics import paired_bootstrap_mean_diff
from src.common.timing import clear_cuda
from src.task3.sampler import (
    analytical_speedup,
    measure_isolated_step_costs,
    solve_breakeven_alpha,
    speculative_generate,
    target_only_generate,
)


# =============================================================================
# Standalone Student Accuracy (Separate Cap: 512 Math, 32 Short Extraction)
# =============================================================================

def _parse_number(s: str) -> Optional[float]:
    s = s.replace(",", "").replace("$", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def extract_gsm8k_gold(answer_text: str) -> Optional[float]:
    if "####" in answer_text:
        tail = answer_text.split("####")[-1].strip()
        m = re.search(r"[-+]?\$?\d[\d,]*(?:\.\d+)?", tail)
        if m:
            return _parse_number(m.group(0))
    return None


def extract_gsm8k_pred(text: str) -> Optional[float]:
    m = re.search(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        return _parse_number(m.group(1))
    boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
    if boxed:
        m2 = re.search(r"[-+]?\$?\d[\d,]*(?:\.\d+)?", boxed[-1])
        if m2:
            return _parse_number(m2.group(0))
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return _parse_number(nums[-1])
    return None


def score_short_form(pred_text: str, gold_text: str) -> Dict[str, Any]:
    pred_clean = pred_text.strip()
    gold_clean = gold_text.strip()

    pred_norm = re.sub(r"\s+", " ", pred_clean).strip(" .\"'`").lower()
    gold_norm = re.sub(r"\s+", " ", gold_clean).strip(" .\"'`").lower()

    exact = int(pred_norm == gold_norm)
    contains = int(gold_norm in pred_norm) if gold_norm else 0

    # Format compliance: single concise line without multi-line chatter, matching basic pattern of gold
    is_single_line = ("\n" not in pred_clean) and (len(pred_clean) <= max(len(gold_clean) * 2 + 12, 48))
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", gold_clean):
        pattern_ok = bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", pred_clean.strip(" .")))
    elif re.fullmatch(r"[-+]?\d+(?:\.\d+)?", gold_clean):
        pattern_ok = bool(re.fullmatch(r"[-+]?\$?\d[\d,]*(?:\.\d+)?", pred_clean.strip(" .")))
    else:
        pattern_ok = is_single_line and len(pred_clean) > 0

    return {
        "exact_match": exact,
        "contains_gold": contains,
        "format_compliant": int(is_single_line and pattern_ok),
    }


@torch.no_grad()
def evaluate_standalone_accuracy(
    draft_specs: List[Tuple[str, str, Optional[str]]],
    tokenizer: Any,
    eval_prompts: List[Dict[str, Any]],
    out_path: Path,
    math_cap: int = 512,
    short_cap: int = 32,
    resume: bool = True,
    smoke_test: bool = False,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Evaluate standalone draft model answer correctness (greedy decoding at answer-appropriate caps:
    512 math, 32 short extraction), flagging truncated and unextractable responses.
    """
    if not smoke_test and resume and out_path.exists():
        print(f"[Task 3 Standalone] Loaded cached {out_path.name}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    math_items = [x for x in eval_prompts if x["domain"] == "math"]
    short_items = [x for x in eval_prompts if x["domain"] == "short"]

    def _batched_greedy(model: torch.nn.Module, items: List[Dict[str, Any]], cap: int, bs: int):
        outs = []
        for s in range(0, len(items), bs):
            batch = items[s : s + bs]
            max_len = max(len(x["prompt_ids"]) for x in batch)
            inp = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
            for i, x in enumerate(batch):
                L = len(x["prompt_ids"])
                inp[i, max_len - L :] = torch.tensor(x["prompt_ids"], dtype=torch.long, device=device)
                mask[i, max_len - L :] = 1
            gen = model.generate(
                input_ids=inp,
                attention_mask=mask,
                max_new_tokens=cap,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
            cont = gen[:, max_len:].cpu().tolist()
            for x, seq in zip(batch, cont):
                if eos_id in seq:
                    toks = seq[: seq.index(eos_id)]
                    truncated = False
                else:
                    toks = seq
                    truncated = True
                text = tokenizer.decode(toks, skip_special_tokens=True)
                outs.append((x, text, len(toks), truncated))
        return outs

    results: Dict[str, Any] = {"decoding": "greedy_standalone_draft", "math_cap": math_cap, "short_cap": short_cap, "models": {}}

    for draft_name, model_ref, rev in draft_specs:
        clear_cuda()
        t0 = time.perf_counter()
        if rev is not None:
            model = AutoModelForCausalLM.from_pretrained(
                model_ref, revision=rev, dtype=torch.float16, attn_implementation="sdpa",
            ).to(device).eval()
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_ref, dtype=torch.float16, attn_implementation="sdpa",
            ).to(device).eval()

        # Math (GSM8K)
        math_outs = _batched_greedy(model, math_items, cap=math_cap, bs=16)
        m_correct = m_unext = m_trunc = 0
        m_lens = []
        for x, text, ntok, trunc in math_outs:
            gold_v = extract_gsm8k_gold(x["gold_answer"])
            pred_v = extract_gsm8k_pred(text)
            if pred_v is None:
                m_unext += 1
            elif gold_v is not None and abs(pred_v - gold_v) < 1e-4:
                m_correct += 1
            if trunc:
                m_trunc += 1
            m_lens.append(ntok)

        # Short-form (familiar vs shifted)
        short_outs = _batched_greedy(model, short_items, cap=short_cap, bs=32)
        s_buckets: Dict[str, List[Dict[str, Any]]] = {"all": [], "short_familiar": [], "short_shifted": []}
        for x, text, ntok, trunc in short_outs:
            sc = score_short_form(text, x["gold_answer"])
            sc["truncated"] = int(trunc)
            sc["len"] = ntok
            s_buckets["all"].append(sc)
            s_buckets[x["workload"]].append(sc)

        def _agg_short(rows):
            if not rows:
                return {"n": 0}
            return {
                "n": len(rows),
                "exact_match": float(np.mean([r["exact_match"] for r in rows])),
                "contains_gold": float(np.mean([r["contains_gold"] for r in rows])),
                "format_compliant": float(np.mean([r["format_compliant"] for r in rows])),
                "truncated_rate": float(np.mean([r["truncated"] for r in rows])),
                "mean_tokens": float(np.mean([r["len"] for r in rows])),
            }

        n_m = max(len(math_outs), 1)
        results["models"][draft_name] = {
            "eval_time_s": time.perf_counter() - t0,
            "gsm8k": {
                "n": len(math_outs),
                "accuracy": m_correct / n_m,
                "unextractable_rate": m_unext / n_m,
                "truncated_rate": m_trunc / n_m,
                "mean_tokens": float(np.mean(m_lens)) if m_lens else 0.0,
            },
            "short_form": {k: _agg_short(v) for k, v in s_buckets.items()},
        }
        r_m = results["models"][draft_name]["gsm8k"]
        r_sf = results["models"][draft_name]["short_form"]
        print(
            f"  [Standalone] {draft_name:20s} | GSM8K acc={r_m['accuracy']*100:5.1f}% (trunc={r_m['truncated_rate']*100:4.1f}%) | "
            f"Short fam={r_sf['short_familiar'].get('exact_match',0)*100:5.1f}% shift={r_sf['short_shifted'].get('exact_match',0)*100:5.1f}%",
            flush=True,
        )
        del model
        clear_cuda()

    save_json(out_path, results)
    return results


# =============================================================================
# Primary Speculative Decoding Benchmarks + Diagnostics + Bootstrap + Amortization
# =============================================================================

def _length_bin(n_toks: int) -> str:
    if n_toks <= 16:
        return "[1,16]"
    if n_toks <= 32:
        return "[17,32]"
    if n_toks < 64:
        return "[33,63]"
    return "[64]"


def _aggregate_prompt_runs(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not records:
        return {"n": 0}
    spec_list = [r["spec"] for r in records]
    tgt_list = [r["target"] for r in records]

    tot_acc = sum(s["accepted"] for s in spec_list)
    tot_exam = sum(s["examined"] for s in spec_list)
    tot_prop = sum(s["proposed"] for s in spec_list)
    tot_rounds = sum(s["rounds"] for s in spec_list)
    tot_out_s = sum(s["num_output_tokens"] for s in spec_list)
    tot_draft_p = sum(s["draft_passes"] for s in spec_list)

    spec_dec_tps = [s["decode_tokens_per_sec"] for s in spec_list]
    tgt_dec_tps = [t["decode_tokens_per_sec"] for t in tgt_list]
    spec_e2e_tps = [s["end_to_end_tokens_per_sec"] for s in spec_list]
    tgt_e2e_tps = [t["end_to_end_tokens_per_sec"] for t in tgt_list]
    dec_speedup_ratios = [s / max(t, 1e-9) for s, t in zip(spec_dec_tps, tgt_dec_tps)]
    e2e_speedup_ratios = [s / max(t, 1e-9) for s, t in zip(spec_e2e_tps, tgt_e2e_tps)]

    # Pooled decode speedup = total_spec_toks/total_spec_decode_s divided by total_tgt_toks/total_tgt_decode_s
    pooled_spec_dec_tps = tot_out_s / max(sum(s["decode_ms"] for s in spec_list) / 1000.0, 1e-9)
    pooled_tgt_dec_tps = sum(t["num_output_tokens"] for t in tgt_list) / max(
        sum(t["decode_ms"] for t in tgt_list) / 1000.0, 1e-9
    )
    pooled_spec_e2e_tps = tot_out_s / max(sum(s["total_ms"] for s in spec_list) / 1000.0, 1e-9)
    pooled_tgt_e2e_tps = sum(t["num_output_tokens"] for t in tgt_list) / max(
        sum(t["total_ms"] for t in tgt_list) / 1000.0, 1e-9
    )

    decomp_keys = ("draft_proposal_ms", "target_verify_ms", "accept_residual_ms", "cache_mgmt_ms", "host_other_ms")
    mean_decomp = {k: float(np.mean([s["round_time_decomp_ms"][k] for s in spec_list])) for k in decomp_keys}
    tot_decomp = sum(mean_decomp.values())
    decomp_fracs = {k: mean_decomp[k] / max(tot_decomp, 1e-9) for k in decomp_keys}

    return {
        "n_prompt_reps": len(records),
        "accepted_over_examined_pooled": tot_acc / max(tot_exam, 1),
        "accepted_over_proposed_pooled": tot_acc / max(tot_prop, 1),
        "accepted_over_examined_prompt_mean": float(np.mean([s["accepted_over_examined"] for s in spec_list])),
        "mean_accepted_prefix_per_verify": tot_acc / max(tot_rounds, 1),
        "target_passes_per_output_token": tot_rounds / max(tot_out_s, 1),
        "draft_passes_per_output_token": tot_draft_p / max(tot_out_s, 1),
        "mean_output_tokens_spec": float(np.mean([s["num_output_tokens"] for s in spec_list])),
        "mean_output_tokens_target": float(np.mean([t["num_output_tokens"] for t in tgt_list])),
        "eos_rate_spec": float(np.mean([int(s["stopped_eos"]) for s in spec_list])),
        "truncated_rate_spec": float(np.mean([int(s["truncated"]) for s in spec_list])),
        "eos_rate_target": float(np.mean([int(t["stopped_eos"]) for t in tgt_list])),
        "mean_prefill_ms_spec": float(np.mean([s["prefill_ms"] for s in spec_list])),
        "mean_decode_ms_spec": float(np.mean([s["decode_ms"] for s in spec_list])),
        "mean_total_ms_spec": float(np.mean([s["total_ms"] for s in spec_list])),
        "mean_prefill_ms_target": float(np.mean([t["prefill_ms"] for t in tgt_list])),
        "mean_decode_ms_target": float(np.mean([t["decode_ms"] for t in tgt_list])),
        "mean_total_ms_target": float(np.mean([t["total_ms"] for t in tgt_list])),
        "mean_decode_tps_spec": float(np.mean(spec_dec_tps)),
        "mean_decode_tps_target": float(np.mean(tgt_dec_tps)),
        "mean_e2e_tps_spec": float(np.mean(spec_e2e_tps)),
        "mean_e2e_tps_target": float(np.mean(tgt_e2e_tps)),
        "pooled_decode_tps_spec": pooled_spec_dec_tps,
        "pooled_decode_tps_target": pooled_tgt_dec_tps,
        "measured_decode_speedup_pooled": pooled_spec_dec_tps / max(pooled_tgt_dec_tps, 1e-9),
        "measured_e2e_speedup_pooled": pooled_spec_e2e_tps / max(pooled_tgt_e2e_tps, 1e-9),
        "measured_decode_speedup_prompt_mean": float(np.mean(dec_speedup_ratios)),
        "measured_e2e_speedup_prompt_mean": float(np.mean(e2e_speedup_ratios)),
        "round_time_decomp_mean_ms": mean_decomp,
        "round_time_decomp_fracs": decomp_fracs,
        "max_peak_alloc_bytes_spec": int(max(s["peak_allocated_bytes"] for s in spec_list)),
        "max_peak_alloc_bytes_target": int(max(t["peak_allocated_bytes"] for t in tgt_list)),
    }


def _run_condition_sweep(
    target_model: torch.nn.Module,
    draft_model: torch.nn.Module,
    tokenizer: Any,
    prompts: List[Dict[str, Any]],
    gamma: int,
    rep: int,
    max_new_tokens: int,
    eos_aware: bool,
    seed_base: int,
    device: str = "cuda",
) -> List[Dict[str, Any]]:
    """
    Run one counterbalanced sweep over prompts, timing an adjacent target-only reference
    for every single prompt (alternating spec-first vs target-first by prompt index and rep).
    """
    eos_id = tokenizer.eos_token_id
    # Warm up both paths once before timing
    warm_p = prompts[0]["prompt_ids"]
    _ = speculative_generate(
        target_model, draft_model, warm_p, gamma=gamma, max_new_tokens=8,
        eos_token_id=eos_id, temperature=1.0, eos_aware=eos_aware, seed=6304,
        detailed_round_timing=True, device=device,
    )
    _ = target_only_generate(
        target_model, warm_p, max_new_tokens=8, eos_token_id=eos_id,
        temperature=1.0, eos_aware=eos_aware, seed=6304, device=device,
    )

    records: List[Dict[str, Any]] = []
    for idx, item in enumerate(prompts):
        p_seed = seed_base + rep * 100_000 + idx * 97
        spec_first = ((idx + rep) % 2 == 0)

        def _do_spec():
            return speculative_generate(
                target_model, draft_model, item["prompt_ids"],
                gamma=gamma, max_new_tokens=max_new_tokens,
                eos_token_id=eos_id, temperature=1.0, eos_aware=eos_aware,
                seed=p_seed, detailed_round_timing=True, device=device,
            )

        def _do_tgt():
            return target_only_generate(
                target_model, item["prompt_ids"],
                max_new_tokens=max_new_tokens, eos_token_id=eos_id,
                temperature=1.0, eos_aware=eos_aware, seed=p_seed + 1, device=device,
            )

        if spec_first:
            s_res = _do_spec()
            t_res = _do_tgt()
        else:
            t_res = _do_tgt()
            s_res = _do_spec()

        # Store text only for the first 6 prompts to keep JSON files compact
        s_text = tokenizer.decode(s_res["generated_ids"], skip_special_tokens=True) if idx < 6 else None
        t_text = tokenizer.decode(t_res["generated_ids"], skip_special_tokens=True) if idx < 6 else None
        s_res_clean = {k: v for k, v in s_res.items() if k != "generated_ids"}
        t_res_clean = {k: v for k, v in t_res.items() if k != "generated_ids"}

        records.append({
            "prompt_id": item["prompt_id"],
            "workload": item["workload"],
            "domain": item["domain"],
            "rep": rep,
            "spec_first": spec_first,
            "spec": s_res_clean,
            "target": t_res_clean,
            "spec_text": s_text,
            "target_text": t_text,
        })
    return records


def run_all_speculative_benchmarks(
    target_model: torch.nn.Module,
    draft_specs: List[Tuple[str, str, Optional[str]]],
    tokenizer: Any,
    eval_prompts: List[Dict[str, Any]],
    distill_summaries: Dict[str, Dict[str, Any]],
    prefix_eval: Dict[str, Any],
    unmerged_adapter_dir: Optional[Path],
    draft_base_id: str,
    draft_base_rev: str,
    out_dir: Path,
    smoke_test: bool = False,
    resume: bool = True,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Steps 2, 6, and 7:
      - Isolated step costs (c, v_gamma) & break-even alpha
      - Primary 120-prompt EOS-aware benchmark (cap 64, gamma in {2, 4}, 2 reps)
      - Fixed-64-token non-EOS throughput diagnostic (24 math prompts, gamma in {2, 4})
      - Unmerged PEFT LoRA wrapper overhead timing
      - Workload & length-bin breakdowns, paired 95% bootstrap CIs, amortized training cost
    """
    bench_dir = out_dir / "spec_sweeps"
    bench_dir.mkdir(parents=True, exist_ok=True)

    gammas = (2, 4)
    n_reps = 1 if smoke_test else 2
    math_diag_prompts = [p for p in eval_prompts if p["domain"] == "math"][: (2 if smoke_test else 24)]

    # 1. Measure isolated step costs c and v_gamma using original 0.5B draft (same architecture as merged drafts)
    iso_path = out_dir / "isolated_step_costs.json"
    if not smoke_test and resume and iso_path.exists():
        iso_costs = json.loads(iso_path.read_text(encoding="utf-8"))
    else:
        orig_name, orig_ref, orig_rev = draft_specs[0]
        orig_draft = AutoModelForCausalLM.from_pretrained(
            orig_ref, revision=orig_rev, dtype=torch.float16, attn_implementation="sdpa",
        ).to(device).eval()
        iso_costs = measure_isolated_step_costs(
            target_model, orig_draft,
            prompt_lengths=(64, 256) if smoke_test else (64, 256, 512),
            gammas=gammas,
            warmup=1 if smoke_test else 3,
            reps=3 if smoke_test else 10,
            device=device,
        )
        save_json(iso_path, iso_costs)
        del orig_draft
        clear_cuda()

    # Use L=256 isolated cost row as the representative mid-length cost model (all rows are saved)
    ref_iso = next((r for r in iso_costs["by_prompt_length"] if r["prompt_len"] == 256), iso_costs["by_prompt_length"][0])
    c_rep = float(ref_iso["c_draft_over_target"])

    # 2. Primary EOS-aware 120-prompt benchmark + fixed-64 math diagnostic per draft
    primary_records: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}
    fixed64_records: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}
    primary_summary: Dict[str, Dict[str, Any]] = {}
    fixed64_summary: Dict[str, Dict[str, Any]] = {}

    for d_idx, (draft_name, model_ref, rev) in enumerate(draft_specs):
        primary_records[draft_name] = {}
        fixed64_records[draft_name] = {}
        primary_summary[draft_name] = {}
        fixed64_summary[draft_name] = {}

        # Check if all sweeps for this draft are already cached
        needed_primary = [
            (g, r) for g in gammas for r in range(n_reps)
            if smoke_test or not resume or not (bench_dir / f"primary_{draft_name}_g{g}_r{r}.json").exists()
        ]
        needed_fixed64 = [
            g for g in gammas
            if smoke_test or not resume or not (bench_dir / f"fixed64_{draft_name}_g{g}.json").exists()
        ]

        draft_model = None
        if needed_primary or needed_fixed64:
            clear_cuda()
            if rev is not None:
                draft_model = AutoModelForCausalLM.from_pretrained(
                    model_ref, revision=rev, dtype=torch.float16, attn_implementation="sdpa",
                ).to(device).eval()
            else:
                draft_model = AutoModelForCausalLM.from_pretrained(
                    model_ref, dtype=torch.float16, attn_implementation="sdpa",
                ).to(device).eval()

        # Counterbalance gamma order across drafts
        gamma_order = gammas if (d_idx % 2 == 0) else tuple(reversed(gammas))
        for g in gamma_order:
            all_reps_g: List[Dict[str, Any]] = []
            for r in range(n_reps):
                spath = bench_dir / f"primary_{draft_name}_g{g}_r{r}.json"
                if not smoke_test and resume and spath.exists():
                    recs = json.loads(spath.read_text(encoding="utf-8"))
                else:
                    assert draft_model is not None
                    t0 = time.perf_counter()
                    recs = _run_condition_sweep(
                        target_model, draft_model, tokenizer, eval_prompts,
                        gamma=g, rep=r, max_new_tokens=64, eos_aware=True,
                        seed_base=6304 + g * 1000, device=device,
                    )
                    save_json(spath, recs)
                    agg_tmp = _aggregate_prompt_runs(recs)
                    print(
                        f"  [Spec Primary] {draft_name:20s} g={g} rep={r} ({time.perf_counter()-t0:.1f}s) | "
                        f"acc/ex={agg_tmp['accepted_over_examined_pooled']:.3f} | "
                        f"dec_S={agg_tmp['measured_decode_speedup_pooled']:.3f}x | "
                        f"e2e_S={agg_tmp['measured_e2e_speedup_pooled']:.3f}x",
                        flush=True,
                    )
                all_reps_g.extend(recs)

            primary_records[draft_name][g] = all_reps_g
            agg_g = _aggregate_prompt_runs(all_reps_g)

            # Analytical model comparison
            v_g = float(ref_iso["gammas"][f"gamma_{g}"]["v_gamma"])
            be_a = solve_breakeven_alpha(g, c_rep, v_g)
            emp_alpha = agg_g["accepted_over_examined_pooled"]
            exp_alpha_bank = (
                prefix_eval.get("by_draft", {})
                .get(draft_name, {})
                .get("teacher", {})
                .get("overall_pos_1_64", {})
                .get("expected_accept", emp_alpha)
            )
            agg_g["cost_model"] = {
                "ref_prompt_len": ref_iso["prompt_len"],
                "c": c_rep,
                "v_gamma": v_g,
                "breakeven_alpha": be_a,
                "analytical_speedup_from_empirical_alpha": analytical_speedup(emp_alpha, g, c_rep, v_g),
                "analytical_speedup_from_teacher_bank_1_minus_tv": analytical_speedup(exp_alpha_bank, g, c_rep, v_g),
                "teacher_bank_expected_accept_1_minus_tv": exp_alpha_bank,
            }

            # Workload & output-length-bin breakdowns
            by_wl = {}
            for wl in ("math", "short_familiar", "short_shifted"):
                sub = [x for x in all_reps_g if x["workload"] == wl]
                by_wl[wl] = _aggregate_prompt_runs(sub)
            by_lbin = {}
            for lbin in ("[1,16]", "[17,32]", "[33,63]", "[64]"):
                sub = [x for x in all_reps_g if _length_bin(x["spec"]["num_output_tokens"]) == lbin]
                by_lbin[lbin] = _aggregate_prompt_runs(sub)

            agg_g["by_workload"] = by_wl
            agg_g["by_output_length_bin"] = by_lbin
            primary_summary[draft_name][f"gamma_{g}"] = agg_g

            # Fixed-64-token non-EOS throughput diagnostic on 24 math prompts
            fpath = bench_dir / f"fixed64_{draft_name}_g{g}.json"
            if not smoke_test and resume and fpath.exists():
                frecs = json.loads(fpath.read_text(encoding="utf-8"))
            else:
                assert draft_model is not None
                frecs = _run_condition_sweep(
                    target_model, draft_model, tokenizer, math_diag_prompts,
                    gamma=g, rep=0, max_new_tokens=64, eos_aware=False,
                    seed_base=7704 + g * 1000, device=device,
                )
                save_json(fpath, frecs)
            fixed64_records[draft_name][g] = frecs
            fixed64_summary[draft_name][f"gamma_{g}"] = _aggregate_prompt_runs(frecs)

        if draft_model is not None:
            del draft_model
            clear_cuda()

    # 3. Unmerged LoRA Wrapper Overhead Timing (24 math prompts at gamma=4 + isolated step cost)
    unmerged_report = None
    if unmerged_adapter_dir is not None and unmerged_adapter_dir.exists():
        unm_path = out_dir / "unmerged_lora_overhead.json"
        if not smoke_test and resume and unm_path.exists():
            unmerged_report = json.loads(unm_path.read_text(encoding="utf-8"))
        else:
            clear_cuda()
            print(f"[Task 3] Benchmarking unmerged LoRA wrapper overhead ({unmerged_adapter_dir.name})...", flush=True)
            base_d = AutoModelForCausalLM.from_pretrained(
                draft_base_id, revision=draft_base_rev, dtype=torch.float16, attn_implementation="sdpa",
            ).to(device)
            unm_model = PeftModel.from_pretrained(base_d, str(unmerged_adapter_dir)).to(device=device, dtype=torch.float16).eval()

            unm_iso = measure_isolated_step_costs(
                target_model, unm_model, prompt_lengths=(256,), gammas=(4,),
                warmup=1 if smoke_test else 3, reps=3 if smoke_test else 10, device=device,
            )
            unm_recs = _run_condition_sweep(
                target_model, unm_model, tokenizer, math_diag_prompts,
                gamma=4, rep=0, max_new_tokens=64, eos_aware=True,
                seed_base=8804, device=device,
            )
            unm_agg = _aggregate_prompt_runs(unm_recs)
            # Compare against merged off_policy_s6304 on the same math prompts
            merged_key = unmerged_adapter_dir.name
            merged_sub = [
                r for r in primary_records.get(merged_key, {}).get(4, [])
                if r["rep"] == 0 and r["prompt_id"] in {p["prompt_id"] for p in math_diag_prompts}
            ]
            merged_agg = _aggregate_prompt_runs(merged_sub) if merged_sub else None

            unmerged_report = {
                "adapter_name": merged_key,
                "num_prompts": len(math_diag_prompts),
                "isolated_cost_L256": unm_iso["by_prompt_length"][0],
                "merged_isolated_draft_step_ms_L256": ref_iso["draft_step1_ms"],
                "unmerged_step_slowdown_vs_merged": (
                    unm_iso["by_prompt_length"][0]["draft_step1_ms"] / max(ref_iso["draft_step1_ms"], 1e-9)
                ),
                "unmerged_spec_gamma4": unm_agg,
                "merged_spec_gamma4_same_prompts": merged_agg,
            }
            save_json(unm_path, unmerged_report)
            print(
                f"  [Unmerged LoRA] draft_step={unm_iso['by_prompt_length'][0]['draft_step1_ms']:.2f}ms vs "
                f"merged={ref_iso['draft_step1_ms']:.2f}ms ({unmerged_report['unmerged_step_slowdown_vs_merged']:.2f}x) | "
                f"spec dec_tps={unm_agg['pooled_decode_tps_spec']:.1f}",
                flush=True,
            )
            del unm_model, base_d
            clear_cuda()

    # 4. Paired 95% Bootstrap CIs (2,000 resamples over prompts, averaging across reps per prompt)
    def _prompt_means(dname: str, g: int, metric: str) -> List[float]:
        by_p: Dict[str, List[float]] = {}
        for r in primary_records[dname][g]:
            if metric == "accept_rate":
                v = r["spec"]["accepted_over_examined"]
            elif metric == "decode_tps":
                v = r["spec"]["decode_tokens_per_sec"]
            elif metric == "decode_speedup":
                v = r["spec"]["decode_tokens_per_sec"] / max(r["target"]["decode_tokens_per_sec"], 1e-9)
            elif metric == "e2e_speedup":
                v = r["spec"]["end_to_end_tokens_per_sec"] / max(r["target"]["end_to_end_tokens_per_sec"], 1e-9)
            else:
                raise ValueError(metric)
            by_p.setdefault(r["prompt_id"], []).append(v)
        return [float(np.mean(by_p[p["prompt_id"]])) for p in eval_prompts if p["prompt_id"] in by_p]

    draft_names = [d[0] for d in draft_specs]
    boot_pairs = []
    for d in draft_names:
        if d != "original_draft":
            boot_pairs.append((d, "original_draft"))
    if "on_policy_s6304" in draft_names and "off_policy_s6304" in draft_names:
        boot_pairs.append(("on_policy_s6304", "off_policy_s6304"))
    if "on_policy_s6305" in draft_names and "off_policy_s6305" in draft_names:
        boot_pairs.append(("on_policy_s6305", "off_policy_s6305"))

    bootstrap_cis: Dict[str, Any] = {}
    for g in gammas:
        bootstrap_cis[f"gamma_{g}"] = {}
        for da, db in boot_pairs:
            bootstrap_cis[f"gamma_{g}"][f"{da}_minus_{db}"] = {
                m: paired_bootstrap_mean_diff(_prompt_means(da, g, m), _prompt_means(db, g, m), n_resamples=2000, seed=6304)
                for m in ("accept_rate", "decode_tps", "decode_speedup", "e2e_speedup")
            }

    # 5. Amortized Deployment Break-Even Calculation (upfront distillation + merge vs per-request savings)
    amortization: Dict[str, Any] = {}
    for dname, dsum in distill_summaries.items():
        upfront_s = float(dsum["costs_seconds"]["total_end_to_end_s"])
        amortization[dname] = {"upfront_distill_and_merge_s": upfront_s, "by_gamma": {}}
        for g in gammas:
            agg_d = primary_summary[dname][f"gamma_{g}"]
            agg_orig = primary_summary["original_draft"][f"gamma_{g}"]
            # Per-request latency change in seconds (positive savings_s means faster!)
            savings_vs_target_s = (agg_d["mean_total_ms_target"] - agg_d["mean_total_ms_spec"]) / 1000.0
            savings_vs_orig_draft_s = (agg_orig["mean_total_ms_spec"] - agg_d["mean_total_ms_spec"]) / 1000.0
            amortization[dname]["by_gamma"][f"gamma_{g}"] = {
                "mean_request_savings_vs_target_s": savings_vs_target_s,
                "breakeven_requests_vs_target": (
                    int(math.ceil(upfront_s / savings_vs_target_s)) if savings_vs_target_s > 0 else None
                ),
                "mean_request_savings_vs_orig_draft_s": savings_vs_orig_draft_s,
                "breakeven_requests_vs_orig_draft": (
                    int(math.ceil(upfront_s / savings_vs_orig_draft_s)) if savings_vs_orig_draft_s > 0 else None
                ),
            }

    # 6. Representative matched-prompt continuations (first 6 prompts at gamma=4, rep=0)
    qual_cases = []
    for idx in range(min(6, len(eval_prompts))):
        pid = eval_prompts[idx]["prompt_id"]
        entry = {
            "prompt_id": pid,
            "workload": eval_prompts[idx]["workload"],
            "prompt_preview": eval_prompts[idx]["prompt"][:200],
            "drafts_gamma4_rep0": {},
        }
        for dname in draft_names:
            rec = next((r for r in primary_records[dname][4] if r["prompt_id"] == pid and r["rep"] == 0), None)
            if rec is not None:
                entry["drafts_gamma4_rep0"][dname] = {
                    "accepted_over_examined": rec["spec"]["accepted_over_examined"],
                    "num_output_tokens": rec["spec"]["num_output_tokens"],
                    "stopped_eos": rec["spec"]["stopped_eos"],
                    "decode_tps": rec["spec"]["decode_tokens_per_sec"],
                    "target_decode_tps": rec["target"]["decode_tokens_per_sec"],
                    "spec_text": rec["spec_text"],
                    "target_text": rec["target_text"],
                }
        qual_cases.append(entry)

    payload = {
        "isolated_step_costs": iso_costs,
        "primary_summary": primary_summary,
        "fixed64_math_diagnostic": fixed64_summary,
        "unmerged_lora_overhead": unmerged_report,
        "paired_bootstrap_cis": bootstrap_cis,
        "amortized_cost_analysis": amortization,
        "qualitative_continuations": qual_cases,
    }
    save_json(out_dir / "speculative_benchmark_results.json", payload)
    return payload
