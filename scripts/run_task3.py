from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.common.data_loader import PA4Data
from src.common.env import collect_run_metadata, save_json, set_seed
from src.common.timing import clear_cuda
from src.task3.benchmark_spec import evaluate_standalone_accuracy, run_all_speculative_benchmarks
from src.task3.distill import (
    build_training_prompt_pools,
    prepare_off_policy_teacher_pool,
    train_distillation_run,
    verify_tokenizer_agreement,
)
from src.task3.eval_prefixes import (
    evaluate_drafts_on_prefix_banks,
    generate_exact_spec_prefix_bank,
    generate_student_policy_prefix_bank,
    load_eval_prompts,
)
from src.task3.sampler import (
    run_markov_chi2_validation,
    validate_real_model_cache_consistency,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ATML PA4 Task 3: Policy Distillation & Speculative Decoding")
    p.add_argument("--data-root", type=str, default="atml-pa4-datasets")
    p.add_argument("--out-dir", type=str, default="results/task3")
    p.add_argument("--ckpt-dir", type=str, default="/kaggle/working/task3_ckpts")
    p.add_argument("--smoke-test", action="store_true", help="Fast ~3 min end-to-end verification of all 7 steps")
    p.add_argument("--resume", action="store_true", help="Reuse completed checkpoints and benchmark sweeps")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(6304)
    smoke = args.smoke_test
    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if smoke:
        print("=== [Task 3] SMOKE TEST MODE (verifying all 7 steps end-to-end on tiny slices) ===", flush=True)

    data = PA4Data(data_root)
    target_id, target_rev = data.model_spec("model_target")
    draft_id, draft_rev = data.model_spec("model_draft")

    target_tok = AutoTokenizer.from_pretrained(target_id, revision=target_rev, use_fast=True)
    draft_tok = AutoTokenizer.from_pretrained(draft_id, revision=draft_rev, use_fast=True)
    tok_check = verify_tokenizer_agreement(target_tok, draft_tok)
    print(f"[Task 3] Tokenizer agreement check PASS: {tok_check}", flush=True)

    # =========================================================================
    # Step 1a: Exact Speculative Sampler 100,000-Trial Markov Chi-Squared Test
    # =========================================================================
    markov_path = out_dir / "step1_markov_validation.json"
    if not smoke and args.resume and markov_path.exists():
        markov_res = json.loads(markov_path.read_text(encoding="utf-8"))
        print("[Task 3 Step 1] Loaded cached Markov chi2 validation.", flush=True)
    else:
        markov_res = run_markov_chi2_validation(n_trials=10_000 if smoke else 100_000, seed=6304)
        save_json(markov_path, markov_res)

    # Load fixed FP16 target model once (kept resident across Task 3; ~3.1 GB VRAM)
    print(f"[Task 3] Loading fixed target {target_id} @ {target_rev}...", flush=True)
    target_model = AutoModelForCausalLM.from_pretrained(
        target_id, revision=target_rev, dtype=torch.float16, attn_implementation="sdpa",
    ).to("cuda").eval()

    # Step 1b: Real-model cache rollback & self-speculation check
    orig_draft = AutoModelForCausalLM.from_pretrained(
        draft_id, revision=draft_rev, dtype=torch.float16, attn_implementation="sdpa",
    ).to("cuda").eval()
    real_cache_check = validate_real_model_cache_consistency(target_model, orig_draft, target_tok)
    save_json(out_dir / "step1_real_model_cache_check.json", real_cache_check)

    # Prepare train & eval prompt pools
    math_train, short_train = build_training_prompt_pools(data.gsm8k_train(), data.short_train(), target_tok)
    eval_prompts = load_eval_prompts(data, target_tok)

    if smoke:
        math_train = math_train[:6]
        short_train = short_train[:6]
        # 2 math + 2 familiar short + 2 shifted short
        eval_prompts = (
            [p for p in eval_prompts if p["workload"] == "math"][:2]
            + [p for p in eval_prompts if p["workload"] == "short_familiar"][:2]
            + [p for p in eval_prompts if p["workload"] == "short_shifted"][:2]
        )
        train_seeds = [6304]
        math_quota, short_quota = 120, 40
    else:
        train_seeds = [6304, 6305]
        math_quota, short_quota = 30_000, 10_000

    # Generate exact_spec_original_gamma4 prefix bank while orig_draft is already loaded
    bank_cache_dir = ckpt_dir / "prefix_banks"
    bank_cache_dir.mkdir(parents=True, exist_ok=True)
    exact_spec_bank = generate_exact_spec_prefix_bank(
        target_model, orig_draft, target_tok, eval_prompts,
        out_path=bank_cache_dir / "exact_spec_original_gamma4.jsonl.gz",
        gamma=4, max_new_tokens=64 if smoke else 192, smoke_test=smoke,
    )

    # Free original draft before distillation
    del orig_draft
    clear_cuda()

    # =========================================================================
    # Steps 3 & 4: Off-Policy and On-Policy LoRA Distillation
    # =========================================================================
    teacher_pool_path = ckpt_dir / "teacher_train_rollout_pool.jsonl.gz"
    teacher_pool, teacher_pool_gen_s = prepare_off_policy_teacher_pool(
        target_model, target_tok, math_train, short_train,
        cache_path=teacher_pool_path, smoke_test=smoke,
    )

    distill_summaries: Dict[str, Dict[str, Any]] = {}
    for method in ("off_policy", "on_policy"):
        for seed in train_seeds:
            run_name = f"{method}_s{seed}"
            sum_path = out_dir / f"distill_{run_name}.json"
            adapter_dir = ckpt_dir / run_name
            merged_dir = ckpt_dir / f"{run_name}_merged"

            if not smoke and args.resume and sum_path.exists() and merged_dir.exists():
                dsum = json.loads(sum_path.read_text(encoding="utf-8"))
                print(f"[Task 3 Distill] Loaded cached {run_name}", flush=True)
            else:
                dsum = train_distillation_run(
                    method=method,
                    seed=seed,
                    teacher_model=target_model,
                    draft_model_id=draft_id,
                    draft_rev=draft_rev,
                    tokenizer=target_tok,
                    math_prompts=math_train,
                    short_prompts=short_train,
                    teacher_pool=teacher_pool if method == "off_policy" else None,
                    teacher_pool_gen_time_s=teacher_pool_gen_s,
                    adapter_save_dir=adapter_dir,
                    math_quota=math_quota,
                    short_quota=short_quota,
                )
                save_json(sum_path, dsum)
            distill_summaries[run_name] = dsum

    # Assemble all draft specs: original + merged trained drafts
    draft_specs: List[Tuple[str, str, Optional[str]]] = [
        ("original_draft", draft_id, draft_rev),
    ]
    for run_name, dsum in distill_summaries.items():
        draft_specs.append((run_name, dsum["merged_dir"], None))

    # =========================================================================
    # Step 5: Common-Prefix & Own-Student Rollout Bank Evaluation
    # =========================================================================
    all_bank_records: List[Dict[str, Any]] = []
    locked_bank_path = data.bank_dir / "prefix_banks_locked.jsonl.gz"
    if locked_bank_path.exists():
        all_bank_records.extend(data.prefix_banks())
    else:
        assert smoke, f"Missing {locked_bank_path}! Run `python scripts/setup_data.py --prefix-banks` first."
        # In smoke-test mode if --prefix-banks wasn't run yet, generate tiny teacher & original_draft banks
        all_bank_records.extend(
            generate_student_policy_prefix_bank(
                target_model, target_tok, eval_prompts,
                bank_name="teacher", producing_checkpoint=target_id,
                out_path=bank_cache_dir / "smoke_teacher.jsonl.gz",
                max_new_tokens=64, batch_size=8, seed_offset=10, smoke_test=True,
            )
        )
        od_tmp = AutoModelForCausalLM.from_pretrained(
            draft_id, revision=draft_rev, dtype=torch.float16, attn_implementation="sdpa",
        ).to("cuda").eval()
        all_bank_records.extend(
            generate_student_policy_prefix_bank(
                od_tmp, target_tok, eval_prompts,
                bank_name="original_draft", producing_checkpoint=draft_id,
                out_path=bank_cache_dir / "smoke_orig_draft.jsonl.gz",
                max_new_tokens=64, batch_size=8, seed_offset=20, smoke_test=True,
            )
        )
        del od_tmp
        clear_cuda()

    all_bank_records.extend(exact_spec_bank)

    # Generate frozen own-student rollout banks for every trained student
    for idx_s, (run_name, dsum) in enumerate(distill_summaries.items()):
        stu_m = AutoModelForCausalLM.from_pretrained(
            dsum["merged_dir"], dtype=torch.float16, attn_implementation="sdpa",
        ).to("cuda").eval()
        stu_bank = generate_student_policy_prefix_bank(
            stu_m, target_tok, eval_prompts,
            bank_name=f"student_{run_name}",
            producing_checkpoint=run_name,
            out_path=bank_cache_dir / f"student_{run_name}.jsonl.gz",
            max_new_tokens=64 if smoke else 192,
            batch_size=16,
            seed_offset=900 + idx_s * 100,
            smoke_test=smoke,
        )
        all_bank_records.extend(stu_bank)
        del stu_m
        clear_cuda()

    prefix_eval_path = out_dir / "prefix_bank_evaluation.json"
    if not smoke and args.resume and prefix_eval_path.exists():
        prefix_eval = json.loads(prefix_eval_path.read_text(encoding="utf-8"))
        print("[Task 3 Prefixes] Loaded cached prefix_bank_evaluation.json", flush=True)
    else:
        prefix_eval = evaluate_drafts_on_prefix_banks(
            target_model, draft_specs, target_tok, eval_prompts, all_bank_records, out_dir=out_dir,
        )

    # =========================================================================
    # Steps 2, 6, 7a: Speculative Decoding Benchmarks & Cost Analysis
    # =========================================================================
    unmerged_dir = Path(distill_summaries["off_policy_s6304"]["adapter_dir"]) if "off_policy_s6304" in distill_summaries else None
    spec_results = run_all_speculative_benchmarks(
        target_model=target_model,
        draft_specs=draft_specs,
        tokenizer=target_tok,
        eval_prompts=eval_prompts,
        distill_summaries=distill_summaries,
        prefix_eval=prefix_eval,
        unmerged_adapter_dir=unmerged_dir,
        draft_base_id=draft_id,
        draft_base_rev=draft_rev,
        out_dir=out_dir,
        smoke_test=smoke,
        resume=args.resume,
    )

    # Free target model before standalone draft accuracy evaluation
    del target_model
    clear_cuda()

    # =========================================================================
    # Step 7b: Standalone Student Answer Accuracy (512 Math / 32 Short)
    # =========================================================================
    standalone_res = evaluate_standalone_accuracy(
        draft_specs=draft_specs,
        tokenizer=target_tok,
        eval_prompts=eval_prompts,
        out_path=out_dir / "standalone_student_accuracy.json",
        math_cap=64 if smoke else 512,
        short_cap=32,
        resume=args.resume,
        smoke_test=smoke,
    )

    # Save master Task 3 metadata & index
    master = {
        "metadata": collect_run_metadata(
            data_root,
            extra={
                "task": "task3_distillation_speculative_decoding",
                "smoke_test": smoke,
                "target_model": f"{target_id}@{target_rev}",
                "draft_model": f"{draft_id}@{draft_rev}",
                "tokenizer_agreement": tok_check,
                "train_seeds": train_seeds,
                "math_quota": math_quota,
                "short_quota": short_quota,
            },
        ),
        "step1_markov_summary": {
            "exact_gamma2_p": markov_res["exact_gamma2"]["p_value"],
            "exact_gamma3_p": markov_res["exact_gamma3"]["p_value"],
            "broken_control_p": markov_res["broken_control_gamma2"]["p_value"],
        },
        "step1_real_model_cache_check": real_cache_check,
        "distillation_runs": {
            k: {m: v for m, v in d.items() if m != "loss_curve"} for k, d in distill_summaries.items()
        },
        "standalone_accuracy_file": "standalone_student_accuracy.json",
        "prefix_eval_file": "prefix_bank_evaluation.json",
        "spec_benchmark_file": "speculative_benchmark_results.json",
    }
    save_json(out_dir / "task3_master_summary.json", master)
    tag = "SMOKE TEST PASSED" if smoke else "COMPLETE"
    print(f"\n[Task 3] {tag}! Saved task3_master_summary.json and all detailed artifacts.", flush=True)


if __name__ == "__main__":
    main()
