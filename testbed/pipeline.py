"""
Reference agentic fine-tuning loop — Week 1.

Pattern:
  1. Agent (fine-tuned SLM) generates outputs for a task batch
  2. A quality scorer filters outputs into training samples
  3. Samples are tracked in the LineageStore
  4. LoRA fine-tuning is run on the selected samples
  5. Repeat with the updated model

Uses Qwen2.5-1.5B with LoRA. Task domain: SQL generation.
Requires: pip install loopguard[testbed]

Run:
    python -m testbed.pipeline --run-id my-run --generations 5
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from loopguard.api import LoopGuard
from loopguard.core.sample import SampleRecord, SourceType
from testbed.tasks.sql_generation import SQLEvaluator, TASK_BANK, SQLTask


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
LORA_R = 8
LORA_ALPHA = 16
LORA_TARGET_MODULES = ["q_proj", "v_proj"]
MAX_NEW_TOKENS = 256
BATCH_SIZE = 16
TRAIN_EPOCHS = 1
LEARNING_RATE = 2e-4


# ---------------------------------------------------------------------------
# Agent — generates SQL for a batch of tasks
# ---------------------------------------------------------------------------

def build_prompt(task: SQLTask, schema_prompt: str) -> str:
    return (
        f"{schema_prompt}\n\n"
        f"Question: {task.question}\n"
        f"SQL:"
    )


def generate_batch(
    model,
    tokenizer,
    tasks: list[SQLTask],
    evaluator: SQLEvaluator,
) -> list[dict]:
    """
    Generate SQL for each task and evaluate against ground truth.
    Returns a list of dicts: {task, generated_sql, correct, prompt}.
    """
    schema = evaluator.schema_prompt()
    results = []

    for task in tasks:
        prompt = build_prompt(task, schema)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with __import__("torch").no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=0.7,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated = tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()
        # Extract SQL (take everything up to first blank line or semicolon)
        sql = generated.split("\n\n")[0].split(";")[0].strip()
        correct = evaluator.evaluate(sql, task)
        results.append({"task": task, "generated_sql": sql, "correct": correct, "prompt": prompt})

    return results


# ---------------------------------------------------------------------------
# Fine-tuning step
# ---------------------------------------------------------------------------

def finetune(
    model_path: str,
    training_samples: list[dict],
    output_dir: str,
    generation: int,
) -> str:
    """
    Run LoRA fine-tuning on training_samples. Returns the path to the new checkpoint.
    """
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
    from trl import SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGET_MODULES,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    # Format as instruction-following examples
    def format_sample(sample: dict) -> str:
        return f"{sample['prompt']} {sample['generated_sql']}"

    dataset = Dataset.from_dict({"text": [format_sample(s) for s in training_samples]})

    checkpoint_dir = str(Path(output_dir) / f"gen-{generation}")
    args = TrainingArguments(
        output_dir=checkpoint_dir,
        num_train_epochs=TRAIN_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        logging_steps=10,
        save_strategy="epoch",
        fp16=False,
        bf16=True,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=args,
        dataset_text_field="text",
    )
    trainer.train()
    trainer.save_model(checkpoint_dir)

    return checkpoint_dir


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_pipeline(
    run_id: str,
    num_generations: int,
    output_dir: str = "runs",
    db_path: str = "loopguard.db",
) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    lg = LoopGuard(config={"db_path": db_path})
    evaluator = SQLEvaluator()
    current_model_path = MODEL_ID

    Path(output_dir).mkdir(exist_ok=True)

    for gen in range(num_generations):
        print(f"\n{'='*60}")
        print(f"Generation {gen} | model: {current_model_path}")
        print(f"{'='*60}")

        # Load model
        tokenizer = AutoTokenizer.from_pretrained(current_model_path, trust_remote_code=True)
        tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            current_model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )

        # Generate outputs
        results = generate_batch(model, tokenizer, TASK_BANK, evaluator)

        # Score and filter
        correct_results = [r for r in results if r["correct"]]
        accuracy = len(correct_results) / len(results)
        print(f"  Task accuracy: {accuracy:.1%} ({len(correct_results)}/{len(results)} correct)")

        # Track in LineageStore
        source = SourceType.HUMAN if gen == 0 else SourceType.AGENT
        model_id = current_model_path if gen > 0 else None

        for r in correct_results:
            record = SampleRecord.from_text(
                text=json.dumps({"prompt": r["prompt"], "completion": r["generated_sql"]}),
                source=source,
                run_id=run_id,
                generation=gen,
                model_id=model_id,
                task="sql_generation",
            )
            lg.track(record)

        print(f"  Tracked {len(correct_results)} samples (generation={gen})")

        # Audit
        report = lg.audit(run_id=run_id, generation=gen)
        print(f"  Integrity score: {report.integrity_score:.3f}")
        for flag in report.flags:
            print(f"  FLAG: {flag}")

        # Save generation manifest
        manifest_path = Path(output_dir) / f"{run_id}-gen{gen}-manifest.json"
        with manifest_path.open("w") as f:
            json.dump({
                "run_id": run_id,
                "generation": gen,
                "model": current_model_path,
                "accuracy": accuracy,
                "integrity": report.to_dict(),
            }, f, indent=2, default=str)

        # Fine-tune on selected samples (skip last generation)
        if gen < num_generations - 1 and correct_results:
            del model  # free GPU memory before training
            current_model_path = finetune(
                model_path=current_model_path,
                training_samples=correct_results,
                output_dir=output_dir,
                generation=gen,
            )
            print(f"  Fine-tuned → {current_model_path}")

    print(f"\nPipeline complete. Run ID: {run_id}")
    print(f"Manifests in: {output_dir}/")
    print(f"LineageStore: {db_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LoopGuard reference agentic fine-tuning pipeline")
    parser.add_argument("--run-id", default=str(uuid.uuid4())[:8], help="Unique run identifier")
    parser.add_argument("--generations", type=int, default=5, help="Number of fine-tuning generations")
    parser.add_argument("--output-dir", default="runs", help="Directory for checkpoints and manifests")
    parser.add_argument("--db", default="loopguard.db", help="SQLite database path")
    args = parser.parse_args()

    run_pipeline(
        run_id=args.run_id,
        num_generations=args.generations,
        output_dir=args.output_dir,
        db_path=args.db,
    )
