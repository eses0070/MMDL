"""Single-GPU Qwen3-VL SFT with assistant-only labels."""
import argparse
import json
import os
from pathlib import Path
import re

from PIL import Image
import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoProcessor, Qwen3VLForConditionalGeneration, Trainer, TrainerCallback,
    TrainingArguments, set_seed,
)

SEED = 3407
MODEL = "Qwen/Qwen3-VL-4B-Instruct"
REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
REDESIGN = os.environ.get("MMDL_REDESIGN_SFT") == "1"
MAX_TOKENS = 262144 if REDESIGN else 3072
MAX_PIXELS = 2007040 if REDESIGN else 512 * 32 * 32
IMAGE_TAG = re.compile(r"<image(?:[ _-]?(\d+))?>", re.I)


def user_content(question, images):
    def image(value):
        return {"type": "image", "image": value}

    markers = list(IMAGE_TAG.finditer(question))
    if not markers:
        return [*(image(path) for path in images), {"type": "text", "text": question}]
    if len(markers) != len(images):
        raise ValueError("Image reference count differs from original image count")
    content, start = [], 0
    for index, marker in enumerate(markers):
        if marker[1] and int(marker[1]) != index + 1:
            raise ValueError("Numbered image references do not match source order")
        if marker.start() > start:
            content.append({"type": "text", "text": question[start:marker.start()]})
        content.append(image(images[index]))
        start = marker.end()
    if start < len(question):
        content.append({"type": "text", "text": question[start:]})
    return content


def render_chat(processor, question, target, images):
    content = user_content(question, images)
    messages = [
        {"role": "user", "content": content},
        {"role": "assistant", "content": [{"type": "text", "text": target}]},
    ]
    return processor.apply_chat_template(messages, tokenize=False)


class Collator:
    def __init__(self, processor, root):
        self.processor = processor
        self.processor.tokenizer.padding_side = "right"
        self.root = root
        self.header = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        self.end = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.image_token = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")

    def __call__(self, rows):
        texts, images = [], []
        for row in rows:
            row_images = []
            for path in row["images"]:
                with Image.open(self.root / path) as original:
                    row_images.append(original.convert("RGB"))
            texts.append(render_chat(self.processor, row["question"], row["target"], row_images))
            images.extend(row_images)
        batch = self.processor(text=texts, images=images, truncation=False, padding=True,
                               return_tensors="pt")
        if len(batch["image_grid_thw"]) != len(images):
            raise ValueError("Processor lost image inputs")
        labels = torch.full_like(batch["input_ids"], -100)
        for index, row in enumerate(rows):
            ids = batch["input_ids"][index, batch["attention_mask"][index].bool()].tolist()
            starts = [n + len(self.header) for n, token in enumerate(ids)
                      if token == self.header[0] and ids[n:n + len(self.header)] == self.header]
            if (len(starts) != 1 or self.image_token not in ids
                    or len(ids) != row["tokens"] or len(ids) > MAX_TOKENS):
                raise ValueError(f"Invalid multimodal encoding for {row['sample_id']}, {len(ids)} tokens")
            start = starts[0]
            stop = ids.index(self.end, start)
            if stop == start or self.processor.tokenizer.decode(
                ids[start:stop], clean_up_tokenization_spaces=False
            ) != row["target"]:
                raise ValueError(f"Assistant target changed for {row['sample_id']}")
            labels[index, start:stop + 1] = batch["input_ids"][index, start:stop + 1]
        batch["labels"] = labels
        return batch


def load_processor():
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    processor.image_processor.size = {
        "shortest_edge": 401408 if REDESIGN else processor.image_processor.size["shortest_edge"],
        "longest_edge": MAX_PIXELS,
    }
    return processor


class RedesignTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # Only active shifted targets contribute to causal LM cross-entropy.
        labels = inputs["labels"][:, 1:]
        active = labels.ne(-100)
        base = model.get_base_model()
        outputs = base.model(**{key: value for key, value in inputs.items() if key != "labels"})
        hidden = outputs.last_hidden_state[:, :-1][active]
        targets = labels[active]

        def block_loss(states, target):
            logits = base.lm_head(states).float()
            return torch.nn.functional.cross_entropy(logits, target, reduction="sum")

        partials = [
            torch.utils.checkpoint.checkpoint(block_loss, states, target, use_reentrant=False)
            for states, target in zip(hidden.split(256), targets.split(256), strict=True)
        ]
        loss = torch.stack(partials).sum() / targets.numel()
        return (loss, outputs) if return_outputs else loss


class LongestBatchSmokeTrainer(RedesignTrainer):
    def _get_train_sampler(self, train_dataset=None):
        return torch.utils.data.SequentialSampler(
            self.train_dataset if train_dataset is None else train_dataset
        )


class SmokeMetrics(TrainerCallback):
    def on_pre_optimizer_step(self, args, state, control, model, **kwargs):
        self.parameter = next(p for p in model.parameters()
                              if p.requires_grad and p.grad is not None
                              and torch.count_nonzero(p.grad).item())
        self.before = self.parameter.detach().clone()

    def on_optimizer_step(self, args, state, control, **kwargs):
        if torch.equal(self.parameter, self.before):
            raise RuntimeError("Optimizer did not update the LoRA parameter")
        print(json.dumps({"optimizer_step_verified": True,
                          "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                          "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}), flush=True)


def chunk_large_mlp(module):
    forward = module.forward

    def chunked(hidden):
        if hidden.shape[-2] <= 2048:
            return forward(hidden)
        pieces = [
            torch.utils.checkpoint.checkpoint(forward, part, use_reentrant=False)
            for part in hidden.split(2048, dim=-2)
        ]
        return torch.cat(pieces, dim=-2)

    module.forward = chunked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Select one BF16-capable CUDA device")
    set_seed(SEED)
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    if len(rows) < 8:
        raise ValueError("At least eight multimodal records are required")
    if args.smoke:
        rows = sorted(rows, key=lambda row: row["tokens"], reverse=True)[:8]
    processor = load_processor()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True,
    )
    model.config.use_cache = False
    if REDESIGN:
        for layer in model.model.language_model.layers:
            chunk_large_mlp(layer.mlp)
    projections = ("q_proj", "k_proj", "v_proj", "o_proj")
    targets = [name for name, module in model.named_modules()
               if isinstance(module, torch.nn.Linear) and ".language_model." in name
               and name.rsplit(".", 1)[-1] in projections]
    if not targets:
        raise RuntimeError("No text attention projections found")
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=targets, task_type="CAUSAL_LM",
    ))
    if any(p.requires_grad for name, p in model.named_parameters() if ".visual." in name):
        raise RuntimeError("Vision encoder must stay frozen")
    print("Sequence cap:", MAX_TOKENS, "Image sizes:", processor.image_processor.size, flush=True)
    if args.smoke:
        print("Smoke sequence lengths:", [row["tokens"] for row in rows], flush=True)
    model.print_trainable_parameters()
    arguments = TrainingArguments(
        output_dir=str(args.output), num_train_epochs=2, max_steps=1 if args.smoke else -1,
        learning_rate=2e-5, per_device_train_batch_size=2, gradient_accumulation_steps=4,
        bf16=True, seed=SEED, data_seed=SEED, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch", lr_scheduler_type="cosine", warmup_ratio=0 if args.smoke else 0.03,
        weight_decay=0, max_grad_norm=1, remove_unused_columns=False,
        dataloader_num_workers=2, dataloader_pin_memory=True,
        logging_steps=1 if args.smoke else 5, logging_nan_inf_filter=False,
        save_strategy="no" if args.smoke else ("epoch" if REDESIGN else "steps"), save_steps=50, save_total_limit=3,
        report_to="none",
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "training_args.json").write_text(arguments.to_json_string())
    trainer_type = (LongestBatchSmokeTrainer if args.smoke else RedesignTrainer) if REDESIGN else Trainer
    trainer = trainer_type(
        model=model, args=arguments, train_dataset=rows,
        data_collator=Collator(processor, args.manifest.parent), processing_class=processor,
        callbacks=[SmokeMetrics()] if args.smoke else [],
    )
    # This Qwen3-VL version returns a mean loss per microbatch.
    trainer.model_accepts_loss_kwargs = False
    result = trainer.train(resume_from_checkpoint=args.resume)
    if not torch.isfinite(torch.tensor(result.training_loss)):
        raise RuntimeError("Nonfinite training loss")
    if not args.smoke:
        trainer.save_model()
        trainer.save_state()


if __name__ == "__main__":
    main()
