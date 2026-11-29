import math
import random
import re
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from model1 import ModelConfig, Transformer

@dataclass
class TrainConfig:
    max_lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    warmup_steps: int = 100
    max_steps: int = 5000
    use_checkpoint: bool = False
    pure_bf16: bool = False
    grad_accum_steps: int = 8
    max_grad_norm: float = 1.0
    aux_loss_alpha: float = 0.01
    eval_interval: int = 250
    log_interval: int = 10
    pad_id: int = 0
    device: str = "cuda"

def configure_optimizers(
    model: nn.Module,
    max_lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    decay_params = []
    no_decay_params = []
    for p in model.parameters():
        if p.requires_grad:
            if p.ndim >= 2:
                decay_params.append(p)
            else:
                no_decay_params.append(p)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=max_lr, betas=(0.9, 0.95))


def get_lr(
    step: int,
    warmup_steps: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr

    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def count_parameters(model: nn.Module, cfg: ModelConfig) -> tuple[int, int]:
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    inactive_experts_per_layer = cfg.num_experts - cfg.top_k
    params_per_expert = 3 * cfg.d_model * cfg.d_expert
    inactive_params = cfg.n_layers * inactive_experts_per_layer * params_per_expert

    active_params = total_params - inactive_params
    return total_params, active_params


class PackedTokenDataset(Dataset):
    def __init__(self, token_ids: list[int], seq_len: int):
        self.seq_len = seq_len
        block_size = seq_len + 1
        n_blocks = len(token_ids) // block_size
        data = torch.tensor(token_ids[: n_blocks * block_size], dtype=torch.long)
        self.blocks = data.view(n_blocks, block_size)

    def __len__(self) -> int:
        return self.blocks.size(0)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.blocks[idx]


def infinite_loader(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def build_math_and_text_loaders(
    seq_len: int = 256,
    batch_size: int = 8,
    num_stories: int = 120000,
    math_repeat: int = 2,
):
    tokenizer = AutoTokenizer.from_pretrained("NousResearch/Llama-2-7b-hf")
    eos_id = tokenizer.eos_token_id

    print("Loading GSM8K and TinyStories...")
    gsm_train = load_dataset("openai/gsm8k", "main", split="train")
    gsm_test = load_dataset("openai/gsm8k", "main", split="test")
    stories = load_dataset("roneneldan/TinyStories", split=f"train[:{num_stories}]")

    math_texts = [
        f"Question: {row['question']}\nAnswer: {row['answer']}"
        for row in gsm_train
    ] * math_repeat

    story_texts = [row["text"] for row in stories]

    # Shuffle math and story texts into a single pool (~50/50 split)
    all_train_texts = math_texts + story_texts
    random.seed(42)
    random.shuffle(all_train_texts)

    print("Tokenizing and packing blocks...")
    train_ids = []
    for text in all_train_texts:
        train_ids.extend(tokenizer.encode(text, add_special_tokens=False))
        train_ids.append(eos_id)

    # Validation: 300 GSM8K test problems + 300 stories from the end of the slice
    val_texts = [
        f"Question: {row['question']}\nAnswer: {row['answer']}"
        for row in gsm_test.select(range(300))
    ] + [row["text"] for row in stories.select(range(num_stories - 300, num_stories))]

    val_ids = []
    for text in val_texts:
        val_ids.extend(tokenizer.encode(text, add_special_tokens=False))
        val_ids.append(eos_id)

    train_ds = PackedTokenDataset(train_ids, seq_len=seq_len)
    val_ds = PackedTokenDataset(val_ids, seq_len=seq_len)

    print(f"Train blocks: {len(train_ds):,} ({len(train_ds) * seq_len / 1e6:.2f}M tokens)")
    print(f"Val blocks: {len(val_ds):,}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=True)
    return tokenizer, infinite_loader(train_loader), val_loader


@torch.no_grad()
def evaluate(
    model: nn.Module,
    val_loader: DataLoader,
    train_cfg: TrainConfig,
) -> float:
    model.eval()
    total_ce_loss = 0.0
    num_batches = 0

    for batch in val_loader:
        num_batches += 1
        batch = batch.to(train_cfg.device)
        input_ids = batch[:, :-1]
        targets = batch[:, 1:]

        with torch.amp.autocast(device_type=train_cfg.device, dtype=torch.bfloat16):
            logits, _, _ = model(input_ids)

        logits = logits.float().view(-1, logits.size(-1))
        targets = targets.reshape(-1)
        ce_loss = F.cross_entropy(logits, targets, ignore_index=train_cfg.pad_id)

        total_ce_loss += ce_loss.item()

    model.train()
    return total_ce_loss / max(1, num_batches)


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    train_cfg: TrainConfig,
) -> None:
    model_dtype = torch.bfloat16 if train_cfg.pure_bf16 else torch.float32

    model = model.to(device=train_cfg.device, dtype=model_dtype)
    model.train()
    optimizer = configure_optimizers(model, train_cfg.max_lr, train_cfg.weight_decay)
    optimizer.zero_grad(set_to_none=True)
    global_steps = 0

    for micro_step, batch in enumerate(train_loader):
        batch = batch.to(device=train_cfg.device)
        input_ids = batch[:, :-1]
        targets = batch[:, 1:]

        with torch.amp.autocast(device_type=train_cfg.device, dtype=torch.bfloat16):
            logits, ttl_aux_loss, _ = model(input_ids)

        logits = logits.float().view(-1, logits.size(-1))
        targets = targets.reshape(-1)
        ce_loss = F.cross_entropy(logits, targets, ignore_index=train_cfg.pad_id)
        loss = ce_loss + train_cfg.aux_loss_alpha * ttl_aux_loss

        scaled_loss = loss / train_cfg.grad_accum_steps
        scaled_loss.backward()

        if (micro_step + 1) % train_cfg.grad_accum_steps == 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.max_grad_norm)
            lr = get_lr(
                global_steps,
                train_cfg.warmup_steps,
                train_cfg.max_steps,
                train_cfg.max_lr,
                train_cfg.min_lr,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_steps += 1

            if global_steps % train_cfg.log_interval == 0:
                print(
                    f"step: {global_steps} | ce_loss: {ce_loss.item():.4f} | "
                    f"aux_loss: {ttl_aux_loss.item():.4f} | grad_norm: {grad_norm:.2f} | lr: {lr:.2e}"
                )

            if global_steps % train_cfg.eval_interval == 0:
                val_loss = evaluate(model, val_loader, train_cfg)
                print(f"step: {global_steps} | val_loss: {val_loss:.4f} | ppl: {math.exp(val_loss):.2f}")

            if global_steps >= train_cfg.max_steps:
                break


@torch.no_grad()
def generate(
    model: nn.Module,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 80,
    temperature: float = 0.9,
    top_k: int = 40,
    device: str = "cuda",
) -> str:
    model.eval()
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    kv_caches = None

    for _ in range(max_new_tokens):
        curr_input = input_ids if kv_caches is None else input_ids[:, -1:]

        if input_ids.size(1) >= model.cfg.max_seq_len:
            break

        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16):
            logits, _, kv_caches = model(curr_input, kv_caches=kv_caches)

        next_logits = logits[:, -1, :].float() / max(temperature, 1e-5)

        if top_k > 0:
            v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
            next_logits[next_logits < v[:, [-1]]] = -float("Inf")

        probs = torch.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        input_ids = torch.cat([input_ids, next_token], dim=1)

        if next_token.item() == tokenizer.eos_token_id:
            break

    model.train()
    return tokenizer.decode(input_ids[0], skip_special_tokens=True)


def extract_answer(text: str) -> float | None:
    match = re.search(r"####\s*\$?([-+]?\d[\d,]*\.?\d*)", text)
    if not match:
        return None

    ans = match.group(1)
    try:
        return float(ans.replace(",", ""))
    except ValueError:
        print("Invalid Format")
        return None


@torch.no_grad()
def generate_answer_only(
    model: nn.Module,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 150,
    device: str = "cuda",
) -> str:
    model.eval()
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    prompt_len = input_ids.size(1)
    kv_caches = None

    for _ in range(max_new_tokens):
        curr_input = input_ids if kv_caches is None else input_ids[:, -1:]
        if input_ids.size(1) >= model.cfg.max_seq_len:
            break

        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16):
            logits, _, kv_caches = model(curr_input, kv_caches=kv_caches, use_cache=True)

        logits = logits[:, -1, :]
        next_token = torch.argmax(logits, dim=-1, keepdim=True)

        input_ids = torch.cat([input_ids, next_token], dim=1)
        if next_token.item() == tokenizer.eos_token_id:
            break

    return tokenizer.decode(input_ids[0, prompt_len:], skip_special_tokens=True)


def evaluate_gsm8k_pass1(
    model: nn.Module,
    tokenizer,
    num_samples: int = 100,
    device: str = "cuda",
) -> float:
    """Computes the Pass@1 metric on the GSM8K test split."""
    gsm_test = load_dataset("openai/gsm8k", "main", split="test")
    subset = gsm_test.select(range(min(num_samples, len(gsm_test))))

    correct = 0
    for i, row in enumerate(subset):
        prompt = f"Question: {row['question']}\nAnswer:"
        target_val = extract_answer(row["answer"])

        pred_text = generate_answer_only(model, tokenizer, prompt, device=device)
        pred_val = extract_answer(pred_text)

        is_right = (
            pred_val is not None
            and target_val is not None
            and math.isclose(pred_val, target_val, rel_tol=1e-4)
        )
        if is_right:
            correct += 1

        if i < 3:
            print(f"\n--- Example {i + 1} (Correct: {is_right}) ---")
            print(f"Prompt: {prompt}")
            print(f"Model output: {pred_text.strip()}")
            print(f"Pred: {pred_val} | Target: {target_val}")

    accuracy = correct / len(subset)
    print(f"\nGSM8K Pass@1 ({len(subset)} samples): {accuracy * 100:.2f}% ({correct}/{len(subset)})")
    return accuracy


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    SEQ_LEN = 256
    BATCH_SIZE = 8
    GRAD_ACCUM = 4
    MAX_STEPS = 1200

    tokenizer, train_loader, val_loader = build_math_and_text_loaders(
        seq_len=SEQ_LEN,
        batch_size=BATCH_SIZE,
    )

    cfg = ModelConfig()
    model = Transformer(cfg)

    total_params, active_params = count_parameters(model, cfg)
    print(f"Parameters: {total_params / 1e6:.2f}M total | {active_params / 1e6:.2f}M active")

    train_cfg = TrainConfig(
        max_lr=5e-4,
        min_lr=5e-5,
        weight_decay=0.1,
        warmup_steps=80,
        max_steps=MAX_STEPS,
        grad_accum_steps=GRAD_ACCUM,
        aux_loss_alpha=cfg.aux_loss_coef,
        log_interval=50,
        eval_interval=200,
        device=device,
    )

    t0 = time.time()
    train(model, train_loader, val_loader, train_cfg)
    elapsed = time.time() - t0

    total_tokens = MAX_STEPS * BATCH_SIZE * GRAD_ACCUM * SEQ_LEN
    print(f"\nFinished in {elapsed / 60:.1f} min ({total_tokens / elapsed:,.0f} tok/s)")

    torch.save(model.state_dict(), "math_moe_300m.pt")