import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

from model1 import ModelConfig, Transformer
from train1 import extract_answer


@torch.no_grad()
def generate_group(
    model: nn.Module,
    prompt_ids: torch.Tensor,     
    max_seq_len: int,
    temperature: float = 0.85,
    group_size: int = 8,
    max_new_tokens: int = 160,
    top_k: int = 50,
    eos_id: int = 2,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    was_training = model.training
    model.eval()

    device_type = torch.device(device).type
    full_ids = prompt_ids.to(device).repeat(group_size, 1)  
    prompt_len = full_ids.size(1)
    kv_caches = None
    finished = torch.zeros(group_size, dtype=torch.bool, device=device)

    for _ in range(max_new_tokens):
        if full_ids.size(1) >= max_seq_len:
            break

        curr_input = full_ids if kv_caches is None else full_ids[:, -1:]
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
            logits, _, kv_caches = model(curr_input, kv_caches=kv_caches, use_cache=True)

        next_logits = logits[:, -1, :].float() / max(temperature, 1e-5)  
        if top_k > 0:
            top_vals, _ = torch.topk(next_logits, k=min(top_k, next_logits.size(-1)), dim=-1)
            threshold = top_vals[:, -1:]
            next_logits = next_logits.masked_fill(next_logits < threshold, float("-inf"))

        probs = F.softmax(next_logits, dim=-1)                 # (G, V)
        chosen_token = torch.multinomial(probs, num_samples=1) # (G, 1)
        full_ids = torch.cat([full_ids, chosen_token], dim=1)

        finished = finished | (chosen_token.squeeze(-1) == eos_id)
        if finished.all():
            break

    gen_ids = full_ids[:, prompt_len:]  # (G, K)
    is_eos = gen_ids == eos_id
    cumsum = is_eos.long().cumsum(dim=-1)
    completion_mask = ((cumsum == 0) | ((cumsum == 1) & is_eos)).float()  # (G, K)

    if was_training:
        model.train()
    return full_ids, completion_mask


def get_completion_log_probs(
    model: nn.Module,
    full_ids: torch.Tensor,       # (G, P + K)
    prompt_len: int,
    device: str = "cuda",
) -> torch.Tensor:
    device_type = torch.device(device).type
    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
        logits, _, _ = model(full_ids)  # (G, P + K, V)

    gen_logs = logits[:, prompt_len - 1 : -1, :].float()  # (G, K, V)
    gen_ids = full_ids[:, prompt_len:]                    # (G, K)
    log_probs = F.log_softmax(gen_logs, dim=-1)           # (G, K, V)
    return torch.gather(log_probs, dim=-1, index=gen_ids.unsqueeze(-1)).squeeze(-1)  # (G, K)


def compute_reward(pred_text: str, target_val: float | None) -> float:
    pred_val = extract_answer(pred_text)
    if pred_val is None or target_val is None:
        return 0.0
    if math.isclose(pred_val, target_val, rel_tol=1e-4):
        return 1.0
    return 0.1


def train_grpo(
    model: nn.Module,
    tokenizer,
    num_steps: int = 300,
    group_size: int = 8,
    lr: float = 1e-5,
    kl_beta: float = 0.01,
    max_grad_norm: float = 1.0,
    log_interval: int = 10,
    device: str = "cuda",
) -> None:
    model = model.to(device).train()
    if hasattr(model, "use_checkpoint"):
        model.use_checkpoint = True

    ref_model = copy.deepcopy(model).to(dtype=torch.bfloat16).eval()
    if hasattr(ref_model, "use_checkpoint"):
        ref_model.use_checkpoint = False
    for p in ref_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95))
    gsm_train = load_dataset("openai/gsm8k", "main", split="train")
    skipped_steps = 0

    for step in range(num_steps):
        row = gsm_train[step % len(gsm_train)]
        prompt = f"Question: {row['question']}\nAnswer:"
        target_val = extract_answer(row["answer"])

        prompt_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)  # (1, P)
        prompt_len = prompt_ids.size(1)

        full_ids, completion_mask = generate_group(
            model=model,
            prompt_ids=prompt_ids,
            max_seq_len=model.cfg.max_seq_len,
            group_size=group_size,
            eos_id=tokenizer.eos_token_id,
            device=device,
        )

        texts = tokenizer.batch_decode(full_ids[:, prompt_len:], skip_special_tokens=True)
        rewards = torch.tensor(
            [compute_reward(t, target_val) for t in texts],
            dtype=torch.float32,
            device=device,
        )  # (G,)

        if torch.std(rewards) < 1e-6:
            skipped_steps += 1
            continue

        advantages = (rewards - torch.mean(rewards)) / (torch.std(rewards) + 1e-8)  # (G,)

        policy_log_probs = get_completion_log_probs(model, full_ids, prompt_len, device=device)
        with torch.no_grad():
            ref_log_probs = get_completion_log_probs(ref_model, full_ids, prompt_len, device=device)

        delta = ref_log_probs - policy_log_probs
        per_token_kl = torch.exp(delta) - delta - 1.0  # (G, K)

        per_token_obj = policy_log_probs * advantages.unsqueeze(-1) - per_token_kl * kl_beta
        loss = -(per_token_obj * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        if (step + 1) % log_interval == 0:
            print(
                f"step: {step + 1} | loss: {loss.item():.4f} | "
                f"mean_reward: {rewards.mean().item():.3f} | "
                f"grad_norm: {grad_norm:.2f} | skipped: {skipped_steps}"
            )