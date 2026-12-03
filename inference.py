import torch
import math
import torch.nn.functional as F
from typing import List, Optional
from model import NEXTModel


def sample_top_k_top_p(logits: torch.Tensor, top_k: int = 0, top_p: float = 1.0, filter_value: float = -float("Inf")) -> torch.Tensor:
    """
    Filters a distribution of logits using top-k and/or nucleus (top-p) filtering.
    """
    if not isinstance(top_k, int) or top_k < 0 or not 0 < top_p <= 1:
        raise ValueError("top_k must be nonnegative and top_p must lie in (0, 1]")
    logits = logits.clone()

    # Top-K filtering
    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = filter_value

    # Top-P (Nucleus) filtering
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Remove tokens with cumulative probability above top_p
        sorted_indices_to_remove = cumulative_probs > top_p
        # Shift indices to keep the first token above threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        # Scatter removed indices back to original tensor
        indices_to_remove = sorted_indices_to_remove.scatter(dim=-1, index=sorted_indices, src=sorted_indices_to_remove)
        logits[indices_to_remove] = filter_value

    return logits


@torch.no_grad()
def generate_tokens(
    model: NEXTModel,
    prompt_ids: List[int],
    max_new_tokens: int = 50,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    eos_id: Optional[int] = None,
    device: Optional[torch.device] = None,
    use_cache: bool = True,
    num_beams: int = 1,
    length_penalty: float = 1.0,
) -> List[int]:
    """
    Generates tokens given a prompt token list.
    Supports greedy, sampling and deterministic beam search (num_beams > 1).
    Beam search ignores temperature, top_k and top_p.
    """
    _validate_beams(num_beams, length_penalty)
    if num_beams > 1:
        return beam_search(model, prompt_ids, max_new_tokens, num_beams,
                           length_penalty, eos_id, device, use_cache)
    if not prompt_ids:
        raise ValueError("Prompt must contain at least one token")
    if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if not isinstance(top_k, int) or top_k < 0 or not 0 < top_p <= 1:
        raise ValueError("Invalid sampling parameters")
    if any(t < 0 or t >= model.config.vocab_size for t in prompt_ids):
        raise ValueError("Prompt contains token IDs outside vocabulary")
    if eos_id is not None and not 0 <= eos_id < model.config.vocab_size:
        raise ValueError("Invalid EOS token ID")
    model.eval()
    device = next(model.parameters()).device if device is None else device
    cache = None
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        # Truncate sequence if exceeding max_seq_len
        curr_input = input_ids[:, -model.config.max_seq_len :]

        # Forward pass to get logits for last token
        if use_cache:
            # Rebuild at window rollover to match uncached sliding-window RoPE.
            if cache is None or cache[0][0].size(2) >= model.config.max_seq_len:
                logits, cache = model(curr_input, use_cache=True)
            else:
                logits, cache = model(input_ids[:, -1:], kv_cache=cache, use_cache=True)
        else:
            logits = model(curr_input)
        next_token_logits = logits[0, -1, :]

        if temperature == 0.0:
            # Greedy decoding
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        else:
            # Temperature scaling
            next_token_logits = next_token_logits / temperature

            # Top-k and Top-p filtering
            filtered_logits = sample_top_k_top_p(next_token_logits, top_k=top_k, top_p=top_p)
            probs = F.softmax(filtered_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        token_item = next_token.item()
        input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)

        if eos_id is not None and token_item == eos_id:
            break

    return input_ids[0].tolist()


def _validate_generation(model, prompts, max_new_tokens, temperature, top_k, top_p, eos_id):
    if not prompts or any(not row for row in prompts):
        raise ValueError("Every prompt must contain at least one token")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if type(top_k) is not int or top_k < 0 or not 0 < top_p <= 1:
        raise ValueError("Invalid sampling parameters")
    if any(type(t) is not int or not 0 <= t < model.config.vocab_size for row in prompts for t in row):
        raise ValueError("Prompt contains invalid token IDs")
    if eos_id is not None and (type(eos_id) is not int or not 0 <= eos_id < model.config.vocab_size):
        raise ValueError("Invalid EOS token ID")


def _select_tokens(logits, temperature, top_k, top_p):
    if temperature == 0:
        return logits.argmax(dim=-1)
    filtered = sample_top_k_top_p(logits / temperature, top_k=top_k, top_p=top_p)
    return torch.multinomial(F.softmax(filtered.float(), dim=-1), 1).squeeze(-1)


@torch.no_grad()
def generate_batch(model, prompts, max_new_tokens=50, temperature=1.0, top_k=0,
                   top_p=1.0, eos_id=None, pad_id=1, device=None, use_cache=True,
                   num_beams=1, length_penalty=1.0):
    """Generate unequal-length prompts together, with per-row EOS and left padding.

    Returns unpadded token lists in input order. Caches and masks are rebuilt at
    context rollover; positions count real tokens, never padding. Beam search
    runs a beam batch per prompt; sampling uses one batch across all prompts.
    """
    _validate_generation(model, prompts, max_new_tokens, temperature, top_k, top_p, eos_id)
    if type(pad_id) is not int or not 0 <= pad_id < model.config.vocab_size:
        raise ValueError("Invalid padding token ID")
    _validate_beams(num_beams, length_penalty)
    if num_beams > 1:
        return [beam_search(model, row, max_new_tokens, num_beams, length_penalty,
                            eos_id, device, use_cache) for row in prompts]
    model.eval()
    device = next(model.parameters()).device if device is None else device
    sequences = [list(row) for row in prompts]
    finished = torch.zeros(len(prompts), dtype=torch.bool, device=device)
    cache = None
    pending = pending_valid = mask = None
    for _ in range(max_new_tokens):
        if not use_cache or cache is None or cache[0][0].size(2) >= model.config.max_seq_len:
            windows = [row[-model.config.max_seq_len:] for row in sequences]
            width = max(map(len, windows))
            x = torch.full((len(windows), width), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros_like(x, dtype=torch.bool)
            for i, window in enumerate(windows):
                x[i, -len(window):] = torch.tensor(window, device=device)
                mask[i, -len(window):] = True
            cache = None
        else:
            x = pending[:, None]
            mask = torch.cat((mask, pending_valid[:, None]), dim=1)
        if use_cache:
            logits, cache = model(x, kv_cache=cache, use_cache=True, attention_mask=mask)
        else:
            logits = model(x, attention_mask=mask)
        active = (~finished).nonzero(as_tuple=True)[0]
        chosen = _select_tokens(logits[active, -1].float(), temperature, top_k, top_p)
        pending = torch.full((len(prompts),), pad_id, dtype=torch.long, device=device)
        pending[active] = chosen
        pending_valid = ~finished.clone()
        for index, token in zip(active.tolist(), chosen.tolist()):
            sequences[index].append(token)
            if eos_id is not None and token == eos_id:
                finished[index] = True
        if bool(finished.all()):
            break
    return sequences


def _validate_beams(num_beams, length_penalty):
    if type(num_beams) is not int or num_beams < 1:
        raise ValueError("num_beams must be a positive integer")
    if not math.isfinite(length_penalty) or length_penalty < 0:
        raise ValueError("length_penalty must be finite and nonnegative")


@torch.no_grad()
def beam_search(model, prompt_ids, max_new_tokens=50, num_beams=4,
                length_penalty=1.0, eos_id=None, device=None, use_cache=True):
    """Deterministic log-probability beam search with KV-cache parent reordering.

    Keep up to num_beams live and finished hypotheses separately; retain EOS
    candidates at each expansion. Rank completions by log P / generated_length
    ** length_penalty, including EOS in that length, excluding the prompt.
    No sampling filters or temperature are used by this search.
    """
    _validate_generation(model, [prompt_ids], max_new_tokens, 0., 0, 1., eos_id)
    _validate_beams(num_beams, length_penalty)
    if num_beams == 1:
        return generate_tokens(model, prompt_ids, max_new_tokens, temperature=0.,
                               eos_id=eos_id, device=device, use_cache=use_cache)
    if max_new_tokens == 0:
        return list(prompt_ids)
    model.eval()
    device = next(model.parameters()).device if device is None else device
    prompt_length = len(prompt_ids)
    live = [(list(prompt_ids), 0.)]
    finished = []
    cache = None
    def rank(item):
        sequence, score = item
        return score / max(1, len(sequence) - prompt_length) ** length_penalty
    for _ in range(max_new_tokens):
        if not use_cache or cache is None or cache[0][0].size(2) >= model.config.max_seq_len:
            inputs = [row[-model.config.max_seq_len:] for row, score in live]
            cache = None
        else:
            inputs = [[row[-1]] for row, score in live]
        x = torch.tensor(inputs, dtype=torch.long, device=device)
        if use_cache:
            logits, cache = model(x, kv_cache=cache, use_cache=True)
        else:
            logits = model(x)
        log_probs = F.log_softmax(logits[:, -1].float(), dim=-1)
        candidates = []
        for parent, (row, score) in enumerate(live):
            probs = log_probs[parent].clone()
            if eos_id is not None:
                finished.append((row + [eos_id], score + float(probs[eos_id])))
                probs[eos_id] = -float('inf')
            values, ids = probs.topk(min(num_beams, model.config.vocab_size))
            for value, token in zip(values.tolist(), ids.tolist()):
                if math.isfinite(value):
                    candidates.append((row + [token], score + value, parent))
        candidates.sort(key=lambda item: item[1], reverse=True)
        candidates = candidates[:num_beams]
        finished.sort(key=rank, reverse=True)
        del finished[num_beams:]
        # Log probabilities cannot increase. With nonnegative length penalty,
        # even a perfect continuation cannot beat this optimistic score bound.
        optimistic = max((item[1] for item in candidates), default=-float('inf')) / max(1, max_new_tokens) ** length_penalty
        if not candidates or (finished and optimistic <= rank(finished[0])):
            live = []
            break
        if use_cache:
            parents = torch.tensor([item[2] for item in candidates], dtype=torch.long, device=device)
            cache = [(k.index_select(0, parents), v.index_select(0, parents)) for k, v in cache]
        live = [(row, score) for row, score, parent in candidates]
    return max(finished + live, key=rank)[0]
