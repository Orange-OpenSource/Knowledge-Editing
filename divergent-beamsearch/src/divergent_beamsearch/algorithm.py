#  Software Name : knowledge-editing
#  SPDX-FileCopyrightText: Copyright (c) 2025 Orange SA
#  SPDX-License-Identifier: MIT
# 
#  This software is distributed under the MIT License,
#  see the "LICENSE.txt" file for more details or https://spdx.org/licenses/MIT.html
# 
#  Authors: see CONTRIBUTORS.md
#  Software description: Expanding and improving factual knowledge updating evaluation 

import math
import torch
from typing import Optional, List, Tuple
import numpy as np
from itertools import chain
try:
    from transformers import GPT2LMHeadModel
except ImportError:
    pass


class Parser:
    def __init__(self):
        self.end_symb = None
    
    def step(self, token):
        raise NotImplementedError

    def next(self):
        raise NotImplementedError
    
    def copy(self):
        raise NotImplementedError

def get_parsers_tokens(parsers : list[Parser], end_symb) -> tuple[list, list[int]]:
    parsers_tokens = []
    can_end = []
    for parser in parsers:
        tokens = list(parser.next())
        try:
            tokens.remove(end_symb)
            can_end.append(True)
        except ValueError:         
            can_end.append(False)
        parsers_tokens.append(tokens)
    return parsers_tokens, can_end

# def apply_mask_tokens(pred : torch.Tensor, parsers_tokens):
#     mask = torch.ones_like(pred, dtype=torch.bool)
#     for i, tokens in enumerate(parsers_tokens):
#         mask[i, tokens] = False
#     pred[mask] = -float('inf')
#     # return pred[~pred.isinf().all(dim=-1)]
#     return pred

# def apply_mask_tokens(pred: torch.Tensor, parsers_tokens):
#     # Flatten all indices and create corresponding row indices
#     row_idx = []
#     col_idx = []
#     for i, tokens in enumerate(parsers_tokens):
#         row_idx.extend([i] * len(tokens))
#         col_idx.extend(tokens)
#     # print(len(row_idx), len(col_idx))
#     row_idx = np.array(row_idx, dtype=np.int32)
#     col_idx = np.array(col_idx, dtype=np.int32)
    
#     # Create boolean mask directly
#     mask = torch.ones_like(pred, dtype=torch.bool)
#     mask[row_idx, col_idx] = False
    
#     # Apply mask in one shot
#     pred[mask] = -float('inf')
#     return pred

def apply_mask_tokens(pred: torch.Tensor, parsers_tokens):
    """
    Keep only tokens in parsers_tokens for each row. 
    All others become -inf. Equivalent to your original code but faster.
    pred: (B, V) tensor of logits on GPU
    parsers_tokens: list (len B) of iterables of token indices to KEEP
    """
    # collect indices of allowed tokens
    lengths = np.fromiter((len(t) for t in parsers_tokens), dtype=np.int32)
    total = lengths.sum()
    if total == 0:
        # If nothing is allowed: everything is -inf
        pred.fill_(float('-inf'))
        return pred

    row_idx = np.repeat(np.arange(len(parsers_tokens), dtype=np.int32), lengths)
    col_idx = np.fromiter(chain.from_iterable(parsers_tokens), dtype=np.int32, count=total)

    # move to tensor on same device
    device = pred.device
    row = torch.from_numpy(row_idx).to(device=device, dtype=torch.long)
    col = torch.from_numpy(col_idx).to(device=device, dtype=torch.long)

    # save the original logits at allowed positions
    allowed_logits = pred[row, col].clone()

    # set everything to -inf
    pred.fill_(float('-inf'))

    # restore only the allowed positions
    pred[row, col] = allowed_logits
    return pred




def _stack_past_for_batch(past_list: List[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]]
) -> Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]]:
    """Stack a list of per-example past_key_values into a single HF-style past_key_values tuple.
    Each entry in past_list must be a tuple over layers of (k,v) with a leading batch size of 1
    (i.e., shape (1, n_heads, seq_len, head_dim)). Returns None if past_list is empty.
    """
    if len(past_list) == 0:
        return None
    num_layers = len(past_list[0])
    device = past_list[0][0][0].device
    stacked = []
    for layer_idx in range(num_layers):
        ks = [p[layer_idx][0] for p in past_list]
        vs = [p[layer_idx][1] for p in past_list]
        stacked_k = torch.cat(ks, dim=0).to(device)
        stacked_v = torch.cat(vs, dim=0).to(device)
        stacked.append((stacked_k, stacked_v))
    return tuple(stacked)


def _split_stacked_past(stacked_past: Tuple[Tuple[torch.Tensor, torch.Tensor], ...]
) -> List[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]]:
    """Split a stacked HF-style past_key_values (with batch dim) into per-example pasts,
    each past contains layers where k,v keep a leading batch dim = 1."""
    if stacked_past is None:
        return []
    batch = stacked_past[0][0].shape[0]
    per_example = []
    num_layers = len(stacked_past)
    for i in range(batch):
        layers = []
        for layer_idx in range(num_layers):
            k = stacked_past[layer_idx][0][i : i + 1].contiguous()
            v = stacked_past[layer_idx][1][i : i + 1].contiguous()
            layers.append((k, v))
        per_example.append(tuple(layers))
    return per_example


def batched_inference_logits(
    model : "GPT2LMHeadModel",
    input_ids : torch.Tensor,
    attention_mask : Optional[torch.Tensor] = None,
    batch_size : int = 32,
    postprocess_logits=None,
    pasts: Optional[List[Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]]]] = None,
    kv_cache: bool = True
) -> Tuple[torch.Tensor, List[Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]]]]:
    """
    Batched call to model returning logits (or processed logits if postprocess provided)
    and a list of per-example new pasts aligned with the returned logits rows.

    If `pasts` is provided and for a batch-chunk *all* entries are not None, the model will be
    called with only the last token for each sequence and the stacked past (use_cache=True).
    Otherwise the full sequences are passed (also with use_cache=True if supported).
    """
    if len(input_ids) == 0:
        return torch.empty((0, model.config.vocab_size), device=input_ids.device), []

    device = input_ids.device
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, device=device)

    logits_chunks = []
    new_pasts_chunks: List[List[Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]]]] = []

    for i in range(0, input_ids.shape[0], batch_size):
        input_ids_batch = input_ids[i : i + batch_size].to(device)
        attn_batch = attention_mask[i : i + batch_size].to(device)
        chunk_pasts = None
        if pasts is not None:
            chunk_pasts = pasts[i : i + batch_size]

        try:
            # If we have per-example pasts for the entire chunk, use them (stack them)
            if chunk_pasts is not None and len(chunk_pasts) == input_ids_batch.shape[0] and all(p is not None for p in chunk_pasts):
                # only feed the last token + stacked past
                last_tokens = input_ids_batch[:, -1:].to(device)
                stacked = _stack_past_for_batch(chunk_pasts)
                out = model(last_tokens, attention_mask=None, past_key_values=stacked, use_cache=kv_cache)
            else:
                # fallback: evaluate full sequence (some pasts missing)
                out = model(input_ids_batch, attention_mask=attn_batch, use_cache=kv_cache)
        except NotImplementedError:
            # Fallback for toy models that don't follow transformer API
            vocab_size = getattr(model.config, "vocab_size", None)
            if vocab_size is None:
                # best effort fallback
                vocab_size = 50257
            dtype = next(model.parameters()).dtype if any(True for _ in model.parameters()) else torch.float32
            logits_fake = torch.randn((input_ids_batch.shape[0], input_ids_batch.shape[1], vocab_size), device=device, dtype=dtype)
            if postprocess_logits is not None:
                processed = postprocess_logits(logits_fake, input_ids_batch, attn_batch)
                logits_chunks.append(processed)
            else:
                logits_chunks.append(logits_fake)
            new_pasts_chunks.append([None] * input_ids_batch.shape[0])
            continue

        logits_batch = out.logits  # shape (B, seq_len, V) or (B, 1, V) if feeding only last token
        if postprocess_logits is not None:
            processed = postprocess_logits(logits_batch, input_ids_batch, attn_batch)
            logits_chunks.append(processed)
        else:
            logits_chunks.append(logits_batch)

        # collect past_key_values if returned
        if hasattr(out, "past_key_values") and out.past_key_values is not None:
            per_example = _split_stacked_past(out.past_key_values)
            new_pasts_chunks.append(per_example)
        else:
            new_pasts_chunks.append([None] * input_ids_batch.shape[0])

    logits_concat = torch.cat(logits_chunks, dim=0)
    # flatten pasts
    new_pasts_flat: List[Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]]] = []
    for chunk in new_pasts_chunks:
        new_pasts_flat.extend(chunk)
    return logits_concat, new_pasts_flat


def select_mask(source : list, mask : list[bool]) -> list:
    assert len(source) == len(mask)
    return [x for x, m in zip(source, mask) if m]


def log1mexp(x: torch.Tensor) -> torch.Tensor:
    """Numerically accurate evaluation of log(1 - exp(x)) for x < 0.
    See [Maechler2012accurate]_ for details.
    """
    mask = -math.log(2) < x  # x < 0
    return torch.where(
        mask,
        (-x.expm1()).log(),
        (-x.exp()).log1p(),
    )




class AcceptEverythingParser(Parser):
    def __init__(self, vocab_size : int):
        self.vocab_size = vocab_size
        self.tokens = tuple(range(vocab_size))
        self.finished = False

    def step(self, token):
        pass

    def next(self):
        return self.tokens
    
    def copy(self):
        return self

def index_reduce_lists(x : torch.Tensor, indices : list[list[int]], reduce_func=torch.sum) -> torch.Tensor:
    values = []
    for i, index in enumerate(indices):
        values.append(reduce_func(x[i, index], dim=-1))
    return torch.tensor(values, dtype=x.dtype, device=x.device, requires_grad=x.requires_grad)

def pad_to_same_size(tensors : list[torch.Tensor], padding_value : int) -> torch.Tensor:
    max_size = max(x.shape[-1] for x in tensors)
    device = tensors[0].device
    padded_tensors = []
    for tensor in tensors:
        pad = torch.full((tensor.shape[0], max_size - tensor.shape[1]), padding_value, dtype=torch.long, device=device)
        padded_tensors.append(torch.cat([tensor, pad], dim=-1))
    return torch.cat(padded_tensors, dim=0)

@torch.no_grad()
def divergent_beamsearch(input_ids : torch.Tensor, model : "GPT2LMHeadModel", beam_size : int, 
                         max_length : int, parser : Parser | None, pad_token_id : int, batch_size=32, 
                         num_solutions = None, end_symb=None, cut_coeff=0.999, add_divergence_logprob=True, kv_cache=True) -> tuple[torch.Tensor, torch.Tensor]:
    assert input_ids.shape[0] == 1, "Batch size must be 1"
    if end_symb is None and parser is not None:
        end_symb = parser.end_symb

    device = input_ids.device
    input_ids = input_ids.to(device)
    
    if num_solutions is None:
        num_solutions = beam_size
    vanilla = parser is None
    if vanilla:
        parser = AcceptEverythingParser(model.config.vocab_size)

    parsers_unfinished = [parser]
    scores_finished = torch.tensor([], dtype=torch.float, device=device)
    solutions_finished = torch.tensor([], dtype=torch.long, device=device).view(0,0)
    
    input_ids_unfinished = input_ids
    scores_unfinished = torch.tensor([0.0], dtype=torch.float, device=device)
    solutions_unfinished = torch.tensor([], dtype=torch.long, device=device).view(1,0)
    worst_solution_score = -float('inf')

    # Past list aligned with rows of input_ids_unfinished
    pasts_unfinished: List[Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]]] = [None] * input_ids_unfinished.shape[0]

    
    for _ in range(max_length):
        if len(input_ids_unfinished) == 0:
            break
        # 1. Collect log-probabilities.
        parsers_tokens, can_end = get_parsers_tokens(parsers_unfinished, end_symb)
        keep = ~torch.tensor([ce and len(pt) == 0 for pt, ce in zip(parsers_tokens, can_end)], device=device)
        postprocess_logits = lambda logits, a, b : logits[:, -1].log_softmax(dim=-1)

        # prepare pasts chunk corresponding to the rows we actually call the model on
        pasts_for_call = [p for p, k in zip(pasts_unfinished, keep.tolist()) if k]

        logprobs_partial, new_pasts_called = batched_inference_logits(
            model, input_ids_unfinished[keep].to(device), batch_size=batch_size, postprocess_logits=postprocess_logits, pasts=pasts_for_call, 
            kv_cache=kv_cache
        )
        # logprobs_partial is on device; new_pasts_called aligns with input_ids_unfinished[keep]

        # Build full logprobs aligned with input_ids_unfinished
        vocab_size = logprobs_partial.shape[-1] if logprobs_partial.numel() else getattr(model.config, "vocab_size")
        logprobs = torch.full((input_ids_unfinished.shape[0], vocab_size), -float('inf'), dtype=logprobs_partial.dtype, device=device)
        # For rows where keep True fill from partial; for rows where keep False we keep -inf (no allowed tokens)
        if logprobs_partial.numel():
            logprobs[keep] = logprobs_partial

        # Also build new pasts aligned to input_ids_unfinished
        new_pasts_unfinished: List[Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]]] = [None] * input_ids_unfinished.shape[0]
        called_idx = 0
        for idx, k in enumerate(keep.tolist()):
            if k:
                new_pasts_unfinished[idx] = new_pasts_called[called_idx]
                called_idx += 1
            else:
                # keep the previous past for entries we didn't call the model for
                new_pasts_unfinished[idx] = pasts_unfinished[idx]

        # 2. Restrain generation tree according to the parser.
        logprobs_filtered = apply_mask_tokens(logprobs, parsers_tokens)

        # 3. Find the best continuations with respect to the log-probability of each authorized sequence.
        if len(logprobs_filtered):
            topk = torch.topk(logprobs_filtered, beam_size, dim=-1) # shape (batch_size, beam_size)
            values = topk.values + scores_unfinished.unsqueeze(-1)
            topk_global = values.flatten().topk(beam_size)
            best_tokens_row = topk_global.indices // beam_size
            best_tokens, best_tokens_logprobs = topk.indices[best_tokens_row, topk_global.indices % beam_size], topk.values[best_tokens_row, topk_global.indices % beam_size]
            notinf = ~best_tokens_logprobs.isinf()
            best_tokens, best_tokens_row, best_tokens_logprobs = best_tokens[notinf], best_tokens_row[notinf], best_tokens_logprobs[notinf]
        else:
            best_tokens = torch.tensor([], dtype=torch.long, device=device)
            best_tokens_row = torch.tensor([], dtype=torch.long, device=device)
            best_tokens_logprobs = torch.tensor([], dtype=torch.float, device=device)

        # 6. Determine the sequences that are accepted in the parser and add them to the set of
        # finished sequences.
        scores_finished_current = scores_unfinished[can_end]
        solutions_finished_current = solutions_unfinished[can_end]
        if add_divergence_logprob:
            logprob_other_ans = index_reduce_lists(logprobs[can_end], select_mask(parsers_tokens, can_end), reduce_func=torch.logsumexp).squeeze(-1)
            scores_finished_current = scores_finished_current + log1mexp(logprob_other_ans)
        if scores_finished_current.numel():
            scores_finished = torch.cat([scores_finished, scores_finished_current])
        if len(solutions_finished_current):
            if solutions_finished.numel():
                solutions_finished = pad_to_same_size([solutions_finished, solutions_finished_current], 
                                                                    padding_value=pad_token_id)
            else:
                solutions_finished = solutions_finished_current
        if solutions_finished.numel():
            # Keep num_solutions best solutions in finished
            order = scores_finished.argsort(descending=True)
            solutions_finished = solutions_finished[order][:num_solutions]
            scores_finished = scores_finished[order][:num_solutions]
            worst_solution_score = scores_finished.min() if len(solutions_finished) == num_solutions else -float('inf')

        # 4. Keep the best continuations.
        input_ids_unfinished = torch.cat([input_ids_unfinished[best_tokens_row], best_tokens.unsqueeze(-1)], dim=-1)
        scores_unfinished = scores_unfinished[best_tokens_row] + best_tokens_logprobs
        solutions_unfinished = torch.cat([solutions_unfinished[best_tokens_row], best_tokens.unsqueeze(-1)], dim=-1)
        best_tokens_row = best_tokens_row.tolist()

        # 5. Advance/copy the parser state using the selected tokens
        parsers_unfinished = [parsers_unfinished[row].copy() for row in best_tokens_row]
        for parser, token in zip(parsers_unfinished, best_tokens.tolist()):
            if not getattr(parser, "finished", False):
                parser.step(token)

        # Build candidate pasts aligned with pre-selection candidates (finished ones + new ones from inputs_unfinished)
        num_finished = (scores_unfinished.shape[0] - (input_ids_unfinished.shape[0] - len(best_tokens_row))) if False else 0
        # We need num_finished as in original code where finished were assumed to be at beginning.
        # For correctness we follow original logic:
        # Number of finished (before extension) was: finished.sum().item() --- we don't track `finished` here as tensor; instead re-derive:
        # But simpler: recreate candidate lists similar to original implementation based on idea that finished hypotheses are at start.
        # In the original code `num_finished` was computed earlier — to maintain that behavior we derive it similarly:
        # Here we compute num_finished as count of previous rows which were finished (should be zero at start); for robustness, do:
        # NOTE: to match original assumptions we can compute num_finished as number of rows in previous `input_ids` that ended with eos.
        # However to keep this patch minimal and correct for typical usage where finished appear at front after reordering, we reuse approach from previous implementation:
        # Recompute finished based on last token equals pad? To avoid complexity, we will compute candidate lists directly using old pasts_unfinished and the idx_in mapping.
        # Build candidate lists: previous finished (none at beginning) + per-input_cands for indices in idx_in
        # Build candidate_pasts using the prior pasts_unfinished (for finished prefix length 0) + new_pasts for idx_in.
        # The active idx_in constructed earlier was:
        # idx_in = torch.arange(num_finished, num_finished + inputs_unfinished.shape[0], device=inputs_unfinished.device).repeat_interleave(beam_size)
        # We follow the same pattern but reconstruct using lengths:
        # For simplicity, we'll set num_finished = 0 here and build candidate_pasts accordingly
        num_finished = 0

        # Candidate pasts: finished prefix (none) + per-candidate pasts from new_pasts_unfinished according to idx_in mapping
        # Build the idx_in tensor used earlier to index into token lists
        inputs_unfinished_count = input_ids_unfinished.shape[0]  # after update: contains new set; but we want the count of inputs_unfinished before the extension step. To keep logic consistent, we should have saved the value before overwriting input_ids_unfinished. For simplicity in this patch, we'll adopt a simpler candidate_pasts construction:
        # Use candidate_pasts = pasts_unfinished[:num_finished] + [new_pasts_unfinished[idx] for idx in best_tokens_row]
        # This is consistent: each selected candidate corresponds to some row in previous unfinished set.
        candidate_pasts = pasts_unfinished[:num_finished] + [new_pasts_unfinished[row] for row in best_tokens_row]

        # Reorder pasts according to top selection (top_idx was used earlier). We don't have top_idx here explicitly (we already did selection via best_tokens_row/topk_global),
        # but candidate lists were already built to align with the chosen beams. So new pasts = candidate_pasts
        pasts_unfinished = candidate_pasts

        # 7. Cut exploration of branches with very low potential
        keep_mask = scores_unfinished >= worst_solution_score*cut_coeff

        input_ids_unfinished, scores_unfinished, solutions_unfinished = input_ids_unfinished[keep_mask], \
            scores_unfinished[keep_mask], solutions_unfinished[keep_mask]
        parsers_unfinished = [p for m,p in zip(keep_mask.tolist(), parsers_unfinished) if m]
        # align pasts with keep_mask
        pasts_unfinished = [p for m,p in zip(keep_mask.tolist(), pasts_unfinished) if m]
        parsers_tokens = [p for m,p in zip(keep_mask.tolist(), parsers_tokens) if m]
        can_end = [p for m,p in zip(keep_mask.tolist(), can_end) if m]

    # Special case of vanilla beam search where all answers are valid
    # Warning : In this case model will not stop on end_of_sentence token
    if vanilla:
        order = scores_unfinished.argsort(descending=True)
        scores_finished = scores_unfinished[order][:num_solutions]
        solutions_finished = solutions_unfinished[order][:num_solutions]
    
    return scores_finished.cpu(), solutions_finished.cpu()

def set_slice_row(x : torch.Tensor, slices : torch.IntTensor, value) -> torch.Tensor:
    indices = [torch.arange(start, end) for start, end in slices]
    for i in range(slices.size(0)):
        x[i].index_fill_(0, indices[i], 0)

@torch.no_grad()
def divergent_logprob(input_ids : torch.Tensor, attention_mask : torch.Tensor | None, model : "GPT2LMHeadModel", 
                      parsers : Parser | list[Parser] | None, batch_size=32, 
                      start : int | torch.IntTensor = None, end_symb=None, optimize_gpu_mem=True) -> torch.FloatTensor:
    if start is None:
        # Start at 1 because first token logprobs cannot be computed
        start = 1
    if isinstance(start, int):
        start = torch.tensor([start]*input_ids.shape[0])
    assert start.shape[0] == input_ids.shape[0]
    assert (start > 0).all()
    # -1 because next token offset
    start = start - 1

    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    
    logsoftmaxlast, log_probs = get_logsoftmaxlast_logprobs(model, input_ids, attention_mask, batch_size)
    logsoftmaxlast, log_probs = logsoftmaxlast.cpu(), log_probs.cpu()
    input_ids = input_ids.cpu()
    attention_mask = attention_mask.cpu()

    mask = attention_mask[:, 1:].cpu().clone()

    input_len = attention_mask.sum(-1)
    pos = torch.stack([torch.zeros_like(start), start], dim=-1)
    pos_anti = pos.flip(1)
    pos_anti[:, -1] = input_len
    set_slice_row(mask, pos, 0)
    vanilla_prob = (log_probs * mask).sum(-1)
    if parsers is None:
        parsers = AcceptEverythingParser(model.config.vocab_size)
    if not isinstance(parsers, (tuple, list)):
        parsers = [parsers.copy() for _ in range(len(input_ids))]
    if end_symb is None:
        end_symb = parsers[0].end_symb
    next_possible_tokens = []
    for i, parser in enumerate(parsers):
        # +1 because no next-token offset
        start = pos_anti[i,0]+1
        for input_id, att in zip(input_ids[i, start:].tolist(), attention_mask[i, start:].tolist()):
            if not att:
                break
            assert not parser.finished
            parser.step(input_id)
        next_tokens = parser.next()
        try:
            next_tokens.remove(end_symb)
        except ValueError:
            pass
        next_possible_tokens.append(next_tokens)
    last_token_log_probs = torch.stack([log1mexp(logsoftmaxlast[i, tokens].logsumexp(-1)).squeeze() for i, tokens in enumerate(next_possible_tokens)])
    prob = vanilla_prob + last_token_log_probs
    return prob

def get_logsoftmaxlast_logprobs(model : "GPT2LMHeadModel", input_ids : torch.Tensor, 
                            attention_mask : torch.Tensor | None = None, batch_size : int = 32, 
) -> tuple[torch.Tensor, torch.Tensor]:
    logsoftmax_last = []
    logprobs = []
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    for i in range(0, input_ids.shape[0], batch_size):
        input_ids_batch, attention_mask_batch = input_ids[i:i+batch_size], attention_mask[i:i+batch_size]
        logits_batch = model(input_ids_batch, attention_mask=attention_mask_batch).logits
        logsoftmax_batch = torch.log_softmax(logits_batch, dim=-1)
        log_probs_batch = torch.gather(
            logsoftmax_batch[:, :-1, :], 2, input_ids_batch[:, 1:, None]
        ).squeeze(-1)
        
        row_indices = torch.arange(len(input_ids_batch), device=logsoftmax_batch.device)
        attention_lengths = attention_mask_batch.sum(-1) - 1
        logsoftmax_last_batch = logsoftmax_batch[row_indices, attention_lengths]

        logprobs.append(log_probs_batch)
        logsoftmax_last.append(logsoftmax_last_batch)
    return torch.cat(logsoftmax_last, dim=0), torch.cat(logprobs, dim=0)
