#  Software Name : knowledge-editing
#  SPDX-FileCopyrightText: Copyright (c) 2025 Orange SA
#  SPDX-License-Identifier: MIT
# 
#  This software is distributed under the MIT License,
#  see the "LICENSE.txt" file for more details or https://spdx.org/licenses/MIT.html
# 
#  Authors: see CONTRIBUTORS.md
#  Software description: Expanding and improving factual knowledge updating evaluation 

from typing import Dict, List, Tuple

import numpy as np
import torch
from matplotlib.style import context
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..rome import repr_tools
from ..util import nethook

from .rome_hparams import ROMEHyperParams
# torch.autograd.set_detect_anomaly(True)

def log1m_softmax_kfrank(X : torch.Tensor, dim : int):
    xm, im = X.max (dim, keepdim=True)                         # largest value in X is the potential problem
    X_bar = X - xm                                             # uniform shift doesn't affect softmax (except numerically)
    lse = X_bar.logsumexp (dim, keepdim=True)                  # denominator for final result
    sumexp = X_bar.exp().sum(dim, keepdim=True) - X_bar.exp()  # sumexp[im] potentially zero
    sumexp.scatter_(dim, im, 1.0)                              # protect against log (0)
    log1msm = sumexp.log()                                     # good for all but i = im
    X_bar = X_bar.clone()                                      # to support backward pass
    X_bar.scatter_(dim, im, -float ('inf'))                    # "zero out" xm in log space
    log1msm.scatter_(dim, im, X_bar.logsumexp (dim).view(im.shape))           # replace bad xm term
    log1msm -= lse                                             # final result
    return log1msm

def log1m_softmax(x : torch.Tensor, mask : torch.Tensor = None, dim : int = -1, default = torch.nan) -> torch.Tensor:
    """This function computes the log(1-softmax(x)) on a portion of x specified by the given mask

    Args:
        x (torch.Tensor): The input tensor (e.g. logits)
        mask (torch.Tensor, optional): A mask (bool tensor). If mask==None, then the mask is full ones (compute everything). Defaults to None.
        dim (int, optional): The dimension on which to compute log(1-softmax(x)). Defaults to -1.
        default (_type_, optional): _description_. Defaults to torch.nan.

    Returns:
        torch.Tensor: log(1-softmax(x)) except for mask = 0
    """
    # default is interesting for someone who is trying to compute the loss (default = 0 then .sum(dim))
    n_dims = x.dim()
    if dim < 0:
        # Handle negative dimension
        dim = n_dims + dim

    if mask is None:
        # If mask not given, compute log(1-softmax) for all the tensor (WARNING: Time and memory complexity scales quadratically with x.shape[dim])
        mask = torch.ones_like(x)
    
    res = torch.full_like(x, default)

    where = list(torch.where(mask))

    if len(where) == 0:
        # Mask is empty ==> Return tensor full of 'default'
        return res
    n_nonzero = len(where[0])

    # Substract maximum to ensure x < 0 
    # This part improves greatly the precision of the function when max(x) → -inf
    # This is odd, I thought substracting the max is automatically done in torch.logsumexp
    x = x - torch.max(x, dim=dim, keepdim=True).values

    lse1 = x.logsumexp(dim)

    dim_pos_interest = where[dim]
    where[dim] = slice(None,None,None)
    if n_dims > 1:
        x_of_interest = x[where]
    else:
        x_of_interest = x.repeat(len(dim_pos_interest), 1)

    if n_dims > 1 and dim == 0:
        # Edge case
        x_of_interest = x_of_interest.T

    where.pop(dim)
    lse1_of_interest = lse1[where] if n_dims > 1 else lse1 # Edge case
    where.insert(dim, dim_pos_interest)

    mask_of_interest = torch.zeros_like(x_of_interest, dtype=torch.bool)
    mask_of_interest[range(n_nonzero), dim_pos_interest] = 1
    x_of_interest[mask_of_interest] = -torch.inf

    lse2_of_interest = x_of_interest.logsumexp(-1)

    log1msoft = lse2_of_interest - lse1_of_interest

    res[where] = log1msoft

    return res

def compute_v(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    request: Dict,
    hparams: ROMEHyperParams,
    layer: int,
    left_vector: torch.Tensor,
    context_templates: List[str],
    dtype : torch.dtype,
    device
) -> torch.Tensor:
    """
    Computes the value (right) vector for the rank-1 update.
    Runs a simple optimization procedure.
    """

    print("Computing right vector (v)")

    # For test purposes
    # hparams.v_num_grad_steps = 45

    # Tokenize target into list of int token IDs
    answers = tok(request["good_answers"] + request["bad_answers"], return_tensors="pt", padding=True).to(device)
    answers_length = answers.attention_mask.sum(-1).repeat(len(context_templates))
    n_good = len(request['good_answers'])
    n_bad = len(request['bad_answers'])
    n_answers = n_good + n_bad
    norm_factor_loss = n_answers * len(context_templates)

    # Compile list of rewriting and KL x/y pairs
    rewriting_prompts, kl_prompts = [
        context.format(request["update_prompt"][i % len(request["update_prompt"])]).format(request['subject']) + answer
        for i, context in enumerate(context_templates) for answer in [tok.decode(x[:y.sum()]) for x,y in zip(answers.input_ids, answers.attention_mask)]
    ], ["{} is a".format(request['subject'])]
    all_prompts = rewriting_prompts + kl_prompts
    good_answer_mask = torch.tensor(([1] * n_good + [0] * n_bad) * len(context_templates) + [0]*len(kl_prompts), requires_grad=False).bool().to(device)
    bad_answers_mask = ~good_answer_mask
    bad_answers_mask[-len(kl_prompts):] = False
    kl_mask = torch.zeros_like(good_answer_mask).cpu()
    kl_mask[-len(kl_prompts):] = True

    input_tok = tok(
        all_prompts,
        return_tensors="pt",
        padding=True,
    ).to(device)

    # Compute rewriting targets
    rewriting_targets = torch.tensor(-100, device=device).repeat(
        len(rewriting_prompts) + len(kl_prompts), *input_tok["input_ids"].shape[1:]
    )
    all_prompts_sizes = input_tok["attention_mask"].sum(-1)
    for i in range(len(rewriting_prompts)):
        ex_len = all_prompts_sizes[i]
        ans_idx = i%n_answers
        rewriting_targets[i, ex_len - answers_length[ans_idx] - 1 : ex_len - 1] = answers.input_ids[ans_idx, :answers_length[ans_idx]]
    # Compute indices of the tokens where the fact is looked up
    lookup_idxs = np.array([
        find_fact_lookup_idx(
            prompt.replace(request["subject"], '{}', 1), request["subject"], tok, hparams.fact_token, verbose=(i == 0)
        )
        for i, prompt in enumerate(all_prompts)
    ])

    # Finalize rewrite and loss layers
    loss_layer = max(hparams.v_loss_layer, layer)
    print(f"Rewrite layer is {layer}")
    print(f"Tying optimization objective to {loss_layer}")

    # Set up an optimization over a latent vector that, when output at the
    # rewrite layer, i.e. hypothesized fact lookup location, will induce the
    # target token to be predicted at the final layer.
    delta = torch.zeros((model.config.n_embd,), requires_grad=True, device=device, dtype=dtype)
    target_init, kl_distr_init = None, None

    # Inserts new "delta" variable at the appropriate part of the computation
    def edit_output_fn(cur_out, cur_layer):
        nonlocal target_init

        if cur_layer == hparams.mlp_module_tmp.format(layer):
            # Store initial value of the vector of interest
            if target_init is None:
                print("Recording initial value of v*")
                # Initial value is recorded for the clean sentence
                target_init = cur_out[0, lookup_idxs_batch[0]].detach().clone()


            # for i, idx in enumerate(lookup_idxs_batch):
            #     cur_out[i, idx, :] += delta
            cur_out[list(range(len(lookup_idxs_batch))), lookup_idxs_batch, :] += delta
        return cur_out

    # Optimizer
    opt = torch.optim.Adam([delta], lr=hparams.v_lr)
    nethook.set_requires_grad(False, model)

    # Execute optimization
    batch_size = 22
    for it in range(hparams.v_num_grad_steps):
        weight_decay = None
        overall_nll_loss = torch.scalar_tensor(0, requires_grad=False, dtype=torch.float, device=device)
        overall_kl_loss = torch.scalar_tensor(0, requires_grad=False, dtype=torch.float, device=device)
        overall_good_nll_loss = torch.scalar_tensor(0, requires_grad=False, dtype=torch.float, device=device)
        overall_bad_nll_loss = torch.scalar_tensor(0, requires_grad=False, dtype=torch.float, device=device)
        overall_weight_decay = torch.scalar_tensor(0, requires_grad=False, dtype=torch.float, device=device)
        log_probs_good_answers = []
        log_probs_bad_answers = []
        weight_decay_added = False
        opt.zero_grad()
        
        for i in range(0, input_tok.input_ids.shape[0], batch_size):
            good_answer_mask_batch = good_answer_mask[i:i+batch_size]
            bad_answer_mask_batch = bad_answers_mask[i:i+batch_size]
            kl_mask_batch = kl_mask[i:i+batch_size]
            # answers_length_batch = answers_length_all[i:i+batch_size]
            # answers_length_batch = torch.cat([answers_length_batch[good_answer_mask_batch], answers_length_batch[bad_answer_mask_batch]])
            lookup_idxs_batch = lookup_idxs[i:i+batch_size]
            rewriting_targets_batch = rewriting_targets[i:i+batch_size]
            rewriting_targets_bad_batch = rewriting_targets_batch[bad_answer_mask_batch]
            rewriting_targets_batch = torch.cat([rewriting_targets_batch[good_answer_mask_batch], rewriting_targets_bad_batch])
            all_prompts_sizes_batch = all_prompts_sizes[i:i+batch_size]
            # Forward propagation
            with nethook.TraceDict(
                module=model,
                layers=[
                    hparams.layer_module_tmp.format(loss_layer),
                    hparams.mlp_module_tmp.format(layer),
                ],
                retain_input=False,
                retain_output=True,
                edit_output=edit_output_fn,
            ) as tr:
                logits = model(**{k:v[i:i+batch_size] for k,v in input_tok.items()}).logits
                
                # Compute distribution for KL divergence
                if kl_mask_batch.any():
                    logits_kl_mask = logits[kl_mask_batch]
                    kl_logits = torch.stack(
                        [
                            logits_kl_mask[j, idx, :]
                            for j, idx in enumerate(all_prompts_sizes_batch[kl_mask_batch]-1)
                        ],
                        dim=0,
                    )
                else:
                    kl_logits = logits[[],0]
                kl_log_probs = torch.nn.functional.log_softmax(kl_logits, dim=1)
                # NOTE : This works only because we have 1 KL prompt, in case where there are many, it breaks
                if kl_distr_init is None and kl_log_probs.shape[0] != 0:
                    kl_distr_init = kl_log_probs.detach().clone()

            # Compute loss for good answers
            log_probs_good = torch.log_softmax(logits[good_answer_mask_batch], dim=2)

            # Compute loss for bad answers
            log_probs_bad = log1m_softmax_kfrank(logits[bad_answer_mask_batch], dim=2)
            

            # Combine log(softmax) for good answers and log(1-softmax) for bad answers
            log_probs = torch.cat([log_probs_good, log_probs_bad])

            # This part is used only to get the sum of bad answer probs 
            n_good_batch = log_probs_good.shape[0]
            log_probs_bad2 = torch.log_softmax(logits[bad_answer_mask_batch], dim=2)
            log_probs_bad2 = torch.gather(
                log_probs_bad2,
                2,
                torch.where(rewriting_targets_batch[n_good_batch:] != -100, rewriting_targets_batch[n_good_batch:], 0).unsqueeze(2),
            ).squeeze(2)
            log_probs_bad2 = -(log_probs_bad2 * (rewriting_targets_batch[n_good_batch:] != -100).to(log_probs_bad2.dtype)).sum(1)
            log_probs_bad_answers.extend(log_probs_bad2)
            ##### END TEST

            loss = torch.gather(
                log_probs,
                2,
                torch.where(rewriting_targets_batch != -100, rewriting_targets_batch, 0).unsqueeze(2),
            ).squeeze(2)
            mask = (rewriting_targets_batch != -100).to(loss.dtype)
            

            # Aggregate total losses
            nll_loss_each = -(loss * mask)
            nll_loss_each = nll_loss_each.sum(-1)
            log_probs_good_answers.extend(nll_loss_each[:n_good_batch].tolist())
            nll_loss = nll_loss_each / norm_factor_loss
            nll_loss_good_batch = (nll_loss[:n_good_batch]).sum() 
            nll_loss_bad_batch = nll_loss[n_good_batch:].sum()
            nll_loss = nll_loss_good_batch + nll_loss_bad_batch
            if kl_distr_init is not None:
                kl_loss = hparams.kl_factor * torch.nn.functional.kl_div(
                    kl_distr_init, kl_log_probs, log_target=True, reduction="batchmean"
                )
            else:
                kl_loss = 0
            
            # weight_decay = hparams.v_weight_decay * torch.norm(delta) ** 2
            if weight_decay is None and not weight_decay_added:
                weight_decay_added = True
                weight_decay = hparams.v_weight_decay * (
                    torch.norm(delta) / torch.norm(target_init) ** 2
                )
            else:
                weight_decay = torch.scalar_tensor(0., dtype=dtype, device=loss.device)
            loss = nll_loss + kl_loss + weight_decay
            overall_nll_loss += nll_loss
            overall_good_nll_loss += nll_loss_good_batch
            overall_bad_nll_loss += nll_loss_bad_batch
            overall_kl_loss += kl_loss
            overall_weight_decay += weight_decay
            
            # Backpropagate and accumulate gradient
            loss.backward()

        if n_good:
            # This is to make sure loss' global minimum is 0 not some positive number that depend on the number of good answers
            # Global minimum for loss on good answers is reached when P(a|s) = 1/n_answers for all answers
            overall_good_nll_loss -= np.log(n_good) * n_good / n_answers
        overall_loss = overall_good_nll_loss + overall_bad_nll_loss + overall_weight_decay + overall_kl_loss
        log_probs_good_answers = (torch.tensor(log_probs_good_answers, device=answers_length.device, dtype=torch.float64)).view(len(context_templates), -1)
        log_probs_bad_answers = (torch.tensor(log_probs_bad_answers, device=answers_length.device, dtype=torch.float64)).view(len(context_templates), -1)
        print(
            f"loss {np.round(overall_loss.item(), 4)} = {np.round(overall_good_nll_loss.item(), 4)} + {np.round(overall_bad_nll_loss.item(), 4)} + {np.round(overall_kl_loss.item(), 4)} + {np.round(overall_weight_decay.item(), 4)} "
        )
        if n_good:
            print(
            f"sum prob of good :{request['good_answers']} "
            f"{torch.exp(-log_probs_good_answers).sum(-1).mean().item()}"
            )
        if n_bad:
            print(f"sum prob of bad :{request['bad_answers']} "
            f"{torch.exp(-log_probs_bad_answers).sum(-1).mean().item()}")

        if overall_good_nll_loss + overall_bad_nll_loss < 5e-2:
            break

        if it == hparams.v_num_grad_steps - 1:
            break

        opt.step()

        # Project within L2 ball
        max_norm = hparams.clamp_norm_factor * target_init.norm()
        if delta.norm() > max_norm:
            with torch.no_grad():
                delta[...] = delta * max_norm / delta.norm()

    target = target_init + delta

    # Retrieve cur_input, the current input to the 2nd MLP layer, and
    # cur_output, the original output of the 2nd MLP layer.
    cur_input, cur_output = get_module_input_output_at_word(
        model,
        tok,
        layer,
        context_template=request["update_prompt"][0],
        word=request["subject"],
        module_template=hparams.rewrite_module_tmp,
        fact_token_strategy=hparams.fact_token,
    )

    # Solving the linear system to compute the right vector
    right_vector = (target - cur_output) / torch.dot(cur_input, left_vector)
    print(f"Delta norm: {(target - cur_output).norm().item()}")
    print(
        f"Change in target norm: {target_init.norm().item()} to {target.norm().item()} => {(target.norm() - target_init.norm()).item()}"
    )
    print(f"Division Factor: {torch.dot(cur_input, left_vector).item()}")
    print(f"Right vector norm: {right_vector.norm()}")

    return right_vector


def get_module_input_output_at_word(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    layer: int,
    context_template: str,
    word: str,
    module_template: str,
    fact_token_strategy: str,
) -> Tuple[torch.Tensor]:
    """
    Retrieves detached representations for a word at the input and
    output of a particular layer module.
    """

    word_repr_args = dict(
        model=model,
        tok=tok,
        layer=layer,
        module_template=module_template,
    )
    if "subject_" in fact_token_strategy and fact_token_strategy.index("subject_") == 0:
        subtoken = fact_token_strategy[len("subject_") :]
        l_input, l_output = repr_tools.get_reprs_at_word_tokens(
            track="both",
            subtoken=subtoken,
            context_templates=[context_template],
            words=[word],
            **word_repr_args,
        )
    elif fact_token_strategy == "last":
        l_input, l_output = repr_tools.get_reprs_at_idxs(
            track="both",
            contexts=[context_template.format(word)],
            idxs=[[-1]],
            **word_repr_args,
        )
    else:
        raise ValueError(f"fact_token={fact_token_strategy} not recognized")

    l_input, l_output = l_input[0], l_output[0]
    return l_input.detach(), l_output.detach()


def find_fact_lookup_idx(
    prompt: str,
    subject: str,
    tok: AutoTokenizer,
    fact_token_strategy: str,
    verbose=True,
) -> int:
    """
    Computes hypothesized fact lookup index given a sentence and subject.
    """

    ret = None
    if fact_token_strategy == "last":
        ret = -1
    elif (
        "subject_" in fact_token_strategy and fact_token_strategy.index("subject_") == 0
    ):
        ret = repr_tools.get_words_idxs_in_templates(
            tok=tok,
            context_templates=[prompt],
            words=[subject],
            subtoken=fact_token_strategy[len("subject_") :],
        )[0][0]
    else:
        raise ValueError(f"fact_token={fact_token_strategy} not recognized")

    sentence = prompt.format(subject)
    if verbose:
        print(
            f"Lookup index found: {ret} | Sentence: {sentence} | Token:",
            tok.decode(tok(sentence)["input_ids"][ret]),
        )

    return ret
