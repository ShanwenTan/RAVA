# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Modified for RAVA.

import os
from collections import defaultdict
from typing import Any, Optional

import torch
import torch.distributed as dist
from einops import rearrange
from ray.experimental.tqdm_ray import tqdm
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributions import Categorical

from ...protocol import DataProto, batch_collate
from ...trainer.core_algos import average_loss, compute_kl, compute_policy_loss
from ...utils import torch_functional as VF
from ...utils.py_functional import append_to_dict
from ...utils.seqlen_balancing import prepare_dynamic_batch, restore_dynamic_batch
from ...utils.ulysses import gather_outputs_and_unpad, ulysses_pad_and_slice_inputs
from .base import BasePolicyActor
from .config import ActorConfig
from .rava_credit import allocate_credit, continuous_step, decision_relative_response

try:
    from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
except ImportError:
    pass
__all__ = ["DataParallelPolicyActor"]


class DataParallelPolicyActor(BasePolicyActor):
    def __init__(
        self, config: ActorConfig, actor_module: nn.Module, actor_optimizer: Optional[torch.optim.Optimizer] = None
    ):
        super().__init__(config)
        self.rank = int(os.getenv("RANK", "0"))
        self.world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        self._update_step = 0
        if config.use_torch_compile:
            self.log_probs_from_logits = torch.compile(VF.log_probs_from_logits, dynamic=True)
        else:
            self.log_probs_from_logits = VF.log_probs_from_logits
        if not hasattr(config, "credit_schedule"):
            return
        continuous_step(config.credit_schedule, 1)
        if config.competitor_k < 1:
            raise ValueError("competitor_k must be positive")
        if not config.use_visual_allocation or config.use_entropy_selection:
            raise ValueError("Paper RAVA requires perception on and entropy token filtering off")
        if config.use_context_propagation:
            raise ValueError("Paper local-coherence QP replaces credit-to-go; disable that option")

    def _forward_micro_batch(self, micro_batch: dict[str, torch.Tensor], temperature: float) -> torch.Tensor:
        capture = micro_batch.get("paper_capture", False)
        features = {}
        input_ids = micro_batch["input_ids"]
        (batch_size, seqlen) = input_ids.shape
        attention_mask = micro_batch["attention_mask"]
        position_ids = micro_batch["position_ids"]
        responses = micro_batch["responses"]
        response_length = responses.size(-1)
        if position_ids.dim() == 3:
            position_ids = position_ids.transpose(0, 1)
        multi_modal_inputs = defaultdict(list)
        if "multi_modal_inputs" in micro_batch:
            multi_modal_inputs = batch_collate(micro_batch["multi_modal_inputs"])
            multi_modal_inputs = {key: torch.cat(value, dim=0) for (key, value) in multi_modal_inputs.items()}
        else:
            multi_modal_inputs = {}
        if self.config.padding_free:
            (input_ids_rmpad, indices, *_) = unpad_input(input_ids.unsqueeze(-1), attention_mask)
            input_ids_rmpad = input_ids_rmpad.transpose(0, 1)
            if position_ids.dim() == 3:
                position_ids_rmpad = (
                    index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)
                    .transpose(0, 1)
                    .unsqueeze(1)
                )
            else:
                position_ids_rmpad = index_first_axis(
                    rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                ).transpose(0, 1)
            input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)
            if self.config.ulysses_size > 1:
                (input_ids_rmpad, position_ids_rmpad, pad_size) = ulysses_pad_and_slice_inputs(
                    input_ids_rmpad, position_ids_rmpad, sp_size=self.config.ulysses_size
                )
                (input_ids_rmpad_rolled, _, _) = ulysses_pad_and_slice_inputs(
                    input_ids_rmpad_rolled, None, self.config.ulysses_size
                )
            input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)
            output = self.actor_module(
                input_ids=input_ids_rmpad,
                attention_mask=None,
                position_ids=position_ids_rmpad,
                **multi_modal_inputs,
                use_cache=False,
            )
            logits_rmpad = output.logits.squeeze(0)
            logits_rmpad.div_(temperature)
            if capture:
                cross_ids = micro_batch.get("paper_cross_ids")
                if cross_ids is not None:
                    full_ids = cross_ids.new_zeros((batch_size, seqlen, cross_ids.shape[-1]))
                    full_ids[:, -response_length - 1 : -1] = cross_ids
                    cross_ids = index_first_axis(full_ids.flatten(0, 1), indices)
                    if self.config.ulysses_size > 1:
                        (cross_ids, _, _) = ulysses_pad_and_slice_inputs(cross_ids.T, None, self.config.ulysses_size)
                        cross_ids = cross_ids.T
                features = self._summarize_logits(logits_rmpad, input_ids_rmpad_rolled, cross_ids)
                for key, value in features.items():
                    if self.config.ulysses_size > 1:
                        value = gather_outputs_and_unpad(value, gather_dim=0, unpad_dim=0, padding_size=pad_size)
                    features[key] = pad_input(value, indices, batch_size, seqlen)[:, -response_length - 1 : -1]
            log_probs = self.log_probs_from_logits(logits=logits_rmpad, labels=input_ids_rmpad_rolled)
            if self.config.ulysses_size > 1:
                log_probs = gather_outputs_and_unpad(log_probs, gather_dim=0, unpad_dim=0, padding_size=pad_size)
            full_log_probs = pad_input(
                hidden_states=log_probs.unsqueeze(-1), indices=indices, batch=batch_size, seqlen=seqlen
            )
            log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]
            if getattr(self.config, "use_entropy_selection", False):
                dist_entropy = Categorical(logits=logits_rmpad)
                entropy = dist_entropy.entropy()
                if self.config.ulysses_size > 1:
                    entropy = gather_outputs_and_unpad(entropy, gather_dim=0, unpad_dim=0, padding_size=pad_size)
                full_entropy = pad_input(
                    hidden_states=entropy.unsqueeze(-1), indices=indices, batch=batch_size, seqlen=seqlen
                )
                entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]
            else:
                entropy = torch.zeros_like(log_probs)
        else:
            output = self.actor_module(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                **multi_modal_inputs,
                use_cache=False,
            )
            logits: torch.Tensor = output.logits
            logits.div_(temperature)
            logits = logits[:, -response_length - 1 : -1, :]
            if capture:
                features = self._summarize_logits(logits, responses, micro_batch.get("paper_cross_ids"))
            log_probs = self.log_probs_from_logits(logits, responses)
            if getattr(self.config, "use_entropy_selection", False):
                dist_entropy = Categorical(logits=logits)
                entropy = dist_entropy.entropy()
            else:
                entropy = torch.zeros_like(log_probs)
        return {"log_probs": log_probs, "entropy": entropy, **features}

    @torch.no_grad()
    def _summarize_logits(self, logits, labels, cross_ids=None):
        shape = logits.shape[:-1]
        flat = logits.reshape(-1, logits.shape[-1])
        labels = labels.reshape(-1, 1)
        cross = None if cross_ids is None else cross_ids.reshape(-1, cross_ids.shape[-1])
        result = defaultdict(list)
        for start in range(0, flat.shape[0], 128):
            chunk = flat[start : start + 128].float()
            log_z = chunk.logsumexp(-1, keepdim=True)
            (vals, ids) = chunk.topk(min(self.config.competitor_k, chunk.shape[-1]), dim=-1)
            result["top_ids"].append(ids)
            result["top_lp"].append(vals - log_z)
            result["sample_lp"].append(chunk.gather(-1, labels[start : start + 128]) - log_z)
            if cross is not None:
                result["cross_lp"].append(chunk.gather(-1, cross[start : start + 128]) - log_z)
        return {key: torch.cat(values).reshape(*shape, -1) for (key, values) in result.items()}

    @torch.no_grad()
    def compute_paper_features(self, data, cross_key=None, clean=False):
        self.actor_module.eval()
        temperature = data.meta_info["temperature"]
        keys = ["input_ids", "attention_mask", "position_ids", "responses"]
        if cross_key is not None:
            keys.append(cross_key)
        data = data.select(keys, ["multi_modal_inputs", "paper_clean_inputs"])
        if self.config.dynamic_batching:
            limit = self.config.micro_batch_size_per_device_for_experience * data.batch["input_ids"].size(-1)
            (batches, indices) = prepare_dynamic_batch(data, max_token_len=limit)
        else:
            batches = data.split(self.config.micro_batch_size_per_device_for_experience)
        collected = defaultdict(list)
        for batch in batches:
            inputs = {**batch.batch, **batch.non_tensor_batch, "paper_capture": True}
            if clean:
                inputs["multi_modal_inputs"] = inputs["paper_clean_inputs"]
            if cross_key is not None:
                inputs["paper_cross_ids"] = inputs[cross_key]
            output = self._forward_micro_batch(inputs, temperature)
            for key in ("log_probs", "top_ids", "top_lp", "sample_lp", "cross_lp"):
                if key in output:
                    collected[key].append(output[key])
        result = {key: torch.cat(values, dim=0) for (key, values) in collected.items()}
        if self.config.dynamic_batching:
            result = {key: restore_dynamic_batch(value, indices) for (key, value) in result.items()}
        return result

    @torch.no_grad()
    def compute_paper_clean(self, data):
        output = self.compute_paper_features(data)
        return {
            "old_log_probs": output["log_probs"],
            "paper_clean_ids": output["top_ids"],
            "paper_clean_lp": output["top_lp"],
            "paper_clean_sample_lp": output["sample_lp"].squeeze(-1),
        }

    @torch.no_grad()
    def compute_paper_aug(self, data):
        augmented = self.compute_paper_features(data, cross_key="paper_clean_ids")
        # Ray may deserialize a locked TensorDict. Keep temporary cross-support
        # tensors in a fresh container without modifying the caller's batch.
        cross_data = DataProto.from_dict(
            tensors={**data.batch, "paper_aug_ids": augmented["top_ids"]},
            non_tensors=dict(data.non_tensor_batch),
            meta_info=dict(data.meta_info),
        )
        clean = self.compute_paper_features(cross_data, cross_key="paper_aug_ids", clean=True)
        score = decision_relative_response(
            data.batch["responses"],
            data.batch["paper_clean_sample_lp"],
            augmented["sample_lp"].squeeze(-1),
            data.batch["paper_clean_ids"],
            augmented["top_ids"],
            data.batch["paper_clean_lp"],
            augmented["top_lp"],
            augmented["cross_lp"],
            clean["cross_lp"],
        )
        score = score * data.batch["response_mask"]
        return {"aug_log_probs": augmented["log_probs"], "paper_scores": score}

    def update_policy(self, data: DataProto) -> dict[str, Any]:
        self.actor_module.train()
        if "paper_scores" not in data.batch:
            raise ValueError("Missing paper_scores: run the RAVA clean/aug attribution pipeline first")
        global_step = int(data.meta_info.get("global_step", 0))
        continuous_step(self.config.credit_schedule, global_step)
        self._update_step = global_step - 1
        current_tau = self._current_tau()
        temperature = data.meta_info["temperature"]
        select_keys = ["input_ids", "attention_mask", "position_ids", "responses", "response_mask"]
        select_keys.extend(["old_log_probs", "ref_log_probs", "advantages"])
        non_tensor_select_keys = ["multi_modal_inputs"]
        if self.config.use_visual_allocation:
            select_keys.extend(["aug_log_probs", "paper_scores"])
        mini_batches = data.select(select_keys, non_tensor_select_keys).split(self.config.global_batch_size_per_device)
        metrics = defaultdict(list)
        num_mini_batches = len(mini_batches)
        for epoch in range(self.config.policy_epochs):
            if self.rank == 0:
                mini_batches = tqdm(mini_batches, desc="Train mini-batches", position=1)
            for mini_index, mini_batch in enumerate(mini_batches):
                optimizer_step = (
                    (global_step - 1) * self.config.policy_epochs * num_mini_batches
                    + epoch * num_mini_batches
                    + mini_index
                    + 1
                )
                is_continuous = continuous_step(self.config.credit_schedule, optimizer_step)
                metrics["actor/rava_continuous_update"].append(float(is_continuous))
                metrics["actor/rava_optimizer_step"].append(float(optimizer_step))
                total_response_tokens = torch.sum(mini_batch.batch["response_mask"])
                dist.all_reduce(total_response_tokens, op=dist.ReduceOp.SUM)
                (global_min_score, global_max_score) = (None, None)
                if self.config.use_advantage_shaping and self.config.use_visual_allocation:
                    with torch.no_grad():
                        mb_old_log_probs = mini_batch.batch["old_log_probs"]
                        mb_aug_log_probs = mini_batch.batch["aug_log_probs"]
                        mb_response_mask = mini_batch.batch["response_mask"]
                        mb_log_probs_diff = (mb_aug_log_probs - mb_old_log_probs).clamp(-20.0, 20.0)
                        mb_low_var_kl = (mb_log_probs_diff.exp() - mb_log_probs_diff - 1).contiguous()
                        mb_low_var_kl = torch.clamp(mb_low_var_kl, min=0.0, max=10.0)
                        mb_num_valid_tokens = mb_response_mask.sum(dim=1)
                        mb_num_valid_tokens_safe = torch.clamp(mb_num_valid_tokens, min=1)
                        mb_masked_low_var_kl = mb_low_var_kl * mb_response_mask
                        mb_sum_low_var_kl = mb_masked_low_var_kl.sum(dim=1)
                        all_sensitivity_scores = mb_sum_low_var_kl / mb_num_valid_tokens_safe
                        valid_scores_mask = mb_num_valid_tokens > 0
                        valid_scores = all_sensitivity_scores[valid_scores_mask]
                        if valid_scores.numel() > 1:
                            global_min_score = torch.quantile(valid_scores, 0.0)
                            global_max_score = torch.quantile(valid_scores, 1.0)
                if self.config.dynamic_batching:
                    max_input_len = mini_batch.batch["input_ids"].size(-1)
                    max_token_len = self.config.micro_batch_size_per_device_for_update * max_input_len
                    (micro_batches, _) = prepare_dynamic_batch(mini_batch, max_token_len=max_token_len)
                else:
                    micro_batches = mini_batch.split(self.config.micro_batch_size_per_device_for_update)
                if self.rank == 0:
                    micro_batches = tqdm(micro_batches, desc="Update policy", position=2)
                for micro_batch in micro_batches:
                    model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
                    response_mask = model_inputs["response_mask"]
                    old_log_probs = model_inputs["old_log_probs"]
                    advantages = model_inputs["advantages"]
                    output = self._forward_micro_batch(model_inputs, temperature=temperature)
                    log_probs = output["log_probs"]
                    entropy = output["entropy"]
                    loss_token_mask = None
                    low_var_kl = None
                    if self.config.use_entropy_selection:
                        top_p = self.config.top_p_entropy_tokens
                        num_valid_tokens = response_mask.sum(dim=1)
                        k = torch.ceil(num_valid_tokens * top_p).int()
                        masked_entropy = entropy.clone()
                        masked_entropy[~response_mask.bool()] = -float("inf")
                        (sorted_entropy_vals, sorted_indices) = torch.sort(masked_entropy, dim=1, descending=True)
                        range_tensor = torch.arange(entropy.size(1), device=entropy.device).expand_as(entropy)
                        rank_mask = range_tensor < k.unsqueeze(1)
                        top_p_mask = torch.zeros_like(entropy, dtype=torch.bool)
                        top_p_mask.scatter_(1, sorted_indices, rank_mask)
                        top_p_mask = top_p_mask.bool() & response_mask.bool()
                        loss_token_mask = top_p_mask.to(entropy.dtype)
                        k_safe_for_indexing = k.clone().clamp(min=1)
                        threshold_indices = (k_safe_for_indexing - 1).unsqueeze(1)
                        threshold_per_response = torch.gather(
                            sorted_entropy_vals, 1, threshold_indices.long()
                        ).squeeze(1)
                        valid_thresholds = threshold_per_response[k > 0]
                        if valid_thresholds.numel() > 0:
                            threshold = valid_thresholds.mean()
                        else:
                            threshold = torch.tensor(0.0, device=entropy.device)
                        with torch.no_grad():
                            num_total_valid_tokens = response_mask.sum()
                            num_selected_tokens = top_p_mask.sum()
                            if num_total_valid_tokens > 0:
                                actual_token_fraction = (num_selected_tokens / num_total_valid_tokens).item()
                                metrics["actor/entropy_token_fraction"].append(actual_token_fraction)
                                metrics["actor/entropy_threshold"].append(threshold.item())
                                selected_entropies = torch.masked_select(entropy, top_p_mask.bool())
                                if selected_entropies.numel() > 0:
                                    metrics["actor/entropy_mean_selected"].append(selected_entropies.mean().item())
                                rejected_mask = response_mask.bool() & ~top_p_mask.bool()
                                rejected_entropies = torch.masked_select(entropy, rejected_mask)
                                if rejected_entropies.numel() > 0:
                                    metrics["actor/entropy_mean_rejected"].append(rejected_entropies.mean().item())
                    if self.config.use_visual_allocation:
                        top_p = self.config.top_p_perception_tokens
                        aug_log_probs = model_inputs["aug_log_probs"]
                        log_probs_diff = (aug_log_probs - old_log_probs).clamp(-20.0, 20.0)
                        low_var_kl = (log_probs_diff.exp() - log_probs_diff - 1).contiguous()
                        low_var_kl = torch.clamp(low_var_kl, min=0.0, max=10.0)
                        low_var_kl_for_sort = low_var_kl.clone()
                        invalid_mask = ~response_mask.bool()
                        low_var_kl_for_sort[invalid_mask] = -torch.inf
                        num_valid_tokens = response_mask.sum(dim=1)
                        k = torch.ceil(num_valid_tokens * top_p).int()
                        (sorted_vals, sorted_indices) = torch.sort(low_var_kl_for_sort, dim=1, descending=True)
                        range_tensor = torch.arange(
                            low_var_kl_for_sort.size(1), device=low_var_kl_for_sort.device
                        ).expand_as(low_var_kl_for_sort)
                        rank_mask = range_tensor < k.unsqueeze(1)
                        hard_top_p_mask = torch.zeros_like(low_var_kl_for_sort, dtype=torch.bool)
                        hard_top_p_mask.scatter_(1, sorted_indices, rank_mask)
                        hard_top_p_mask = hard_top_p_mask.bool() & response_mask.bool()
                        perceptual_weight = allocate_credit(
                            model_inputs["paper_scores"],
                            response_mask,
                            rho=top_p,
                            tau=current_tau,
                            continuous=is_continuous,
                            max_iterations=self.config.solver_iterations,
                            tolerance=self.config.solver_tolerance,
                        )
                        with torch.no_grad():
                            counts = response_mask.sum(-1)
                            target = torch.floor(top_p * counts).clamp_min(1).minimum(counts)
                            error = (perceptual_weight.sum(-1) - target).abs().max()
                            metrics["actor/rava_budget_error"].append(error.item())
                            metrics["actor/rava_weight_min"].append(
                                perceptual_weight.masked_select(response_mask.bool()).min().item()
                                if response_mask.bool().any()
                                else 0.0
                            )
                            metrics["actor/rava_weight_max"].append(perceptual_weight.max().item())
                        if loss_token_mask is not None:
                            loss_token_mask = torch.maximum(
                                loss_token_mask.to(dtype=log_probs.dtype), perceptual_weight
                            )
                        else:
                            loss_token_mask = perceptual_weight
                        k_safe_for_indexing = k.clone().clamp(min=1)
                        threshold_indices = (k_safe_for_indexing - 1).unsqueeze(1)
                        threshold_per_response = torch.gather(sorted_vals, 1, threshold_indices.long()).squeeze(1)
                        valid_thresholds = threshold_per_response[k > 0]
                        if valid_thresholds.numel() > 0:
                            threshold = valid_thresholds.mean()
                        else:
                            threshold = torch.tensor(0.0, device=low_var_kl_for_sort.device)
                        with torch.no_grad():
                            num_total_valid_tokens = response_mask.sum()
                            num_selected_tokens = hard_top_p_mask.sum()
                            if num_total_valid_tokens > 0:
                                actual_token_fraction = (num_selected_tokens / num_total_valid_tokens).item()
                                metrics["actor/perception_token_fraction"].append(actual_token_fraction)
                                metrics["actor/low_var_kl_threshold"].append(threshold.item())
                                selected_low_var_kl = torch.masked_select(low_var_kl, hard_top_p_mask.bool())
                                if selected_low_var_kl.numel() > 0:
                                    metrics["actor/low_var_kl_mean_selected"].append(selected_low_var_kl.mean().item())
                                rejected_mask = response_mask.bool() & ~hard_top_p_mask.bool()
                                rejected_low_var_kl = torch.masked_select(low_var_kl, rejected_mask)
                                if rejected_low_var_kl.numel() > 0:
                                    metrics["actor/low_var_kl_mean_rejected"].append(rejected_low_var_kl.mean().item())
                                valid_pcg_weight = torch.masked_select(perceptual_weight, response_mask.bool())
                                if valid_pcg_weight.numel() > 0:
                                    rm = response_mask.to(dtype=perceptual_weight.dtype)
                                    w = perceptual_weight * rm
                                    effective_budget = w.sum(dim=1) / rm.sum(dim=1).clamp(min=1)
                                    metrics["actor/pcg_weight_budget_mean"].append(effective_budget.mean().item())
                                    metrics["actor/pcg_weight_mean"].append(valid_pcg_weight.mean().item())
                                    metrics["actor/pcg_weight_max"].append(valid_pcg_weight.max().item())
                                    rho_p = float(self.config.top_p_perception_tokens)
                                    s1 = w.sum(dim=1)
                                    s2 = (w * w).sum(dim=1)
                                    n_eff = s1 * s1 / (s2 + 1e-08)
                                    rho_t = (rho_p * rm.sum(dim=1)).clamp(min=1.0)
                                    metrics["actor/soft_topp_neff_frac"].append((n_eff / rho_t).mean().item())
                                    on_top = (w * hard_top_p_mask.to(dtype=w.dtype)).sum(dim=1)
                                    metrics["actor/soft_topp_align"].append((on_top / (s1 + 1e-08)).mean().item())
                                    metrics["actor/soft_topp_tau"].append(float(current_tau))
                                    cap_val = (
                                        max(float(getattr(self.config, "diagnostic_weight_cap_ratio", 4.0)), 1.0)
                                        * rho_p
                                    )
                                    at_cap = ((perceptual_weight >= 0.99 * cap_val).to(dtype=w.dtype) * rm).sum()
                                    metrics["actor/soft_topp_cap_frac"].append((at_cap / rm.sum().clamp(min=1)).item())
                    if self.config.use_entropy_selection and self.config.use_visual_allocation:
                        valid_loss_weight = torch.masked_select(loss_token_mask, response_mask.bool())
                        if valid_loss_weight.numel() > 0:
                            metrics["actor/combined_token_fraction"].append(
                                (valid_loss_weight.sum() / response_mask.sum().clamp(min=1)).item()
                            )
                        selected_mask = response_mask.bool() & loss_token_mask.bool()
                        rejected_mask = response_mask.bool() & ~loss_token_mask.bool()
                        selected_entropy = torch.masked_select(entropy, selected_mask)
                        if selected_entropy.numel() > 0:
                            metrics["actor/combined_entropy_mean_selected"].append(selected_entropy.mean().item())
                        rejected_entropy = torch.masked_select(entropy, rejected_mask)
                        if rejected_entropy.numel() > 0:
                            metrics["actor/combined_entropy_mean_rejected"].append(rejected_entropy.mean().item())
                        if low_var_kl is not None:
                            selected_perception = torch.masked_select(low_var_kl, selected_mask)
                            if selected_perception.numel() > 0:
                                metrics["actor/combined_perception_mean_selected"].append(
                                    selected_perception.mean().item()
                                )
                            rejected_perception = torch.masked_select(low_var_kl, rejected_mask)
                            if rejected_perception.numel() > 0:
                                metrics["actor/combined_perception_mean_rejected"].append(
                                    rejected_perception.mean().item()
                                )
                    if self.config.use_advantage_shaping and low_var_kl is not None:
                        with torch.no_grad():
                            num_valid_tokens = response_mask.sum(dim=1)
                            num_valid_tokens_safe = torch.clamp(num_valid_tokens, min=1)
                            masked_low_var_kl = low_var_kl * response_mask
                            sum_low_var_kl = masked_low_var_kl.sum(dim=1)
                            sensitivity_score = sum_low_var_kl / num_valid_tokens_safe
                            scaling_factor = torch.ones_like(sensitivity_score)
                            if (
                                global_min_score is not None
                                and global_max_score is not None
                                and (global_max_score - global_min_score > 1e-06)
                            ):
                                valid_scores_mask_micro = num_valid_tokens > 0
                                valid_scores_micro = sensitivity_score[valid_scores_mask_micro]
                                normalized_scores = (valid_scores_micro - global_min_score) / (
                                    global_max_score - global_min_score
                                )
                                normalized_scores = torch.clamp(normalized_scores, 0.0, 1.0)
                                target_min = self.config.advantage_scaling_min
                                mu_norm = normalized_scores.mean()
                                epsilon = 1e-08
                                target_max = target_min + (1.0 - target_min) / (mu_norm + epsilon)
                                metrics["actor/dynamic_scaling_max"].append(target_max.item())
                                target_range = target_max - target_min
                                mapped_scores = target_min + normalized_scores * target_range
                                scaling_factor[valid_scores_mask_micro] = mapped_scores
                            if (num_valid_tokens > 0).any():
                                metrics["actor/sensitivity_score_mean"].append(
                                    sensitivity_score[num_valid_tokens > 0].mean().item()
                                )
                            if global_min_score is not None:
                                metrics["actor/global_sensitivity_score_min"].append(global_min_score.item())
                                metrics["actor/global_sensitivity_score_max"].append(global_max_score.item())
                            metrics["actor/scaling_factor_mean"].append(scaling_factor.mean().item())
                        advantages = advantages * scaling_factor.unsqueeze(1)
                    (pg_loss, pg_metrics) = compute_policy_loss(
                        old_log_probs=old_log_probs,
                        log_probs=log_probs,
                        advantages=advantages,
                        response_mask=response_mask,
                        clip_ratio_low=self.config.clip_ratio_low,
                        clip_ratio_high=self.config.clip_ratio_high,
                        clip_ratio_dual=self.config.clip_ratio_dual,
                        loss_type=self.config.loss_type,
                        loss_avg_mode=self.config.loss_avg_mode,
                        loss_token_mask=loss_token_mask,
                    )
                    if self.config.use_kl_loss and "ref_log_probs" in model_inputs:
                        ref_log_probs = model_inputs["ref_log_probs"]
                        kld = compute_kl(
                            log_probs=log_probs, ref_log_probs=ref_log_probs, kl_penalty=self.config.kl_penalty
                        )
                        kl_loss = average_loss(kld, response_mask, mode=self.config.loss_avg_mode)
                        loss = pg_loss + kl_loss * self.config.kl_coef
                        metrics["actor/kl_loss"] = kl_loss.detach().item()
                        metrics["actor/kl_coef"] = self.config.kl_coef
                    else:
                        loss = pg_loss
                    if self.config.use_entropy_penalty:
                        entropy_loss = -VF.masked_mean(log_probs, response_mask)
                        loss = loss + entropy_loss * self.config.entropy_penalty_coef
                        metrics["actor/entropy_penalty_coef"] = self.config.entropy_penalty_coef
                    loss = loss * torch.sum(response_mask) * self.world_size / total_response_tokens
                    loss.backward()
                    batch_metrics = {f"actor/{k}": v for (k, v) in pg_metrics.items()}
                    batch_metrics["actor/pg_loss"] = pg_loss.detach().item()
                    append_to_dict(metrics, batch_metrics)
                grad_norm = self._optimizer_step()
                append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})
        self._update_step += 1
        return metrics

    def _optimizer_step(self) -> torch.Tensor:
        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(self.config.max_grad_norm)
        else:
            grad_norm = nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.max_grad_norm)
        if not torch.isfinite(grad_norm):
            print("Gradient norm is not finite. Skip update.")
        else:
            self.actor_optimizer.step()
        self.actor_optimizer.zero_grad()
        return grad_norm

    def _current_tau(self) -> float:
        tau_start = float(getattr(self.config, "transport_regularization_start", 0.1))
        tau_end = float(getattr(self.config, "transport_regularization_end", 0.05))
        anneal = int(getattr(self.config, "regularization_anneal_steps", -1))
        if anneal <= 0:
            return tau_start
        frac = min(1.0, float(self._update_step) / float(anneal))
        return tau_start + (tau_end - tau_start) * frac

    @torch.no_grad()
    def compute_log_prob(self, data: DataProto) -> torch.Tensor:
        self.actor_module.eval()
        temperature = data.meta_info["temperature"]
        select_keys = ["input_ids", "attention_mask", "position_ids", "responses"]
        non_tensor_select_keys = ["multi_modal_inputs"]
        data = data.select(select_keys, non_tensor_select_keys)
        if self.config.dynamic_batching:
            max_token_len = self.config.micro_batch_size_per_device_for_experience * data.batch["input_ids"].size(-1)
            (micro_batches, batch_idx_list) = prepare_dynamic_batch(data, max_token_len=max_token_len)
        else:
            micro_batches = data.split(self.config.micro_batch_size_per_device_for_experience)
        log_probs_lst = []
        if self.rank == 0:
            micro_batches = tqdm(micro_batches, desc="Compute log probs", position=1)
        for micro_batch in micro_batches:
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            log_probs = self._forward_micro_batch(model_inputs, temperature=temperature)["log_probs"]
            log_probs_lst.append(log_probs)
        log_probs = torch.concat(log_probs_lst, dim=0)
        if self.config.dynamic_batching:
            log_probs = restore_dynamic_batch(log_probs, batch_idx_list)
        return log_probs
