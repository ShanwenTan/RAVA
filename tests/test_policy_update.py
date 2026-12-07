"""CPU checks of the actual actor, with synthetic logits and no model downloads."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

try:
    from rava.protocol import DataProto
    from rava.workers.actor.allocation_actor import DataParallelPolicyActor
    from rava.workers.actor.config import ActorConfig
except ImportError as exc:
    IMPORT_ERROR = str(exc)
else:
    IMPORT_ERROR = None


class ToyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Parameter(torch.randn(12, 12, generator=torch.Generator().manual_seed(7)))

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.table[input_ids])


@unittest.skipIf(IMPORT_ERROR is not None, f"Runtime dependencies unavailable: {IMPORT_ERROR}")
class PolicyUpdateTest(unittest.TestCase):
    def test_interleaved_updates_and_restored_phase(self):
        config = ActorConfig(
            use_torch_compile=False,
            padding_free=False,
            dynamic_batching=False,
            use_visual_allocation=True,
            credit_schedule="I",
            use_advantage_shaping=True,
            advantage_scaling_min=0.9,
            use_entropy_penalty=True,
            entropy_penalty_coef=0.12,
            micro_batch_size_per_device_for_update=2,
        )
        config.global_batch_size_per_device = 2
        model = ToyPolicy()
        actor = DataParallelPolicyActor(config, model, torch.optim.AdamW(model.parameters(), lr=1e-3))
        actor.rank, actor.world_size = 1, 1
        ids = torch.tensor([[1, 2, 3, 4, 5], [3, 4, 2, 1, 6]])
        old = model(ids).logits[:, -4:-1].log_softmax(-1).gather(-1, ids[:, -3:, None]).squeeze(-1).detach()
        aug = old + torch.tensor([[0.1, 0.3, -0.7], [-0.8, 0.6, 0.2]])
        batch = DataProto.from_dict(
            tensors={
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids),
                "position_ids": torch.arange(5).repeat(2, 1),
                "responses": ids[:, -3:],
                "response_mask": torch.ones((2, 3)),
                "old_log_probs": old,
                "aug_log_probs": aug,
                "paper_scores": torch.tensor([[1.0, 2.0, 0.0], [0.0, 2.0, 1.0]]),
                "advantages": torch.tensor([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]]),
            },
            non_tensors={"multi_modal_inputs": np.array([{}, {}], dtype=object)},
            meta_info={"temperature": 1.0, "global_step": 1},
        ).repeat(3)
        for step, expected in ((1, [1.0, 0.0, 1.0]), (12, [0.0, 1.0, 0.0])):
            batch.meta_info["global_step"] = step
            actor._update_step = 0
            before = model.table.detach().clone()
            with (
                patch("rava.utils.torch_functional.FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE", False),
                patch("torch.distributed.all_reduce"),
            ):
                metrics = actor.update_policy(batch)
            key = next(key for key in metrics if key.endswith("_continuous_update"))
            self.assertEqual(metrics[key], expected)
            self.assertTrue(torch.isfinite(model.table).all())
            self.assertFalse(torch.equal(before, model.table))


if __name__ == "__main__":
    unittest.main()
