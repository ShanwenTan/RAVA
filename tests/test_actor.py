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
        self.table = torch.nn.Parameter(torch.randn(17, 17, generator=torch.Generator().manual_seed(17)))

    def forward(self, input_ids, vision, **kwargs):
        visual = vision.flatten()[0] * torch.linspace(-1, 1, 17)
        return SimpleNamespace(logits=self.table[input_ids] + visual)


@unittest.skipIf(IMPORT_ERROR is not None, f"Training dependencies unavailable: {IMPORT_ERROR}")
class RavaActorTest(unittest.TestCase):
    def test_clean_aug_pipeline_matches_full_vocabulary_reference(self):
        for padding_free in (False, True):
            for dynamic in (False, True):
                with self.subTest(padding_free=padding_free, dynamic=dynamic):
                    with patch("rava.utils.torch_functional.FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE", False):
                        self._check_pipeline(padding_free, dynamic)

    def _check_pipeline(self, padding_free, dynamic):
        config = ActorConfig(
            use_torch_compile=False,
            padding_free=padding_free,
            dynamic_batching=dynamic,
            use_visual_allocation=True,
            micro_batch_size_per_device_for_experience=1,
            competitor_k=3,
        )
        model = ToyPolicy()
        actor = DataParallelPolicyActor(config, model)
        actor.rank = 1
        ids = torch.tensor([[0, 3, 1, 4, 5, 6], [2, 8, 7, 9, 4, 3]])
        attention = torch.tensor([[0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
        clean_inputs = np.array([{"vision": torch.tensor([[1.0]])} for _ in range(2)], dtype=object)
        aug_inputs = np.array([{"vision": torch.tensor([[-2.0]])} for _ in range(2)], dtype=object)
        data = DataProto.from_dict(
            tensors={
                "input_ids": ids,
                "attention_mask": attention,
                "position_ids": attention.cumsum(-1) - 1,
                "responses": ids[:, -3:],
                "response_mask": torch.ones((2, 3)),
            },
            non_tensors={"multi_modal_inputs": clean_inputs},
            meta_info={"temperature": 1.0},
        )
        ordinary = actor.compute_log_prob(data)
        clean = actor.compute_paper_clean(data)
        torch.testing.assert_close(ordinary, clean["old_log_probs"])
        data = data.union(DataProto.from_dict(tensors=clean))
        data.non_tensor_batch.update(multi_modal_inputs=aug_inputs, paper_clean_inputs=clean_inputs)
        data.batch.lock_()
        result = actor.compute_paper_aug(data)
        self.assertTrue(data.batch.is_locked)
        self.assertNotIn("paper_aug_ids", data.batch)
        z = model(ids, torch.tensor([1.0])).logits[:, -4:-1].detach()
        a = model(ids, torch.tensor([-2.0])).logits[:, -4:-1].detach()
        expected = torch.zeros((2, 3))
        for i in range(2):
            for t in range(3):
                label = data.batch["responses"][i, t].item()
                candidates = sorted(
                    (set(z[i, t].topk(3).indices.tolist()) | set(a[i, t].topk(3).indices.tolist())) - {label}
                )
                mass = z[i, t].softmax(-1)[candidates] + a[i, t].softmax(-1)[candidates]
                delta = z[i, t] - a[i, t]
                expected[i, t] = delta[label] - (mass / mass.sum() * delta[candidates]).sum()
        torch.testing.assert_close(result["paper_scores"], expected, atol=1e-06, rtol=1e-05)
        self.assertFalse(result["paper_scores"].requires_grad)


if __name__ == "__main__":
    unittest.main()
