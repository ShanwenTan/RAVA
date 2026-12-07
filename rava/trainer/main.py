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

import json
import os

import ray
from omegaconf import OmegaConf

from ..single_controller.ray import RayWorkerGroup
from ..utils.tokenizer import get_processor, get_tokenizer
from ..workers.fsdp_workers import FSDPWorker
from ..workers.reward import BatchFunctionRewardManager, SequentialFunctionRewardManager
from .config import PolicyConfig
from .data_loader import create_dataloader
from .ray_trainer import RayPolicyTrainer, ResourcePoolManager, Role


@ray.remote(num_cpus=1)
class Runner:
    def run(self, config: PolicyConfig):
        print(json.dumps(config.to_dict(), indent=2))
        tokenizer = get_tokenizer(
            config.worker.actor.model.model_path,
            override_chat_template=config.data.override_chat_template,
            trust_remote_code=config.worker.actor.model.trust_remote_code,
            use_fast=True,
        )
        processor = get_processor(
            config.worker.actor.model.model_path,
            override_chat_template=config.data.override_chat_template,
            trust_remote_code=config.worker.actor.model.trust_remote_code,
            use_fast=True,
        )
        ray_worker_group_cls = RayWorkerGroup
        role_worker_mapping = {Role.ActorRolloutRef: ray.remote(FSDPWorker), Role.Critic: ray.remote(FSDPWorker)}
        global_pool_id = "global_pool"
        resource_pool_spec = {global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes}
        mapping = {Role.ActorRolloutRef: global_pool_id, Role.Critic: global_pool_id}
        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)
        if config.worker.reward.reward_type == "sequential":
            RewardManager = SequentialFunctionRewardManager
        elif config.worker.reward.reward_type == "batch":
            RewardManager = BatchFunctionRewardManager
        else:
            raise NotImplementedError(f"Unknown reward type {config.worker.reward.reward_type}.")
        RemoteRewardManager = ray.remote(RewardManager).options(num_cpus=config.worker.reward.num_cpus)
        reward_fn = RemoteRewardManager.remote(config.worker.reward, tokenizer)
        val_reward_fn = RemoteRewardManager.remote(config.worker.reward, tokenizer)
        (train_dataloader, val_dataloader) = create_dataloader(config.data, tokenizer, processor)
        trainer = RayPolicyTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            reward_fn=reward_fn,
            val_reward_fn=val_reward_fn,
        )
        trainer.init_workers()
        trainer.fit()


def main():
    cli_args = OmegaConf.from_cli()
    default_config = OmegaConf.structured(PolicyConfig())
    if hasattr(cli_args, "config"):
        config_path = cli_args.pop("config", None)
        file_config = OmegaConf.load(config_path)
        default_config = OmegaConf.merge(default_config, file_config)
    policy_config = OmegaConf.merge(default_config, cli_args)
    policy_config: PolicyConfig = OmegaConf.to_object(policy_config)
    policy_config.deep_post_init()
    if not ray.is_initialized():
        env_vars = {
            "TOKENIZERS_PARALLELISM": "true",
            "NCCL_DEBUG": "WARN",
            "VLLM_LOGGING_LEVEL": "WARN",
            "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "VLLM_ALLREDUCE_USE_SYMM_MEM": "0",
        }
        for key in (
            "CUDA_HOME",
            "HF_DATASETS_OFFLINE",
            "HF_HUB_OFFLINE",
            "NCCL_IB_DISABLE",
            "NCCL_IB_HCA",
            "NCCL_NET_GDR_LEVEL",
            "NCCL_SOCKET_IFNAME",
            "GLOO_SOCKET_IFNAME",
            "RAY_memory_monitor_refresh_ms",
            "RAY_memory_usage_threshold",
            "SWANLAB_API_KEY",
            "SWANLAB_DIR",
            "SWANLAB_MODE",
            "SWANLAB_RUN_ID",
            "SWANLAB_RESUME",
            "VLLM_ALLREDUCE_USE_FLASHINFER",
            "VLLM_FLASHINFER_ALLREDUCE_BACKEND",
            "TOKENIZERS_PARALLELISM",
            "VLLM_LOGGING_LEVEL",
            "http_proxy",
            "https_proxy",
            "no_proxy",
        ):
            value = os.environ.get(key)
            if value is not None:
                env_vars[key] = value
        runtime_env = {"env_vars": env_vars}
        ray_kwargs = {"runtime_env": runtime_env}
        ray_address = os.environ.get("RAY_ADDRESS")
        if ray_address:
            ray_kwargs["address"] = ray_address
        ray.init(**ray_kwargs)
    runner = Runner.remote()
    ray.get(runner.run.remote(policy_config))
    if policy_config.trainer.ray_timeline is not None:
        ray.timeline(filename=policy_config.trainer.ray_timeline)


if __name__ == "__main__":
    main()
