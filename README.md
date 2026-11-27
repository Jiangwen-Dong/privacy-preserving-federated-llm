# Privacy-preserving federated LLM fine-tuning

This prototype implements the first milestone in [the proposal](proposal.md). Three processes emulate institutions, each with its own label-skewed training partition. The same training loop runs independent fine-tuning, server-based FedAvg, and peer-to-peer ring averaging.

## Benchmark choices

| Component | Choice |
| --- | --- |
| Model | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), Apache 2.0. Each node trains rank-8 LoRA adapters on the query and value projections and a 77-class intent head. The backbone is frozen and uses BF16 on CUDA. |
| Data | [PolyAI Banking77](https://huggingface.co/datasets/PolyAI/banking77), CC BY 4.0. Partition the official training split with label-wise Dirichlet sampling (α = 0.5). Evaluate every node on the same official test split. |
| Framework | [FlowerTune LLM](https://github.com/flwrlabs/flower/tree/main/examples/flowertune-llm) informs the PEFT workflow. The code directly uses [Flower Datasets partitioning](https://flower.ai/docs/datasets/ref-api/flwr_datasets.partitioner.DirichletPartitioner.html) and [Flower's FedAvg reducer](https://github.com/flwrlabs/flower/blob/v1.23.0/framework/py/flwr/server/strategy/aggregate.py). Both communication baselines use PyTorch Gloo so the comparison focuses on aggregation topology. |

Banking77 provides an objective intent-classification metric and short input sequences for a first run on 24 GB GPUs. The model and dataset Hub revisions are pinned in `fedllm/data.py`. This benchmark measures classification performance.

## Install

Use Python 3.11 or 3.12. On the GPU machine, install a [CUDA-enabled PyTorch build](https://pytorch.org/get-started/locally/) compatible with the installed NVIDIA driver, then install the project into the same environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Verify the three-node run

The CPU smoke run uses generated examples and a tiny Qwen configuration. It exercises PEFT, private local training, and peer-to-peer aggregation without downloading data or model weights.

```bash
torchrun --standalone --nproc-per-node=3 -m fedllm \
  --task synthetic --device cpu --rounds 2 --local-steps 2 --batch-size 4
torchrun --standalone --nproc-per-node=3 tests/check_aggregation.py
```

The second command checks ring and Flower FedAvg against a direct tensor mean, including the payload-byte counts. If the local hostname cannot be resolved on macOS, set `GLOO_SOCKET_IFNAME=lo0` for these single-machine runs.

## Run on three RTX 3090s

Start with two rounds to check device assignment, peak VRAM, and end-to-end completion. The first Banking77 run downloads the public dataset and model weights to the Hugging Face cache.

```bash
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc-per-node=3 -m fedllm \
  --rounds 2 --local-steps 2 --batch-size 4 --eval-limit 96 \
  --run-dir runs/3090-smoke
```

Then run the four comparisons with identical model initialization, partitions, and training step counts. The smoke run's `--eval-limit` picks a seeded subset. Omit it to evaluate on the full test split and use a fresh output directory for each run.

```bash
for mode in local central ring; do
  CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc-per-node=3 -m fedllm \
    --mode "$mode" --run-dir "runs/${mode}-dp"
done
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc-per-node=3 -m fedllm \
  --mode ring --no-dp --run-dir runs/ring-public-no-dp
```

Defaults are 10 rounds, 20 optimizer steps per round, 32 records per step, and 64 tokens per record. DP runs compute gradients one record at a time, which reduces peak memory and increases training time. Results live in each run's `node-N/metrics.json` and final PEFT checkpoint in `node-N/adapter/`. The report includes per-node accuracy and macro-F1 on the shared held-out set, their node means, training and aggregation times, per-node sent and received tensor payloads, peak allocated training VRAM, and each node's full-run ε at the chosen δ. Payload counts cover model updates. Rank zero also acts as the aggregator in the central baseline.

For three machines with one GPU each, run the same experiment with `torchrun --nnodes=3 --nproc-per-node=1 --node-rank=<0,1,2> --master-addr=<rank-zero-host> --master-port=29500` on each machine. Use the same code, arguments, and package versions across hosts. Gloo peers require direct connectivity, and the benchmark assumes a trusted test network.

## Privacy scope

Each node starts from a fixed partition and samples a uniform batch without replacement at each optimizer step. With replace-one adjacency, the sensitivity of the sum of clipped per-record gradients is at most twice the clip norm. The code adds Gaussian noise with standard deviation `2 × clip × noise_multiplier` to that sum before dividing by batch size. [Google DP Accounting](https://github.com/google/differential-privacy/tree/main/python/dp_accounting) composes the sampled Gaussian events across all local steps and rounds. Node ε values can differ because partition sizes differ. Compare runs with the same partitions, step counts, noise multiplier, and δ.

The accounting describes the released updates and adapters in the research mechanism, assuming honest execution, independent private randomness at each node, and fixed membership and partition sizes. The ring forwards previously privatized updates and peers average them with equal weights. The prototype uses public data, standard PyTorch noise generation, and performance telemetry. A private-data deployment would need separate validation of randomness and side channels, authenticated transport, and accounting for any repeated releases.
