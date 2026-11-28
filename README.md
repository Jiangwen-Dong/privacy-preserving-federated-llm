# Privacy-preserving federated LLM fine-tuning

This prototype implements the first milestone in [the proposal](proposal.md). Three processes emulate institutions, each reading its own label-skewed training partition and the shared public holdout. The same training loop runs independent fine-tuning, server-based FedAvg, and peer-to-peer ring averaging.

The [DP utility study plan](docs/dp-utility-plan.md) records the validation split, screening recipes, and criteria for the next three-client comparison.

## Benchmark choices

| Component | Choice |
| --- | --- |
| Model | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), Apache 2.0. Each node trains rank-8 LoRA adapters on the query and value projections and a 77-class intent head. The backbone is frozen and uses BF16 on CUDA. |
| Data | [PolyAI Banking77](https://huggingface.co/datasets/PolyAI/banking77), CC BY 4.0. Remove normalized duplicate training inputs and train/test overlaps before label-wise Dirichlet partitioning (α = 0.5). Evaluate every node on the unchanged official test split. |
| Framework | [FlowerTune LLM](https://github.com/flwrlabs/flower/tree/main/examples/flowertune-llm) informs the PEFT workflow. The code directly uses [Flower Datasets partitioning](https://flower.ai/docs/datasets/ref-api/flwr_datasets.partitioner.DirichletPartitioner.html) and [Flower's FedAvg reducer](https://github.com/flwrlabs/flower/blob/v1.23.0/framework/py/flwr/server/strategy/aggregate.py). Both communication baselines use PyTorch Gloo so the comparison focuses on aggregation topology. |

Banking77 provides an objective intent-classification metric and short input sequences for a first run on 24 GB GPUs. The model and dataset Hub revisions are pinned in `fedllm/data.py`. The benchmark measures English banking intent classification, a fixed-label task.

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
  --task synthetic --device cpu --rounds 2 --local-steps 2 --batch-size 4 \
  --run-dir runs/cpu-smoke
torchrun --standalone --nproc-per-node=3 tests/check_aggregation.py
python -m unittest discover -s tests
python -m fedllm.verify runs/cpu-smoke
```

The aggregation check compares ring and Flower FedAvg against a direct tensor mean, including the payload-byte counts. Training ranks also compare configuration and initial adapter fingerprints before starting, and tag every model message with its round. If the local hostname cannot be resolved on macOS, set `GLOO_SOCKET_IFNAME=lo0` for these single-machine runs.

## Prepare Banking77 once

```bash
python -m fedllm.prepare --nodes 3 --output runs/banking77-data
```

The preparation command downloads the public benchmark and writes `node-N/train.jsonl` for each rank plus a `public/` directory with labels, provenance, and the test split. The default split has training shard sizes 3,424, 3,617, and 2,951 after removing seven train/test overlaps and four duplicate training inputs. Training opens its assigned file and the public files only. For a multi-host experiment, give each host only its own `node-N` directory and a copy of the public directory. The preparation command is for simulating clients from an already public dataset.

## Run on three RTX 3090s

Choose three idle physical GPUs and set `CUDA_VISIBLE_DEVICES` to their UUIDs from `nvidia-smi -L`. The first training run downloads the pinned model. Start with two rounds to check device assignment, peak VRAM, and end-to-end completion.

```bash
torchrun --standalone --nproc-per-node=3 -m fedllm \
  --data-dir runs/banking77-data --rounds 2 --local-steps 2 --batch-size 4 --eval-limit 96 \
  --run-dir runs/3090-smoke
python -m fedllm.verify runs/3090-smoke
```

Run the four pilot comparisons with identical model initialization, partitions, and training step counts. The smoke run's `--eval-limit` picks a seeded subset. The commands below evaluate on the full test split.

```bash
pilot=(--data-dir runs/banking77-data --rounds 4 --local-steps 12 \
       --batch-size 32 --eval-batch-size 32 --lr 0.001)
for mode in local central ring; do
  torchrun --standalone --nproc-per-node=3 -m fedllm \
    "${pilot[@]}" --mode "$mode" --max-epsilon 2 --run-dir "runs/${mode}-dp"
  python -m fedllm.verify "runs/${mode}-dp"
done
torchrun --standalone --nproc-per-node=3 -m fedllm \
  "${pilot[@]}" --mode ring --no-dp --run-dir runs/ring-public-no-dp
```

Defaults are 10 rounds, 20 optimizer steps per round, 32 records per step, and 64 tokens per record. DP runs compute gradients one record at a time, which reduces peak memory and increases training time. Results live in each run's `node-N/metrics.json` and final PEFT checkpoint in `node-N/adapter/`. The report includes per-node accuracy and macro-F1 on the shared held-out set, their node means, training and aggregation times, per-node sent and received tensor payloads, peak allocated training VRAM, and each node's full-run ε at the chosen δ. Payload counts cover model updates. Rank zero also acts as the aggregator in the central baseline.

For three machines with one GPU each, run the same experiment with `torchrun --nnodes=3 --nproc-per-node=1 --node-rank=<0,1,2> --master-addr=<rank-zero-host> --master-port=29500` on each machine. Use the same code, arguments, and package versions across hosts. Gloo peers require direct connectivity, and the benchmark assumes a trusted test network.

### RTX 3090 pilot

One run per arm used the pilot commands above and all 3,080 held-out examples. The pinned tokenizer fit 99.8% of prepared inputs within 64 tokens.

| Mode | Mean accuracy | Mean macro-F1 | Verified max ε at δ = 10⁻⁵ | Peak training allocation per GPU |
| --- | ---: | ---: | ---: | ---: |
| Independent LoRA with DP | 1.36% | 0.76% | 1.368 | 1.02 GiB |
| Centralized FedAvg with DP | 0.91% | 0.67% | 1.368 | 1.03 GiB |
| Ring averaging with DP | 1.01% | 0.66% | 1.368 | 1.03 GiB |
| Ring averaging without DP, public data | 49.22% | 45.07% | — | 3.25 GiB |

The hardware and task are suitable for this intent-classification benchmark. The DP arms were near the 1.30% uniform-guess accuracy on the balanced holdout, so this pilot establishes protocol execution and privacy accounting. It left open whether private adaptation could reach useful task performance.

The follow-up studies evaluate [public calibration and private LoRA](docs/dp-utility-plan.md) and [private residual heads on frozen Qwen features](docs/residual-head-study.md).

## Privacy scope

Each node starts from a fixed partition and samples a uniform batch without replacement at each optimizer step. With replace-one adjacency, the sensitivity of the sum of clipped per-record gradients is at most twice the clip norm. The code adds Gaussian noise with standard deviation `2 × clip × noise_multiplier` to that sum before dividing by batch size. [Google DP Accounting](https://github.com/google/differential-privacy/tree/main/python/dp_accounting) composes the sampled Gaussian events across all local steps and rounds. Node ε values can differ because partition sizes differ. Compare runs with the same partitions, step counts, noise multiplier, and δ.

The federation adjacency changes one record in one fixed, disjoint client's dataset. Conditional on past messages, updates from other clients depend on that record only through previously privatized outputs. Forwarding and averaging those outputs is post-processing. The federation bound is therefore the **maximum** of the per-client ε values at the common δ. Repeated releases from training on the same records across separate runs require their own sequential accounting. A person's records across several sites require a separate person-level privacy analysis.

`--max-epsilon` aborts before training if the scheduled steps exceed the requested bound. The verifier consumes only saved metrics, checks the completed step ledger and the claimed mechanism parameters, and recomputes per-client and federation ε. Its evidence covers the recorded accounting and the stated record-level model. The prototype uses public data and standard PyTorch noise generation. Applying the mechanism to confidential data requires validation of the finite-precision noise implementation and side channels, authenticated transport, and deployment controls that enforce client isolation.
