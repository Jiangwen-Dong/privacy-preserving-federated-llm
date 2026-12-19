# Privacy-preserving federated LLM fine-tuning

This project studies whether organizations can improve request routing by training together while keeping their records on site. The classifier uses a calibrated intent head. The [generative study](#generative-routing-with-sft-and-rl) trains the language model to produce a complete intent name. Both use frozen Qwen2.5-Instruct backbones and rank-8 LoRA. [Banking77](https://huggingface.co/datasets/PolyAI/banking77) and [CLINC150](https://aclanthology.org/D19-1131/) are public benchmarks. A separate public CFPB study classifies complaint narratives by financial product across three named companies.

## Project status

The locked Banking77 and CLINC150 comparisons support rank-8 one-time averaging as the current utility reference. Classifier-only averaging passed a second-partition efficiency screen and remains a candidate for independent confirmation. One-time training now reserves each site’s full DP budget before it releases its adapter and verifies the saved model at every site. On CFPB June validation, independent local models outscored both shared variants in the matched seed-43 comparison. The next deployment milestone is a public-data rehearsal on three approved hosts.

The repository tracks source, tests, configuration and this README. Research notes under `docs/`, the project proposal, data and experiment artifacts are stored in the local workspace or on the research server.

The current generative experiment compares [0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) on English intent routing. Its validation results are separate from the locked classifier comparisons below. All sites in these studies are logical processes on one host. Use only public or synthetic data.

## Three companies as local training nodes

Imagine three fictional companies that want to classify support tickets using the same intent labels. Each node starts from the same model and a head calibrated with public examples. The companies below illustrate how the public Banking77 benchmark was partitioned. The counts are measured from seed 42 after reserving the public calibration and validation sets.

| Company | Rank and local file | Training records | Examples of frequent intents |
| --- | --- | ---: | --- |
| A, a retail bank | 0 · `node-0/train.jsonl` | 2,921 | Reverted top-ups (125), card arrival (124) |
| B, a card issuer | 1 · `node-1/train.jsonl` | 3,044 | Card payment fees (159), extra charges on statements (140) |
| C, a digital bank | 2 · `node-2/train.jsonl` | 2,487 | Incorrect cash withdrawal amounts (147), refund requests (134) |

The three training shards are disjoint. Their pairwise label-distribution distances are 0.659 (A–B), 0.650 (A–C), and 0.689 (B–C), measured as half the sum of the absolute differences in intent proportions. A distance of 0 means identical proportions and 1 means disjoint label support.

In a ring round, all three nodes train on their own records at the same time. Each clips per-record gradients and adds noise locally. The nodes forward the resulting adapter updates around **A → B → C → A**, and each computes its own copy of the equal-weight mean before the next round. A rendezvous host coordinates startup. The ring uses peers for model aggregation and exposes each individual **noisy** update to all peers. Training records stay in their assigned local directory.

| Comparison | What the companies do |
| --- | --- |
| Independent local DP | Each company trains and keeps its own adapter. |
| One-time averaging | Combine the final local DP adapters once. This is the reference for whether repeated communication pays off. |
| Central DP | Each company sends its noisy update to rank 0 every round. Rank 0 computes and returns the equal-weight mean. |
| Ring DP | Peers exchange noisy updates and apply the same mean every round. |

The centralized baseline uses Flower's reducer with equal institution weights. The original FedAvg formulation uses example-count weights. Both implementations here use PyTorch Gloo. [FedAvg paper](https://proceedings.mlr.press/v54/mcmahan17a.html)

## Current evidence

**Banking77 locked test.** Three client partitions and three repeats per partition produced 27 verified DP training runs. The test has 3,080 examples. All private arms used a maximum per-run ε of about 1.990 at δ = 10⁻⁵. The one-time baseline averaged the factors from existing local checkpoints.

| Method | Macro-F1 | Accuracy | Mean worst-site macro-F1 |
| --- | ---: | ---: | ---: |
| Independent local DP | 0.5635 | 56.31% | 0.4779 |
| One-time averaging | **0.5654** | 56.52% | 0.4760 |
| Central DP | 0.5653 | **56.53%** | 0.4750 |
| Ring DP | 0.5645 | 56.42% | 0.4736 |

Ring minus one-time averaging was **−0.094 macro-F1 points**, with a bootstrap 95% interval of **[−0.208, +0.016] points** over partitions and repeats. The upper bound is below the **+0.50-point** margin set for a worthwhile benefit from repeated communication.

**CLINC150 locked test.** Three client partitions and three repeats per partition produced 27 verified DP training runs across local, central, and ring. The test has 4,500 examples across 150 intents. The main comparison used maximum per-run ε ≤ 2 at δ = 10⁻⁵. Both one-time baselines reuse the local DP checkpoints.

| Method | Macro-F1 | Accuracy | Mean worst-site macro-F1 |
| --- | ---: | ---: | ---: |
| Calibrated public head | 0.6319 | 62.89% | 0.5581 |
| Independent local DP | 0.6342 | 63.19% | 0.5606 |
| One-time factor average | 0.6349 | 63.26% | 0.5609 |
| One-time effective average, rank 8 | 0.6348 | 63.26% | 0.5603 |
| Central DP | 0.6348 | 63.24% | 0.5607 |
| Ring DP | 0.6348 | 63.25% | 0.5608 |

Ring minus the prespecified one-time effective average was **−0.002 macro-F1 points**, with a paired 95% interval of **[−0.151, +0.112]**. The interval stays below the +0.50-point threshold for advancing repeated communication on utility grounds. On the reference partition, adding noise at ε ≈ 2 cost 8.40 macro-F1 points relative to clipping alone. Tightening the budget to ε ≈ 1 cost a further 0.24 points for ring. All 36 DP ledgers passed recomputation.

**CLINC150 rank pilot.** On partition 42 with three validation repeats, rank 4 improved the one-time effective mean by 0.12 macro-F1 points over rank 8, below the +0.50-point replication threshold. Ring DP moved by +0.01 points, and public clipping-only ring fell by 1.95 points. At the same verified ε ≈ 1.990 and δ = 10⁻⁵, the rank-4 ring carried 38,854,656 update bytes over four rounds, down from 64,806,912. These results cover one validation partition.

**CLINC150 classifier-only pilot.** On the same validation partition and three repeats at ε ≈ 1.990, one-time classifier averaging scored 0.64870 macro-F1. The rank-8 effective average scored 0.64882 and the public initialization scored 0.64509. The classifier-only one-time change was −0.012 macro-F1 points, with a mean worst-site change of −0.015 points. Ring payload fell from 64,806,912 to 12,902,400 bytes. Public clipping-only ring fell by 5.10 macro-F1 points, and DP ring fell by 0.18 points. The result motivates a separate efficiency evaluation.

**CLINC150 second-partition efficiency screen.** On partition 43, three paired validation repeats at ε ≈ 1.990 yielded one-time macro-F1 of 0.64873 for classifier-only and 0.64938 for rank 8. The mean differences were −0.065 macro-F1 points and −0.042 worst-site points. All pairs met the prespecified 0.50-point loss tolerance. Training process wall time was 106.9 versus 215.6 seconds by median on the same GPUs. The synthetic one-time central exchange used 2.15 versus 10.80 MB of tensor payload. This screen supports an independent efficiency confirmation.

**Fixed-A validation on CLINC150.** Keeping the same LoRA A at all three sites makes averaging B equivalent to averaging effective updates. On partition 43, three seeds gave mean macro-F1 of 0.65128 for one-time release and 0.65088 for four ring exchanges. Ring minus one-time averaged −0.041 macro-F1 points, with individual changes of +0.020, −0.156 and +0.013. Total sent tensor payload was 5,296,128 bytes for one-time and 31,776,768 for ring. Maximum record-level ε was 1.990 per run and 3.386 across these six releases at δ = 10⁻⁵. [FFA-LoRA](https://proceedings.iclr.cc/paper_files/paper/2024/hash/4e243e95c913b367775d71d7182b99d9-Abstract-Conference.html)

**CFPB company validation.** Each site uses published complaints about one company, with 817 training records for Bank of America, 1,217 for JPMorgan Chase and 864 for Wells Fargo. The three labels are checking or savings account, credit card, and mortgage. April–May 2024 provides training, June provides 1,378 later validation cases and July is held out. The input contains only the published narrative. A separate 150-example sample from other companies in the training period calibrates the public classifier. Data preparation checks the publisher archive checksum, complaint IDs, and normalized templates across sites and splits. [Official archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/)

| June validation method at 256 tokens | Seed 42 pooled macro-F1 | Seed 43 pooled macro-F1 | Seed 43 worst-company macro-F1 |
| --- | ---: | ---: | ---: |
| Public head | 0.49406 | 0.49406 | 0.44229 |
| Classifier-only, independent local | — | 0.51494 | 0.46175 |
| Classifier-only, one-time shared | 0.50237 | 0.51107 | 0.45430 |
| Rank-8, independent local | — | 0.51427 | 0.46360 |
| Rank-8, one-time effective mean | 0.49919 | 0.51080 | 0.45094 |

The seed-43 local and shared scores use the same locally trained adapters and holdout cases. The pooled score sums the three confusion matrices before computing macro-F1. Each run used ε ≤ 1.990 at δ = 10⁻⁵. The four releases together cost at most ε = 3.241 in the study journal. For classifier-only minus rank-8, the seed-43 paired day-bootstrap 95% intervals were [−0.520, +0.708] points for pooled macro-F1 and [−0.744, +1.603] for the worst company. Both cross the provisional −0.50-point noninferiority margin. These intervals condition on the two fitted checkpoints and on the June sampling window. July has yet to be scored.

**Does reading more of the complaint help?** At 256 tokens, 611 of 1,378 June narratives were truncated. At 512, 217 were truncated. Two further classifier-only runs kept the same public initialization, site partitions, optimizer schedule and per-run privacy bound. Each row below shows the change from training and scoring at 256. Intervals resample the same 30 June days across all companies and both methods.

| Training / scoring tokens | Seed | Pooled macro-F1 change, points [95% CI] | Worst-company change, points [95% CI] |
| --- | ---: | ---: | ---: |
| 256 / 512 | 42 | +2.87 [+0.78, +4.82] | +3.36 [−0.90, +6.26] |
| 256 / 512 | 43 | +2.54 [+0.44, +4.58] | +2.49 [−1.77, +5.74] |
| 512 / 512 | 42 | +2.91 [+0.86, +4.92] | +3.06 [−1.17, +5.70] |
| 512 / 512 | 43 | +2.14 [−0.26, +4.37] | +2.60 [−1.94, +5.90] |

Both options missed the prespecified worst-company gate, which requires a mean gain of at least 0.50 points, a positive worst-company lower bound and a pooled lower bound above −0.50 at each seed. At 512/512 independent local heads also scored higher than their fused counterparts at both seeds. Across 112 June mortgages, the 256/256 shared head correctly classified 67 and 68 at seeds 42 and 43. The 512/512 head correctly classified 60 and 62. The public-only head reached 0.52927 pooled macro-F1 at 512, compared with 0.53146 and 0.53247 for the shared 512-trained heads.

At seed 43 on the same three RTX 3090s, moving from 256/256 to 512/512 increased training process wall time from 45.7 to 51.4 seconds and peak allocated memory from 1.23 to 1.51 GiB. Both sent 43,008 tensor bytes. On a separate idle RTX 3090, scoring all 1,378 pretokenized cases took a median of 6.23 seconds at 256 and 12.17 seconds at 512 over four timed passes per length, using the public head and batch 32. The six releases now compose to a maximum record-level ε of 3.893 at δ = 10⁻⁵ under the enrolled cap of 4. Evaluating these released models on published holdouts incurs no further training charge.

**Transport.** The original forwarding ring and central reducer matched the direct mean with synthetic FP32 vectors at 3, 5, and 8 logical clients on one host. The forwarding ring sent 1.5× the aggregate tensor bytes of central averaging at three clients and 4× at eight. With a simulated 20 ms delay at one of eight ranks, p95 round time was 55.5 ms for ring and 48.8 ms for central. The additional `chunked-ring` mode reduces and redistributes equal padded blocks. For `n` ranks and `d` FP32 parameters, each rank sends `8 × (n − 1) × ceil(d / n)` bytes per exchange. Peers can observe individual noised chunks.

## Evaluation metrics and gates

| Measure | Reporting rule |
| --- | --- |
| Task utility | Primary metric is macro-F1 on the shared holdout, computed as the unweighted mean of intent-level F1 scores. Also report accuracy. A change from 0.6500 to 0.6550 is +0.50 macro-F1 points. |
| Per-site utility | Report each site's score and the worst-site macro-F1. Banking77 and CLINC150 reweight a shared holdout using site intent frequencies. CFPB directly scores each company's later complaints and pools the three confusion matrices for the overall score. |
| Privacy | Report each client's verified ε and the maximum at a common δ. Use maximum ε ≤ 2 at δ = 10⁻⁵ for the main record-level comparison. Public research sweeps use caps of 1, 2, and 4 with the same δ. |
| Systems | Report total and busiest-rank update bytes, median and p95 round time, end-to-end training time, and peak GPU memory. Identify the hosts and network setup used for each measurement. Report tensor payload bytes separately from wire traffic. |
| Uncertainty | Report the individual repeats and partitions, mean and standard deviation, and a 95% interval for the method difference. Resample partitions and repetitions within partitions for the cross-partition estimate. Distinct sharding seeds on one public corpus measure sensitivity to partitions of that corpus. |

| Gate | Pass criterion |
| --- | --- |
| Data and setup | Audit disjoint training shards and public splits, verify the model and dataset revisions and initialization, and document label skew. Freeze the holdout, evaluation rules, baselines, and training budget before test scoring. |
| Run validity | All ranks complete the planned steps. The ledger recomputes under the chosen ε cap. On identical input updates, central and ring match a direct mean. Each saved checkpoint reloads and reproduces its rank's logged validation score. Check shared peer tensors against rank 0 before scoring its checkpoint. |
| Fair comparison | Match client data, model initialization, client weights, training work, and privacy target. Publish equal validation search budgets when tuning methods separately. Reserve the test until recipe selection is finished. |
| Repeated federation | Advance for utility if the mean gain over the strongest prespecified one-time baseline is at least **+0.50 macro-F1 points**, the 95% interval supports a positive gain, and per-site results support the choice. When the upper bound is below +0.50 points, keep one-time averaging as the utility reference. Report the remaining cases as inconclusive for this decision. |
| Confidential pilot | Agree with partners on the protected unit, cumulative release budget, and acceptable global and worst-site utility. Verify file isolation and authenticated transport on separate hosts, audit the noise implementation and observable outputs, and test interrupted rounds and retry accounting. |

The direct-mean unit check uses relative tolerance `1e-6` and absolute tolerance `1e-7`. For trained checkpoints, the public evaluator checks peer tensors with relative tolerance `1e-5` and absolute tolerance `1e-6`, checks that saved tensors reload exactly, and compares validation scores with the logs of their originating ranks.

### Scope of the privacy claim

The research accountant covers replacing one training record in one fixed, disjoint shard, assuming the originating site runs the mechanism correctly. Each site samples fixed-size batches without replacement, clips each record's gradient to norm `C`, and adds Gaussian noise with standard deviation `2 × C × noise_multiplier` to the clipped sum. The accountant composes local steps. Under the stated record and transcript assumptions, the maximum per-site ε bounds the federation for one run. [Subsampled Rényi DP](https://proceedings.mlr.press/v89/wang19b.html)

A repeat training run on the same confidential records contributes to the cumulative privacy budget. Customer-level protection needs a contribution model covering all of a person's records. In a single-host public-data test, each rank completed training in its own Linux namespace and attempts to read the other shards failed. Confidential deployment needs the separate-host gate above. Aggregate-only visibility requires a secure aggregation design with explicit collusion and participation assumptions. [NIST guidance on evaluating DP guarantees](https://csrc.nist.gov/pubs/sp/800/226/final)

## Run the examples

Install with Python 3.11 or 3.12. For GPU work, use a [CUDA-enabled PyTorch build](https://pytorch.org/get-started/locally/) compatible with the host's driver.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

### Three nodes on the research server CPU

This example runs the full ring protocol with a tiny Qwen configuration and generated data. Run tests, analysis and experiments on the RTX 3090 server. Use the local checkout for code changes.

```bash
smoke_dir="$(mktemp -d)"
port="${MASTER_PORT:-29500}"
# Use the loopback interface and a free port on the research server.
export GLOO_SOCKET_IFNAME=lo

CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -m torch.distributed.run \
  --nproc-per-node=3 --master-addr=127.0.0.1 --master-port="$port" \
  -m fedllm --task synthetic --mode ring --device cpu \
  --rounds 2 --local-steps 2 --batch-size 4 --max-epsilon 2 --delta 1e-5 \
  --local-timing --run-dir "$smoke_dir/run"
python -m fedllm.verify "$smoke_dir/run"

OMP_NUM_THREADS=1 python -m torch.distributed.run \
  --nproc-per-node=3 --master-addr=127.0.0.1 --master-port="$port" \
  tests/check_aggregation.py
python -m unittest discover -s tests -q
```

The ring smoke completes four private steps per node and should verify at ε ≈ 1.974 with the example's δ.

### Matched comparison with public Banking77 shards

Run preparation once on the public source. Choose three idle GPU UUIDs using `nvidia-smi -L` and set `CUDA_VISIBLE_DEVICES` to the comma-separated list. On the shared research server, exclude physical GPU 3. The first GPU run downloads the pinned model.

```bash
python -m fedllm.prepare --task banking77 --nodes 3 --seed 42 --partition-seed 42 \
  --alpha 0.5 --calibration-per-label 10 --validation-per-label 10 \
  --output runs/banking77-42
python -m fedllm.partition_audit runs/banking77-42 > runs/banking77-audit.json
python -m fedllm.public_head --data-dir runs/banking77-42 --output runs/banking77-head

recipe=(--task banking77 --data-dir runs/banking77-42 --public-head runs/banking77-head
        --partition-audit runs/banking77-audit.json
        --eval-split validation --eval-batch-size 32 --seed 42 --rounds 4
        --local-steps 3 --batch-size 128 --lr 0.0002 --clip 1
        --noise-multiplier 1.21240234375 --delta 1e-5 --max-epsilon 2 --local-timing)

for mode in local central ring; do
  python -m torch.distributed.run --standalone --nproc-per-node=3 \
    -m fedllm "${recipe[@]}" --mode "$mode" --run-dir "runs/banking77-$mode"
  python -m fedllm.verify "runs/banking77-$mode"
done

python -m fedllm.lora_evaluate --run-dir runs/banking77-local \
  --data-dir runs/banking77-42 --public-head runs/banking77-head \
  --partition-audit runs/banking77-audit.json --split validation
```

Use fresh output directories for another run. The multiplier above applies to the stated partition and schedule. Recalibrate it when changing shard sizes, batch size, or step count. Each run saves `node-N/metrics.json` and `node-N/adapter/`. The local evaluator returns individual scores and the original one-time factor-average baseline. Add `--effective-average` to also score an equal-weight mean of effective LoRA updates compressed to the original rank. The evaluator uses the public holdout and saved adapters.

New runs with `--partition-audit` save a digest of the complete audit in each site's report. Replay requires the matching audit, including the label counts used to estimate site scores. A single-site local run with `--client-id` uses that shard's histogram at replay. For older reports, the evaluator returns a null `training_partition_audit_sha256`. Their audit provenance must be checked against the original study records.

### Locked CLINC150 confirmation

From the research GPU environment, run the matched matrix against the prepared CLINC150 study directory. It must contain the pinned publisher JSON, the three audited partitions, the calibrated public head, and the earlier public-control checkpoints. The runner checks the experiment settings, recomputes privacy ledgers, and replays validation before it scores the test.

```bash
python -m fedllm.clinc_confirmation \
  --source /path/to/clinc150-study --output runs/clinc150-confirmation --parallel 2
```

The source directory contains `clinc150-source.json`, prepared `clinc150-42/`, `clinc150-43/` and `clinc150-44/` partitions, the calibrated head under `clinc-pilot/public-head/`, and recorded controls under `clinc-pilot/` and `clinc-privacy-curve/`. With the recorded pilot artifacts, the default matrix includes eight matching prior DP runs. Use `--fresh` to retrain all DP arms. Both variants reuse the public-control checkpoints. Check `protocol.json`, `validation-summary.json` and `test-summary.json` in the output directory.

### Three-site CLINC150 demonstration

From a pinned Git checkout on the RTX 3090 server, set `study` to the prepared CLINC150 study directory. The demonstration uses the public validation split and selects three idle cards. Use a fresh output directory for the new demonstration.

```bash
python -m fedllm.partition_audit "$study/clinc150-42" > audit-42.json
GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 python -m fedllm.midcheck \
    --data-dir "$study/clinc150-42" --partition-audit audit-42.json \
    --public-head "$study/clinc-pilot/public-head" --output runs/clinc150-demo \
    --run-id clinc150-p42-s42-ring
PYTHONPATH=. python tests/check_midcheck_failures.py --output runs/clinc150-fault-checks
```

The launcher writes `verified.json` after all three privacy ledgers, persistent journals and saved checkpoints pass verification. The report gives the checkpoint checksum, measurements and one public intent prediction. Each new release on the same records counts toward cumulative privacy loss. Use the existing journal for an enrolled scope.

For the larger-model screen, calibrate a separate public head with `fedllm.public_head --model Qwen/Qwen2.5-1.5B-Instruct` and pass the same model ID to `fedllm.midcheck`. Use `--mode one-time` for matched one-time runs. The head and replay check the pinned model revision.

### Generative routing with SFT and RL

A public adapter learns to write the intent name and end token from ten calibration examples per intent. Each site fixes the public A matrices and updates B. This lets one-time averaging recover the exact average of the effective LoRA updates. The baseline supervised loss (SFT) covers the answer tokens. [RLOO](https://arxiv.org/abs/2402.14740) samples four responses per prompt and rewards an exact answer. Each trajectory's baseline uses the other three responses to that prompt. The hybrid uses SFT for two rounds and RLOO for two. All arms clip the combined gradient of one prompt once and add one Gaussian vector per local step.

The 64-slot plan covers two tasks, two model sizes, three or six sites, matched-volume label skew, unequal volumes, tighter privacy, a reduced update space and a one-time communication control. Each run draws 4,608 training prompts. Matching prompt counts and privacy steps leaves compute costs different. The primary decoder is unrestricted greedy generation. Evaluate constrained greedy and four-beam decoding separately using the same public labels. Score the worst site under fixed reference weights and report native weights separately.

Run these commands from a pinned checkout on the research server. Set **BANK** and **CLINC** to the audited three-shard reference directories and **CLINC_SOURCE** to the publisher's [pinned CLINC file](https://github.com/clinc/oos-eval/blob/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json). The server needs cached model weights for both sizes. The launcher checks idle RTX 3090s by UUID, excludes physical GPU 3 and waits when capacity is unavailable. Each job gets its own device locks.

```bash
set -euo pipefail
umask 077
export HF_HUB_OFFLINE=1 GLOO_SOCKET_IFNAME=lo CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export FEDLLM_REVISION="$(git rev-parse HEAD)"
root="$(mktemp -d "$HOME/fedllm-routing.XXXXXXXX")"
echo "$root"
python -m fedllm.routing_data --source "$BANK" --task banking77 --output "$root/data/banking77" \
  --expected-audit 40217f4f7fb841c82550dc1d2d1dd0d7a4af1603e4f9b8a70027ae7fc7241c66
python -m fedllm.routing_data --source "$CLINC" --task clinc150 --output "$root/data/clinc150" \
  --expected-audit 13ac684f885fd50066a9b6558ea076a4e905641caa902c3a2a073614e46a04ec
for size in 0.5B 1.5B; do
  for task in banking77 clinc150; do
    name="$task-$size"
    options=(--task "$task" --model "Qwen/Qwen2.5-$size-Instruct" --reference "$root/data/$task/reference")
    python -m fedllm.idle_run fedllm.public_sft "${options[@]}" --output "$root/warm/$name"
    python -m fedllm.idle_run fedllm.routing_eval "${options[@]}" \
      --warm "$root/warm/$name" --output "$root/baseline/$name"
  done
done
inputs=(--data "$root/data" --warm "$root/warm")
python -m fedllm.routing_plan "${inputs[@]}" --output "$root/campaign"
python -m fedllm.routing_campaign "${inputs[@]}" --campaign "$root/campaign"
python -m fedllm.routing_postprocess --root "$root"
python -m fedllm.routing_audit --root "$root" --output "$root/privacy.json"
python -m fedllm.routing_analysis --root "$root" --output "$root/analysis" --with-beam --draws 4000
```

Use the same campaign directory to continue a run. The launcher rebuilds the plan and checks the saved evidence before skipping verified slots. Completed training can be replayed. Interrupted training retains its charges and blocks automatic resending. For a limited rehearsal add `--only banking77-sft-42 clinc150-sft-42` to the campaign command and `--partial` to both analysis commands. The complete plan remains precharged. To evaluate a different execution policy in a separately budgeted study, set `--rollout-prompts 32` **at planning time** for shared prompt prefill and larger generation batches. Gradient microbatches stay at four prompts. The original matrix uses the default execution policy.

The plan caps the sum of worst-site Rényi costs across its slots at an ε of 2 after conversion at δ = 10⁻⁵. Prior runs on overlapping records count separately toward any project-wide total. This simulation treats partition decisions, counts, calibration, validation and audit commitments as fixed public inputs. Clipping bounds a record's contribution. It provides no aggregate-only visibility or customer-level guarantee. The GPU random number generator and finite-precision implementation need review before confidential use.

**Offline demonstration.** Export a verified model after beam evaluation. Keep the source evidence internal. Transfer only the two regular files under `bundle/` and provide the expected manifest digest through a trusted channel. The receiving process also needs the pinned public backbone and tokenizer. A checksum detects accidental changes when its expected value is trusted. It supplies no sender authentication.

```bash
id=clinc150-sft-42
out="$root/demo/$id"
python -m fedllm.idle_run fedllm.routing_service export --root "$root" --run-id "$id" \
  --clinc-source "$CLINC_SOURCE" --output "$out"
digest="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["manifest_sha256"])' "$out/evidence.json")"
printf '%s\n' '{"text":"How can I change my PIN?"}' '{"text":""}' | \
  python -m fedllm.idle_run fedllm.routing_service predict \
    --bundle "$out/bundle" --manifest-sha256 "$digest"
```

The process returns a canonical intent or a review request. Version 3 of the bundle uses the single-request serving path to estimate the cutoff from half of validation and check coverage on the other half. Calibration can take several minutes. Batched BF16 predictions can differ on close calls. Recheck the exported bundle on the serving hardware using the full public request stream.

```bash
PYTHONPATH=.:tests python -m fedllm.idle_run check_service_replay \
  --root "$root" --export "$out" --clinc-source "$CLINC_SOURCE"
```

The separate `fedllm.routing_stress` and `fedllm.routing_repair` experiments use batched inference to assess transfer, corrupted requests and irrelevant traffic. The demonstration performs no financial operations.

After verifying the single-request SFT handoff, compare the geometric cutoff with the response log probability and the gap between the two highest scoring surviving beams. The diagnostic keeps the suggested intent fixed, checks small-model decisions against the exported service, and counts banking support cases sent to review. Run with `--size 1.5B` for a separate comparison on its verified SFT checkpoint. The outputs are aggregate counts. The service keeps its original cutoff.

```bash
python -m fedllm.idle_run fedllm.routing_review --root "$root" --task banking77 \
  --size 0.5B --clinc-source "$CLINC_SOURCE"
```

**Secure aggregation compatibility.** The [Flower SecAgg+](https://flower.ai/docs/framework/1.23/en/ref-api/flwr.server.workflow.SecAggPlusWorkflow.html) fixture tests a two-of-three threshold on generated vectors. After completing a one-time run and its postprocessing, the second check applies the same workflow to already released, journal-verified DP offsets and measures the effect of quantization on public predictions. Both checks simulate the participants in one process. The training ring still exchanges individually noised contributions.

```bash
PYTHONPATH=. python tests/check_secagg.py
PYTHONPATH=.:tests python -m fedllm.idle_run check_secagg_routing \
  --root "$root" --run-id banking77-once-42
```

**Numerical sensitivity.** For a verified 0.5B reference adapter, reproduce the entire raw prediction vector, then disable autocasting and promote the same rounded backbone to FP32 for inference. For one-time models also compare the stored average with a double-precision sum rounded once to FP32 and a single 20-bit Flower replay. Both inference paths receive identical adapter tensors. Use a new output location. The check uses only saved models and public validation.

```bash
PYTHONPATH=.:tests python -m fedllm.idle_run check_inference_stability \
  --root "$root" --task banking77 --run-id banking77-once-42 \
  --output "$root/stability/banking77-once-42"
```

**Data-free control.** The diagnostic below sets each data gradient to zero and simulates local AdamW updates and equal averaging with the plan's Gaussian noise. It reads public initialization and validation inputs, with no training records. Each block evaluates four independent simulated averages in BF16 and FP32. Blocks 0 through 3 cover 16 replicates per task and update space. The deterministic public seeds apply only to this data-free control.

```bash
PYTHONPATH=.:tests python -m fedllm.idle_run check_noise_control \
  --root "$root" --task banking77 --space full --block 0
```

**Collaboration across model sizes.** Following a verified one-time release and its local-model replay, compare three 0.5B sites with a public 1.5B shared model. The `routing_distill` runner checks each local adapter against its reservation. Each teaching packet contains a public round header and two intent IDs and a weight for each public prompt. All adaptation uses the ten-shot public calibration set with one deterministic typing perturbation, subject to overlap checks. The controls separate additional supervised training, a one-way larger teacher, substitution of public peers and two-way teaching from the released sites. Public validation measures both clean and corrupted requests. Each pass uses the same 16-prompt batches, three padded completions per prompt and trainable B matrices.

```bash
for task in banking77 clinc150; do
  for rep in 42 43 44; do
    python -m fedllm.idle_run fedllm.routing_distill --root "$root" \
      --task "$task" --repeat "$rep" --output "$root/teaching-results"
  done
done
python -m fedllm.distill_analysis --root "$root" --results "$root/teaching-results" \
  --draws 4000 --output "$root/teaching-summary.json"
```

This sequential one-process experiment models a shared teacher and three clients. It requires the plan, existing one-time states and receipts, their local replay summaries, public initialization, the reference audit and public calibration and validation files. Site training shards and test files can be absent. Its packet checks require a trusted reference. The receiver can see each sender's predictions. Keep messages, models and internal measurements on the research server. Use a fresh output directory for each full experiment.

The analysis checks saved inputs, weights, packets and public predictions, then compares paired releases and resamples validation rows within intent. Each release contributes one average over its three client models. The weakest site uses each model's own fixed reference label weights, with the minimum taken again in each resample. These are simulated site estimates on one shared holdout.

To separate one extra epoch of public supervision from the effect of simulated typing errors, compare the unchanged public start with two continuations. One uses the original prompts and the other swaps adjacent interior letters. Both start with the same weights and use the identical training order. Run once per task and model size.

```bash
PYTHONPATH=.:tests python -m fedllm.idle_run check_public_continuation \
  --root "$root" --task banking77 --size 1.5B --output "$root/public-continuation"
```

**Matched public schedule.** The optional diagnostic below puts the same ten public examples per intent at each worker. It matches the 0.5B ring's update count, batch size, AdamW resets, clipping and communication. For each public repeat, compare SFT and RLOO with just clipping or with the reference noise scale. Batches and random streams are paired across these conditions. Public pools are smaller, shared across workers and repeatedly sampled. These deterministic controls offer no privacy guarantee. Their seeds are for this public diagnostic only.

```bash
study="$(mktemp -d "$HOME/fedllm-public-check.XXXXXXXX")"
export PYTHONPATH="$PWD:$PWD/tests"
python -m check_public_schedule --stage-from "$root" --root "$study/inputs"
for task in banking77 clinc150; do
  for repeat in 42 43 44; do
    for objective in sft rloo; do
      for condition in clip noise; do
        python -m fedllm.idle_run --nodes 3 check_public_schedule --root "$study/inputs" \
          --output "$study/results" --task "$task" --repeat "$repeat" \
          --objective "$objective" --condition "$condition"
      done
    done
  done
done
```

The isolated copy accepts only the public plan, audited calibration and validation inputs and public adapters. The output directory stays separate. Do not substitute confidential examples or infer a privacy cost from this simulation.

### Rank comparison on CLINC150 validation

Pass the same prepared study directory and the rank-8 confirmation output directory. The pilot matches local DP, ring DP and public clipping-only ring across three seeds on partition 42. It checks both one-time baselines and writes the per-seed differences and replication decision to `summary.json`.

```bash
python -m fedllm.rank_study \
  --source /path/to/clinc150-study --reference runs/clinc150-confirmation \
  --output runs/clinc150-rank-pilot --parallel 2
```

For the classifier-only pilot, add `--head-only` and choose a fresh output directory. This keeps the pretrained backbone and initialized LoRA weights fixed. Each fresh study run checks its shard and validation checksums at load time, and checkpoint replay checks the frozen LoRA tensors. The classifier-only one-time baseline averages the three local heads directly.

For a paired efficiency screen, use `--head-only --one-time-only --partition 43` with a fresh output directory. It retrains both local arms sequentially, alternates their order across seeds, and scores only validation. The screen records a 0.50-point allowable loss for both macro-F1 and worst-site macro-F1 on every paired repeat. An independent holdout is required for confirmation. For the tensor transport reference, run the three-rank `fedllm.benchmark_transport` with `--sizes clinc150-head clinc150-rank8`.

### One site per host

On an approved test network, stage the same public files and calibrated head at all sites. Give each host only its assigned `node-N/` folder in the prepared dataset directory. Set the local GPU and routable Gloo network interface on each host, replacing the loopback setting used in the CPU demo. Define the same `recipe` array above using host-local input paths, then run the following with a different `SITE_RANK` of 0, 1, or 2 at each company. Set `RENDEZVOUS_HOST` to rank 0's address, reachable from all sites.

```bash
python -m torch.distributed.run --nnodes=3 --nproc-per-node=1 \
  --node-rank="$SITE_RANK" --master-addr="$RENDEZVOUS_HOST" --master-port=29500 \
  -m fedllm "${recipe[@]}" --mode ring --run-dir runs/site-ring
```

For the public simulation, collect the per-rank metric reports into one run directory to recompute the federation ledger. For a partner deployment, agree in advance which reports and artifacts may cross the site boundary. [PyTorch launcher documentation](https://docs.pytorch.org/docs/stable/elastic/run.html)

### Synthetic coordination and scheduling checks

Create `site-0/node-0.json`, `site-1/node-1.json` and `site-2/node-2.json` under `runs/site-fixtures/`. Each fixture contains `{"synthetic": true, "rank": N}` for its own rank `N`. The following commands run the three-rank Gloo probe on a local Linux test host and replay the two scheduling baselines.

```bash
CUDA_VISIBLE_DEVICES="" GLOO_SOCKET_IFNAME=lo \
  python -m torch.distributed.run --standalone --nproc-per-node=3 \
  -m fedllm.site_preflight --site-root runs/site-fixtures \
  --run-id local-synthetic --output runs/site-preflight
python -m fedllm.schedule_replay --output runs/schedule-baselines/synthetic.json
```

The probe checks the fixture layout, direct mean, and scripted abort and duplicate handling. Its exposure ledger uses synthetic updates under a fixed example privacy mechanism. The scheduler reports job completion and capacity use on synthetic three-site traces. Cross-host authentication, filesystem permissions, and measured scheduling traces are separate deployment checks.

After the generative campaign, replay the measured local training times, adapter file sizes and sent tensor payloads under synthetic per-site quota calendars. The joint policy ranks work by the number of spare future windows estimated to fit its remaining rounds. Every policy enforces all observed compute, checkpoint write and network limits. Ablations hide one resource from the forecast at a time. An independent trace verifier checks round order, releases, completion and capacity. A small-instance offline reference bounds achievable completions with perfect knowledge. The 100-job scaling check duplicates profiles across 24 simulated sites.

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tests/check_capacity.py \
  --root "$root" --output "$root/capacity"
```

This is a CPU simulation. It launches no training or transfers. File size estimates checkpoint write demand. The simulator has no live authority over devices, releases, workloads or network capacity.

For a second replay with fresh synthetic calendars, add `--lookahead` and choose a new output directory. This compares the rankings with a planner for up to four jobs and eight windows of four rounds per job. It maximizes expected completions under the announced calendar, then favors shorter turnaround and fewer partial rounds. It replans against the observed limits at each window. For larger queues the planner uses the earlier ranking rule.

### Persistent accounting on the training send path

The optional release journal reserves each site's contributing DP steps before a round tensor can enter aggregation. Every rank must reserve successfully before any rank enters the round's tensor exchange. Each site uses a persistent directory for its fixed shard, mechanism and cumulative cap. The first launch enrolls the journal. Further runs reuse it with a new run ID and omit the enrollment flag. Repeat run IDs and automatic retransmissions are disabled. Reservations remain charged after an interrupted round, including cases where delivery remains uncertain.

```bash
CUDA_VISIBLE_DEVICES="" GLOO_SOCKET_IFNAME=lo \
  python -m torch.distributed.run --standalone --nproc-per-node=3 -m fedllm \
  --task synthetic --device cpu --mode ring --rounds 1 --local-steps 1 --batch-size 4 \
  --release-journal runs/release-journal --init-release-journal \
  --release-run-id synthetic-01 --release-max-epsilon 2 --run-dir runs/release-test
python -m fedllm.release_journal runs/release-journal/node-0.sqlite3
```

The supported accounting scope is a fixed record-level DP mechanism and one locally managed journal for each protected shard and site. The journal pins the accountant version. The optional per-run `--max-epsilon` gate is separate from the cumulative journal cap. A public benchmark run also requires `--partition-audit`. Preserve each enrolled journal across restarts. On synthetic three-rank tests, process exits after reservation and after exchange retained their charges. One site's depleted budget prevented the entire exchange. Cross-host identity, authenticated transport, all-site checkpoint agreement, and auditing of other releases are part of the separate deployment acceptance work.

### Journaled one-time release

Use `--mode one-time` with a release journal, run ID, cumulative cap and run directory. Each site completes the same local optimizer schedule as independent training. Before the first model tensor leaves a site, it reserves all contributing steps. Rank 0 returns the mean classifier, the mean B plus classifier for `--freeze-lora-a`, or the rank-compressed effective LoRA mean for the full adapter. All sites compare the complete adapter digest, save and reload the tensors locally, then confirm the digest before reporting completion. The Gloo coordinator receives individual record-DP updates. This mode reports tensor payload and the time through verification of the saved checkpoint.

```bash
case_dir="$(mktemp -d)"
GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 python -m torch.distributed.run --standalone --nproc-per-node=3 \
  -m fedllm --task synthetic --device cpu --mode one-time --freeze-lora-a \
  --rounds 2 --local-steps 1 --batch-size 4 --max-epsilon 2 --release-max-epsilon 2 \
  --release-run-id smoke --release-journal "$case_dir/journals" --init-release-journal --run-dir "$case_dir/run"
python -m fedllm.verify "$case_dir/run"
python -m fedllm.release_journal "$case_dir/journals/node-0.sqlite3"
```

Use the installed project for the three-rank reference test and the separate Flower SecAgg+ probe. The latter exercises Flower's masks, quantization and dropout handling on generated vectors in a single process. Its reconstruction threshold is two of three. A deployment requiring all three contributors needs a separate participation rule. [Flower SecAgg+](https://flower.ai/docs/framework/1.23/en/ref-api/flwr.server.workflow.SecAggPlusWorkflow.html)

```bash
GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 python -m torch.distributed.run --standalone --nproc-per-node=3 tests/check_one_time.py
python tests/check_secagg.py
python -m fedllm.fixed_a_study --data /path/to/clinc150-43 --audit /path/to/audit-43.json \
  --head /path/to/public-head --output runs/fixed-a
```

### Public company benchmark

Use the April–July 2024 ZIP from the CFPB narratives archive. The current search API provides structured fields. Run the full offline audit before staging each site's data. For development, each site needs only its own train and validation files, the public files and the audit. The development runner and interval replay operate on the published benchmark. The former selects idle RTX 3090s and excludes physical GPU 3. For the interval replay, set `CUDA_VISIBLE_DEVICES` to one verified idle GPU. [CFPB release notes](https://cfpb.github.io/api/ccdb/release-notes.html)

```bash
python -m fedllm.cfpb --archive /path/to/CCDB_Export_6_April_2024_through_July_2024.zip --output runs/cfpb
python -m fedllm.partition_audit runs/cfpb
python -m fedllm.cfpb_development --data runs/cfpb --output runs/cfpb-dev
python -m fedllm.cfpb_development --data runs/cfpb --output runs/cfpb-dev --paired-local
python -m fedllm.cfpb_uncertainty --data runs/cfpb --study runs/cfpb-dev
```

To reproduce the context study on a fresh copy of the public benchmark, first complete the two original development stages above. The next two commands charge the same journals for their fifth and sixth releases. For an already completed study, run the evaluation command directly. The evaluator selects an idle GPU and verifies its physical UUID in the scoring process. Add `--timing-only` and choose a different output file to measure inference on pretokenized June complaints.

```bash
python -m fedllm.cfpb_context_train --data runs/cfpb --study runs/cfpb-dev --output runs/cfpb-context --seed 42
python -m fedllm.cfpb_context_train --data runs/cfpb --study runs/cfpb-dev --output runs/cfpb-context --seed 43
python -m fedllm.cfpb_context --data runs/cfpb --study runs/cfpb-dev \
  --context runs/cfpb-context --output runs/cfpb-context/june.json
```

### Independent company cohort and scoring protocol

**Data use.** The CFPB invites analysis of its published complaint data. Consumers supplied the narratives, and the Bureau's archive announcement describes their public-domain status specifically for FOIA disclosure. Its website notice also recognizes possible third-party copyright. The proposed independent study uses frozen classifiers and reports aggregate product-classification metrics. Project-specific full-text use and any later redistribution or commercial training require separate consideration. The CLINC150 benchmark used elsewhere in this project is distributed by Larson et al. under CC BY 3.0. [CFPB database](https://www.consumerfinance.gov/data-research/consumer-complaints/) · [Archive announcement](https://www.consumerfinance.gov/about-us/newsroom/the-cfpb-to-cease-discretionary-publication-of-complaint-narratives-and-visualizations/) · [CFPB legal notices](https://www.consumerfinance.gov/privacy/website-privacy-policy/) · [CLINC150 paper](https://aclanthology.org/D19-1131/) · [CLINC150 license at the pinned revision](https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/LICENSE)

The blinded inventory covers August 1, 2024 through July 31, 2026, the 24 complete months available after the July 2024 holdout. It uses the same three companies, exact product labels, narrative requirement and chronological deduplication by complaint ID or normalized template. The six April–June development splits reproduced their original checksums. Across 14 subsequent publisher archives, 81,454 structured records matched the companies and products. Of these, 39,013 had a narrative and 38,905 remained after deduplication. The July 2024 holdout remains sealed. [CFPB narrative archives](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/)

| Company | Checking or savings | Credit card | Mortgage | Total | Days with eligible cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bank of America | 6,891 | 4,235 | 454 | 11,580 | 694 |
| JPMorgan Chase | 8,815 | 5,803 | 513 | 15,131 | 687 |
| Wells Fargo | 8,301 | 2,696 | 1,197 | 12,194 | 696 |

There were 730 calendar days and 672 days with cases from every company. All three companies exceeded the planning count of 385 mortgage cases. JPMorgan had 772 matching structured records and zero public narratives from July 16–31, 2026. Keep the entire window for the primary analysis and repeat it through June 2026 as a coverage sensitivity check. The estimand is performance on published narratives for these three companies. [CFPB publication and coverage notes](https://www.consumerfinance.gov/data-research/consumer-complaints/)

The primary comparison is the released classifier-only head minus the released rank-8 adapter, both trained and scored at 256 tokens. Require the lower 95% paired confidence bounds to exceed −0.50 macro-F1 points for pooled and worst-company utility at **both** fixed seeds, 42 and 43. Use the same calendar-block draws for all arms and companies, recomputing the worst company in each draw. The primary block length is seven days, with 14- and 28-day sensitivities. The June-based planning estimate is 501 comparable days for two endpoints within a seed and 619 days for a conservative 80% joint-power target across all four seed–endpoint checks. Actual precision depends on temporal dependence in model errors. As a secondary comparison, score the same classifier-only weights at 512 and at 256. Report mortgage recall by company and the matched public-head baseline.

The frozen cohort digest is `30a50dd46717188243440575d7e9b9d8e06b24c5d54be53d89b1696d69a37386`. A separate SQLite pass reproduced all 6,570 daily company–product counts and the digest. The full local scoring protocol has SHA-256 `f045b66f7874606f81abb5a0ca2c7163e6a7b4231bbad9d8a5b7e5380bb6dbc3`. The commands below reproduce the inventory locally using the April–July 2024 reference ZIP and publisher ZIPs 7 through 20 with their original filenames. The inventory applies the historical cutoff by receipt date, verifies archive hashes and writes aggregate counts. The independent model scores are pending.

```bash
python -m fedllm.cfpb_inventory --reference-archive /path/to/CCDB_Export_6_April_2024_through_July_2024.zip \
  --archives /path/to/publisher-zips --output company-inventory.json
PYTHONPATH=. python tests/check_cfpb_inventory.py --reference-archive /path/to/CCDB_Export_6_April_2024_through_July_2024.zip \
  --archives /path/to/publisher-zips --report company-inventory.json --monthly-csv monthly-company-products.csv
```

## Next research milestones

1. **Run the frozen independent evaluation.** Verify the model release receipts and the ordered cohort digest before scoring. Report all four primary bounds, per-company mortgage recall, and time-window sensitivities. The existing independent local models have June summary scores only. A claim about the benefit of federation over local training on these later cases needs site-retained local checkpoints.
2. **Rehearse on three approved hosts.** Verify site permissions, authenticated transport, journal reconciliation and checkpoint recovery on public or synthetic data. Measure wire bytes and round latency, then use them to calibrate scheduling traces.

In the local research workspace, `docs/progress.md` records the validation matrix and decision criteria. `docs/project-delivery-roadmap.md` tracks the four work packages.
