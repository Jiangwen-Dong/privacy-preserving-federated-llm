# Three-hour private residual head study

On the official Banking77 test, a 154-parameter residual on frozen Qwen2.5 features reached **0.5802 macro-F1 with ring DP**, compared with **0.5725 for independent local DP** and **0.5799 for centralized DP FedAvg**, at the same maximum ε = 1.990 and δ = 10⁻⁵ per run. Ring led local in all three repetitions. The measured ring–central gap was 0.0003.

## Progress at the start

The three-client Qwen2.5 and Banking77 prototype has passed site isolation, DP ledger, and aggregation checks. Training LoRA from an uncalibrated head stayed near chance under DP. A shared head fitted on 770 disjoint public calibration records reached 0.5562 macro-F1 on the official test. At ε = 1.877 and δ = 10⁻⁵ per run, warm-start local DP reached mean 0.5640 and ring DP reached 0.5621 across three seeds. The public ring control reached 0.6574. Private adaptation added a small amount of utility, and the matched test supplied no evidence of a federation gain. Details appear in the [DP utility study](dp-utility-plan.md).

## Research question

Can a private residual classifier on frozen Qwen features yield a larger adaptation gain and a measurable benefit from collaboration at ε ≤ 2? The public head supplies starting logits. Each client learns a zero-initialized linear residual on representations computed from its own rows. Mathematical per-record gradient clipping allows a full batch update without a transformer backward pass for each record. Compare full normalized features with 128 principal components fitted exclusively on the public calibration set. This is a head adaptation diagnostic for the federated LLM project. The previous LoRA results provide context. [Public features for private learning](https://arxiv.org/abs/2011.11660)

## Schedule and decisions

| Elapsed time | Work and evidence |
| --- | --- |
| 0–35 min | Audit the previous metrics. Implement disjoint feature caching and the exact clipped residual update. Check it against autograd and run a three-client smoke. |
| 35–100 min | Use validation to screen full and PCA-128 features, batches 128 and 512, and learning rates 0.003 and 0.015. Recalibrate for ε ≤ 2 at δ = 10⁻⁵. Run the ring for each screening recipe and a public clipped control to establish whether the residual can learn. |
| 100–150 min | Lock the highest macro-F1 validation recipe. Compare local, centralized, and ring DP at matched per-client steps and budget over three independent repetitions indexed 42, 43, and 44. Score saved checkpoints once on the official test if the mean ring validation gain over the public head reaches 0.01. |
| 150–180 min | Verify ledgers, peer agreement, payload bytes and timing. Record paired differences and reproducibility settings. Publish the implementation and report in the private repository. |

The official-test gate is an engineering threshold. A collaboration claim requires a positive ring-minus-local mean and consistent paired gains. Use the fixed disjoint shards of 2,921 / 3,044 / 2,487 records and the 770-example validation set from the public warm-start study. Use 10 rounds of 10 steps and clip norm 0.5 for screening. Reuse the existing fixed-size, without-replacement accountant and check its worst-client bound before every run. Each Gaussian-protected update is the only client-data-dependent payload. The public projection and public logits carry no additional privacy cost for the simulated training records. [Subsampled Rényi DP accounting](https://proceedings.mlr.press/v89/wang19b.html)

Use the existing isolated SSH environment. Feature extraction can use idle RTX 3090s selected by UUID with physical card 3 excluded. Use one CPU thread per rank for the cached-head matrix. Keep simulated client features and row-level labels in their own cache directories. The benchmark assumes the same record adjacency and research threat model as the LoRA prototype.

## Structured follow-up

The first validation matrix selected PCA-128 with batch 512 and learning rate 0.015. Its three ring repeats averaged 0.5348 macro-F1, a gain of 0.0031 over the frozen starting point. The official-test gate calls for a gain of 0.01. The clipped public control reached 0.5939, supporting further tests of the private adaptation recipe.

The follow-up compares two 154-parameter residuals on validation. For each class, learn a bias and a coefficient multiplying a bounded score. One version uses the starting logit passed through tanh after division by 4. The second uses cosine similarity to that class's prototype, computed solely from its public calibration examples. Both keep the starting classifier fixed. Screen learning rates 0.015 and 0.05 with batch 512 and 100 steps at ε ≤ 2, then apply the same matched comparison and test gate. The hypothesis is that a class-specific correction can preserve useful directions while reducing the number of noisy parameters.

For robustness, lock the selected structured recipe and repeat local and ring on validation at ε caps 1 and 4 with the original shards. Then repeat both at ε ≤ 2 on a stronger public Dirichlet split with α = 0.1. Keep the public calibration and validation examples fixed, and recalculate the multiplier from the smallest new shard for each cap. Use three independent repetitions per comparison. The robustness results use validation only.

## Validation and locked test

The cached frozen head scored 0.5317 macro-F1 on validation. The following confirmation means use three repetitions per DP arm. Both recipes use batch 512, 10 rounds with 10 optimizer steps per round, clip norm 0.5, and noise multiplier 9.19165039. Every private repetition starts with zero residual weights and fresh sampling and Gaussian noise.

| Residual view | Parameters | Learning rate | Local DP | Central DP | Ring DP | Clipped public ring, one run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PCA-128 dense | 9,856 | 0.015 | 0.5350 | 0.5336 | 0.5348 | 0.5939 |
| Class-specific logit | 154 | 0.05 | 0.5597 | 0.5622 | 0.5632 | 0.5996 |

At learning rates 0.015 and 0.05, the four structured screens scored 0.5426 and 0.5604 for the logit residual and 0.5408 and 0.5520 for the prototype residual. The logit residual advanced with a mean ring validation gain of 0.0315. The dense recipe stopped at validation. The two selected recipes differ in representation and learning rate as well as parameter count.

The official test uses 3,080 examples. The local score averages three independent client models per repetition. Central and ring each use one representative checkpoint after all three peers' weights agree. Standard deviations are across repetitions.

| Setup | Accuracy | Macro-F1 | Maximum ε |
| --- | ---: | ---: | ---: |
| Frozen public head | 55.42% | 0.5562 | — |
| Local DP | 57.51% | 0.5725 ± 0.0013 | 1.990 |
| Central DP FedAvg | 58.37% | 0.5799 ± 0.0019 | 1.990 |
| Ring DP | 58.30% | 0.5802 ± 0.0025 | 1.990 |
| Clipped public ring, one run | 59.09% | 0.5907 | — |

| Repetition | Local DP | Central DP FedAvg | Ring DP | Ring − local |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 0.5731 | 0.5821 | 0.5800 | +0.0068 |
| 43 | 0.5710 | 0.5786 | 0.5777 | +0.0068 |
| 44 | 0.5733 | 0.5789 | 0.5828 | +0.0095 |

The ring gained 0.0239 macro-F1 over the public starting point and 0.0077 over independent local adaptation. A 2,000-resample bootstrap stratified by intent, using the same resampled test rows for every model, gave a 95% interval of [0.0036, 0.0118] for ring − local. Resampling runs within each arm as well as test rows gave [0.0024, 0.0128] for ring − local and [−0.0046, 0.0050] for ring − central. With only three runs per arm, these intervals describe this benchmark. The evidence supports a collaboration gain over local adaptation for this recipe, with similar centralized and ring utility.

## Robustness on validation

At α = 0.1 the shards contained 2,801 / 2,816 / 2,835 records and covered 45 / 43 / 68 of the 77 intents. At α = 0.5 the original shards covered 72 / 73 / 77 intents. The public calibration, validation, and test files matched byte for byte across the two preparations.

| Dirichlet α | Verified ε | Noise multiplier | Local macro-F1 | Ring macro-F1 | Mean ring − local | Ring wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 0.995 | 17.31616211 | 0.5476 ± 0.0026 | 0.5501 ± 0.0025 | +0.0024 | 2 / 3 |
| 0.5 | 1.990 | 9.19165039 | 0.5597 ± 0.0031 | 0.5632 ± 0.0024 | +0.0035 | 3 / 3 |
| 0.5 | 3.980 | 4.96499634 | 0.5661 ± 0.0029 | 0.5685 ± 0.0048 | +0.0024 | 1 / 3 |
| 0.1 | 1.990 | 8.17120361 | 0.5577 ± 0.0033 | 0.5618 ± 0.0039 | +0.0040 | 2 / 3 |

Mean validation utility improved at the looser privacy budgets on the original split. Ring's mean advantage was positive across all four conditions, with some repetitions favoring local training in each additional condition.

## Privacy and systems verification

The verifier independently recomputed all 48 DP ledgers from saved metadata, without opening client data. The largest final weight difference between peers across the aggregation runs was 2.39 × 10⁻⁷. Three separate directory views, each containing just one client's cache and the public inputs, completed a ring smoke run with matching benchmark fingerprints. All 16 unit tests passed, including exact clipping against per-record autograd and frozen feature alignment with Qwen's classifier. Separate three-rank checks compared both aggregation methods with the direct mean. The original LoRA synthetic entry point also completed and passed ledger verification.

The DP bound is per run and covers replacing one record in one fixed, disjoint shard. The same simulated records appear in multiple runs. Releasing multiple runs on a confidential cohort would require composition across those releases. Cached features and labels are client data. The loader isolation check establishes file dependencies in the simulation. Production isolation, authenticated multi-host transport, noise implementation, and timing side channels remain separate deployment work.

Once features were cached, the median slowest-rank time was 1.54 s for local, 1.58 s for central, and 1.57 s for ring over 100 updates. On the 3090s, the original client caches took 3.6–4.3 s per shard after model load, and the public calibration and validation cache took 2.7 s including the PCA fit. Cache timing and training timing exclude process launch. Feature extraction used idle GPUs 1, 2, and 7. The training matrix ran on CPU with one thread per rank.

The transport benchmark used three Gloo TCP ranks on the same server, synthetic FP32 vectors, eight warmups, and 60 timed repeats per size. Latency measures the slowest rank per round. Bytes count update tensors sent across all ranks per round.

| FP32 update | Central median / p95 ms | Ring median / p95 ms | Central bytes | Ring bytes |
| --- | ---: | ---: | ---: | ---: |
| Logit residual, 154 parameters | 0.233 / 0.360 | 0.269 / 0.438 | 2,464 | 3,696 |
| PCA-128, 9,856 parameters | 0.286 / 0.300 | 0.289 / 0.368 | 157,696 | 236,544 |
| Dense head, 68,992 parameters | 0.681 / 0.720 | 0.640 / 0.820 | 1,103,872 | 1,655,808 |
| Prior LoRA shape, 609,664 parameters | 6.950 / 10.270 | 8.972 / 12.235 | 9,754,624 | 14,631,936 |

The ring's 36,960 bytes over the matched ten-round study are 64× smaller than with PCA-128. Ring sends 1.5× the aggregate update bytes of central FedAvg in this three-peer topology and avoids a designated aggregator. These timings cover single-host transport on this machine. The utility findings concern frozen-backbone classifier adaptation on one task. The previous private LoRA study used a different update schedule and privacy budget.

## Reproduction

Use the pinned Qwen2.5-0.5B-Instruct and Banking77 revisions and the preparation and public-head commands in the [public calibration experiment](dp-utility-plan.md#public-calibration-experiment). On the shared GPU server, assign each extraction process an idle device by UUID with physical card 3 excluded. The four preparation commands can run concurrently, with separate UUIDs for each simultaneous process. Compute public prototypes after the public basis is saved.

The study environment used PyTorch 2.8.0+cu128, Transformers 4.57.6, PEFT 0.19.1, Flower 1.23.0, Flower Datasets 0.6.0, and dp-accounting 0.6.0. DP repetitions draw fresh randomness, so reproduced scores vary.

```bash
args=(--data-dir runs/banking77-calibration --public-head runs/calibrated-head
      --output runs/residual-features)
python -m fedllm.head_features "${args[@]}" --part public
for client in 0 1 2; do
  python -m fedllm.head_features "${args[@]}" --part client --client-id "$client"
done
python -m fedllm.head_features "${args[@]}" --part prototypes

python -m fedllm.residual_study --cache-dir runs/residual-features --run-dir runs/dense-residual
study=(--cache-dir runs/residual-features --run-dir runs/logit-residual)
python -m fedllm.residual_study "${study[@]}" --structured

# Extract the official test after validation.json records official_test_allowed.
python -m fedllm.head_features "${args[@]}" --part test
python -m fedllm.residual_study "${study[@]}" --stage test
python -m fedllm.residual_study "${study[@]}" --stage uncertainty
python -m fedllm.verify runs/logit-residual/matched-ring-42

CUDA_VISIBLE_DEVICES="" torchrun --standalone --nproc-per-node=3 \
  -m fedllm.benchmark_transport --output runs/residual-transport.json
```

For α = 0.1, rerun preparation with `--alpha 0.1` and a fresh directory. Cache the public and client features from that directory using the same calibrated head. To repeat a robustness comparison, set `cache`, `cap`, and `sigma` to the corresponding cache path, ε cap (1, 2, or 4), and multiplier above, and use a fresh `run` prefix.

```bash
for mode in local ring; do
  for repeat in 42 43 44; do
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=3 \
      -m fedllm.residual_head --cache-dir "$cache" --mode "$mode" \
      --run-dir "${run}-${mode}-${repeat}" --feature-view logit-diagonal \
      --rounds 10 --local-steps 10 --batch-size 512 --lr 0.05 --clip 0.5 \
      --max-epsilon "$cap" --noise-multiplier "$sigma" --seed "$repeat"
    python -m fedllm.verify "${run}-${mode}-${repeat}"
  done
done
```

The server study directory `~/fedllm-verify.hzMY4x5S/residual.RBXe0cnu` holds the two validation matrices under `runs/` and `structured-runs/`, the structured official test and uncertainty summaries, the robustness results, and `transport.json`.
