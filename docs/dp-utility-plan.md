# Private federated LoRA utility study

The Qwen2.5-0.5B-Instruct pilot on Banking77 reached 49.22% accuracy with public-data ring training. The three private-training arms stayed near the 1.30% chance accuracy at a verified maximum ε of 1.368. The study keeps the checkpoint, dataset revision, LoRA configuration, and aggregation protocol fixed while testing whether the clipping and noise schedule can recover useful task performance.

## Data and experimental controls

Prepare Banking77 using the existing seed 42 and Dirichlet α of 0.5. From the cleaned public training examples, reserve 10 per intent using Python `random.Random(42)`. Visit labels in ascending order and sample from the sorted normalized text keys for each label. Remove these examples from the already assigned shards. The expected counts are 770 validation examples, 3,175 / 3,334 / 2,713 training examples, and 3,080 official test examples. Select recipes on the public validation split and reserve the official test split for the locked comparison.

Each training process opens its own shard and the selected public evaluation file. A single-process run can select an existing shard. Clipping-only training averages per-record clipped gradients on public data and has no DP budget. Only the Gaussian-noise arms use the privacy verifier. Keep AdamW reset at the round boundary and use fresh randomness for each DP run.

## Step 1 Diagnose clipping on one GPU

Use client 2, model seed 42, four rounds of 12 steps, batch size 32, learning rate 0.001, clip norm 1, and the 770-example validation set. Run ordinary LoRA, clipping-only LoRA, and DP LoRA with noise multiplier 1 and an ε cap of 2.

If the clipping-only macro-F1 retains at least 80% of the ordinary LoRA score, use norm 1. Otherwise run clipping-only controls at norms 0.1 and 10 and select the smallest tested norm that reaches 80%. If none reaches it, record clipping as the blocker and conclude this sweep.

## Step 2 Screen at a fixed gradient budget

Use the same client, seed, selected clip norm, and four rounds. Each recipe processes 3,072 record-gradient evaluations. Run all three learning-rate and batch-size combinations at ε ≤ 2. Choose the highest validation macro-F1, then the lower learning rate and smaller batch if tied. The two batch sizes give different optimizer step counts. The comparison holds the number of record-gradient evaluations fixed. [Private language-model fine-tuning experiments](https://arxiv.org/html/2110.05679)

| Batch size | Steps per round | Learning rates | Noise multiplier for ε ≤ 2 | Noise multiplier for ε ≤ 4 |
| ---: | ---: | --- | ---: | ---: |
| 32 | 24 | 0.001 | 0.913 | 0.697 |
| 128 | 6 | 0.001, 0.003 | 1.362 | 0.922 |

At δ = 10⁻⁵, `dp-accounting` 0.6.0 gives worst-client ε values of 1.99030 and 1.99859 at the lower caps, and 3.98195 and 3.98014 at the higher caps. Recompute against the prepared shard sizes, enforce the cap before training, and verify each saved DP report.

## Step 3 Confirm on three GPUs

Run the winning recipe with all three client shards using ring aggregation on validation data at ε ≤ 2. If macro-F1 is below the provisional research target of 0.25, retry the same recipe once at ε ≤ 4. If both runs miss, report both outcomes and plan a shared intent head initialized on a disjoint public calibration split.

If the ring clears the target, lock the recipe, evaluate on the official test split, and run local DP LoRA, centralized DP FedAvg, ring DP LoRA, and the public non-DP ring control at initialization seeds 42, 43, and 44. Report macro-F1 and accuracy, paired differences at each seed, local-model scores, verified per-client and maximum ε, payload bytes, round time, and peak training allocation.

## Execution and verification

Use one idle RTX 3090 for each screening trial. Run the independent recipes concurrently on as many as three idle cards. In a federated trial, all three clients train their own copy of Qwen at the same time and then exchange adapter updates. Check occupancy before each launch on the shared server, exclude physical card 3, and bind ranks by UUID. Write results to a fresh run directory. Unit checks cover deterministic and disjoint splits, single-client loading, clipping-only gradients and verifier rejection, and the ε cap. Run the existing ring and FedAvg checks against a direct mean.

From the project environment with CUDA PyTorch and the pinned accountant:

```bash
python -m fedllm.prepare --nodes 3 --seed 42 --alpha 0.5 \
  --validation-per-label 10 --output runs/banking77-validation
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m fedllm.utility_study --data-dir runs/banking77-validation \
  --run-dir runs/dp-utility-study
```

The study writes each trial's logs and node reports to the run directory. Its `study.json` records completed trials, the selected recipe, and the outcome of the decision gates.

The privacy claim covers a changed record within one fixed, disjoint client shard. The accountant composes repeated steps within a client and reports the maximum at the common δ across clients. Confidential-data deployment requires a separate review of noise generation, side channels, authenticated transport, and privacy spending across releases and retries.

## Validation results

All scores below use the 770-example public validation split. The diagnostic uses 1,536 examples processed per training arm, and the screening trials use 3,072. The two batch-128 trials ran concurrently on separate 3090s.

| Trial | Validation accuracy | Validation macro-F1 | Verified ε at δ = 10⁻⁵ |
| --- | ---: | ---: | ---: |
| Ordinary LoRA diagnostic | 38.44% | 0.2940 | — |
| Clipping-only diagnostic | 38.57% | 0.3011 | — |
| Clipping and Gaussian noise diagnostic | 1.69% | 0.0093 | 1.409 |
| Batch 32, learning rate 0.001 | 1.95% | 0.0082 | 1.990 |
| Batch 128, learning rate 0.001 | 1.30% | 0.0077 | 1.999 |
| Batch 128, learning rate 0.003 | 0.78% | 0.0022 | 1.999 |
| Three-client ring, ε cap 2 | 0.91% | 0.0074 | 1.990 |
| Three-client ring, ε cap 4 | 1.43% | 0.0124 | 3.982 |

Clipping at norm 1 retained the ordinary LoRA score in this diagnostic. The batch-32 recipe with learning rate 0.001 advanced to ring validation because it had the highest macro-F1 among the screening trials. Both ring runs missed the 0.25 gate. The study ended after eight validation trials, with the official test reserved for a recipe that clears the gate.

## Public calibration experiment

After constructing the validation split with seed 42, reserve 10 more examples per intent from the remaining public source with seed 43. Remove these 770 calibration examples from the simulated client shards. The validation and test files match the earlier study byte for byte. The resulting shard sizes are 2,921 / 3,044 / 2,487.

Train a common intent head for 15 epochs with batch size 32 and learning rate 0.003. Keep the Qwen backbone and LoRA adapters frozen. The calibration program opens only the public calibration and validation files. Training ranks check the saved head's checksum, model revision, calibration split, and label order before using it.

Compare the calibrated starting score with a public ring control, local DP, and ring DP. Each client uses four rounds of three steps, batch size 128, learning rate 0.0002, clip norm 1, and initialization seed 42. For DP, use noise multiplier 1.25, giving maximum ε = 1.877 at δ = 10⁻⁵. If the ring improves macro-F1 by less than 0.01 over calibration alone, repeat both DP modes with the public head fixed and train only the LoRA adapters. Evaluate each arm on the 770 public validation examples.

Repeat the matched DP modes with initialization seeds 43 and 44 when the initial ring run reaches the 0.01 improvement target. Use the same public head, fresh DP sampling and noise, and the same client schedules. Evaluate the locked checkpoints on the official test split only if all three ring validation gains are positive and their mean gain over calibration is at least 0.01 macro-F1.

```bash
python -m fedllm.prepare --nodes 3 --seed 42 --alpha 0.5 \
  --validation-per-label 10 --calibration-per-label 10 \
  --output runs/banking77-calibration
python -m fedllm.public_head --data-dir runs/banking77-calibration \
  --output runs/calibrated-head

adapt=(--data-dir runs/banking77-calibration --public-head runs/calibrated-head \
       --rounds 4 --local-steps 3 --batch-size 128 --eval-batch-size 32 \
       --lr 0.0002 --clip 1 --seed 42 --eval-split validation)
torchrun --standalone --nproc-per-node=3 -m fedllm "${adapt[@]}" \
  --mode ring --no-dp --run-dir runs/warm-ring-public
for mode in local ring; do
  torchrun --standalone --nproc-per-node=3 -m fedllm "${adapt[@]}" \
    --mode "$mode" --noise-multiplier 1.25 --delta 0.00001 --max-epsilon 2 \
    --run-dir "runs/warm-${mode}-dp"
  python -m fedllm.verify "runs/warm-${mode}-dp"
done
```

Assign one idle GPU by UUID for calibration and three for each adaptation run. On the shared RTX 3090 server, exclude physical card 3. Use `--freeze-intent-head` and separate run directories for the adapter-only comparison.

### Results

Public calibration raised validation macro-F1 from 0.0008 to 0.5311. The first DP ring run cleared the 0.01 improvement gate with the calibrated head trainable. The three ring gains on validation were 0.0131, 0.0167, and 0.0149. After those runs cleared the gate, scoring on the official 3,080 examples used the saved checkpoints with exact PEFT tensor reload checks. The reported ring score uses one peer's checkpoint after checking peer agreement. The local score averages the three independently trained clients.

| Setup | Validation macro-F1 | Official test macro-F1 | Verified ε per run at δ = 10⁻⁵ |
| --- | ---: | ---: | ---: |
| Public calibration alone | 0.5311 | 0.5562 | — |
| Public ring adaptation, seed 42 | 0.6622 | 0.6574 | — |
| Local DP adaptation, mean of three seeds | 0.5452 | 0.5640 | 1.877 |
| Ring DP adaptation, mean of three seeds | 0.5460 | 0.5621 | 1.877 |

| Initialization seed | Local DP test macro-F1 | Ring DP test macro-F1 |
| ---: | ---: | ---: |
| 42 | 0.5640 | 0.5641 |
| 43 | 0.5645 | 0.5616 |
| 44 | 0.5634 | 0.5607 |

All six DP runs improved on the calibrated head in the official test. The mean gains were 0.0077 for local DP and 0.0059 for ring DP. Local DP led ring DP by 0.0019 on mean test macro-F1 at the same budget, leaving a benefit from federation unproven in this setting. The public ring control gained 0.1012, indicating a substantial remaining utility gap for this DP recipe.

The six DP ledgers were recomputed and the public head checksum matched across clients. Ring peer adapters agreed within numerical tolerance in all runs. Calibration and adaptation used idle RTX 3090s, with physical card 3 excluded.
