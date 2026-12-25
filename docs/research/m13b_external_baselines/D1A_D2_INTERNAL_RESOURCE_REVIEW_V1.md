# D1-A D2 · Internal comparison and cost review

**Disposition — retain the candidate for an allocated-parameter comparison. D2 signoff and instrumented resource qualification remain open.** This is an internal engineering review of the O0 comparison at `7994bce`. It adds evaluation work, accessible capacity and optimizer accounting to the [training audit](STAGEWISE_RESOURCE_AUDIT_V1.md). No outcomes, training, CUDA or sampling were used.

## What this comparison measures

The two architectures share the H1a2 task stream, seen-class cross-entropy, schedule and SGD settings. The [witness](../../../src/synaploom/research/m13b_d1a_actual_cpu_training_path.py) checks ordered row bytes and labels independently of the actual iterator, including tails of 8 and 232. Require equal paired batch-chain commitments in the integrated qualification. For engineering initialization 13 the encoder tensors matched but the head tensors differed. Pairing fixes the seed and exposure, without making all initial tensors equal. Top-four routing couples batch companions in the progressive arm. The fixed arm uses a single residual body of width 4,254 with 139,266 enabled weights in each matrix. All hidden units have an incoming and outgoing connection for the reviewed mask.

| Quantity | Progressive reserve | Fixed masked MLP |
|---|---:|---:|
| Allocated trainable elements | 1,172,196 | 1,172,226 |
| Eligible elements across routes, start → end | 360,164 → 956,900 | 361,734 |
| Forward elements including scored keys per batch | 360,164 → 361,316 | 361,734 |
| Persistent module buffers, bytes | 344 | 1,089,024 |
| FP32 SGD momentum tensor bytes, analytical bounds after first step | 1,446,800 to 3,829,136 | 4,688,904 |
| Training forward linear MAC estimate | 356,872,702,848 | 356,868,000,000 ideal / 1,167,360,000,000 dense |
| Evaluation forward linear MAC estimate | 91,001,472,000 | 91,001,340,000 ideal / 297,676,800,000 dense |

The progressive counts use 94,948 shared parameters, 66,176 per microcircuit and 128 per scored routing key. A 16,384-element relation projection is allocated with no message rounds. Eligibility includes the allocated head even while predictions are restricted to seen classes. Under SGD with gradients reset to None, only four expert modules participate in an update. Momentum can persist for every previously selected expert. The routing keys share one 2,048-element parameter, so weight decay and momentum also reach dormant rows. [Recruitment](../../../src/synaploom/plasticity/controller.py) overwrites the key without clearing optimizer history. Preserve this behavior for D1-A and control it when interpreting later imprinting ablations. Fixed SGD allocates momentum for entire dense tensors and projects disabled entries back to zero.

The training sum accounts for nine delayed recruitments. Evaluation includes 200 epoch and 55 stage calls, each with four batches and 1,000 examples. These estimates exclude backward work, activation, normalization, optimizer work and transfers. The [guard](../../../src/synaploom/research/fixed_sparse_baseline.py) hashes the masks once per update. The witness calls both `assert_masks` and `mask_digest`, adding two more full hashes. On CUDA that implies 26,136,576,000 mask bytes moved to CPU per fixed trajectory for these checks alone. The 120-second fixed timeout allows an average of 15 ms per update inclusive of evaluation and worker overhead. Profile that exact path and record elapsed time, optimizer state and peak memory for each arm before D4. No speed or feasibility conclusion follows from byte counts.

Reproduction used Python 3.11, PyTorch 2.14.1+cpu, one thread and the [static regression](../../../tests/unit/test_m13b_d1a_d2_resources.py). Mask and stagewise audit digests matched the [historical candidates](D1A_OWNER_HOST_ADMISSION_EVIDENCE_REVIEW_V1.md). The contrast cannot identify recruitment alone, establish equal memory or elapsed cost, or rank adaptive rewiring methods.
