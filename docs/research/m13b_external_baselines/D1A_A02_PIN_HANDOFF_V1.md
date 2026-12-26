# A02b–c · Candidate input and runtime review

**Preparation only. SCIENCE_GPU_NO_GO.** The [reviewed historical report](D1A_OWNER_HOST_ADMISSION_EVIDENCE_REVIEW_V1.md) identifies a prior executable and candidate content. Recheck every affected input after changes. [Owner-local custody](D1A_OWNER_LOCAL_CUSTODY_DECISION_V1.md) governs the audit.

1. Select the merged executable commit and Git tree independently of the running checkout. Run the [host-only collector](../../../experiments/scripts/m13b_d1a_owner_host_admission.py) in a fresh process with that exact expected commit and a fresh private output. Check the clean checkout before and after model construction. The collector compares unfiltered Git blobs for every package Python source, its own launcher, `uv.lock`, `pyproject.toml` and `.python-version`. It binds loaded SynapLoom module names to tracked relative paths using both the file and import origin. Retain the source and input SHA-256 maps.
2. Compare interpreter bytes, package versions, Torch initializer bytes and build, thread settings, deterministic flags and float32 policy. These cover selected files and reported settings. A clean tree cannot certify loaded bytecode, all native libraries or device behavior. Separately pin the eventual worker launcher, supervisor, runtime, driver, device and qualified deterministic settings in the actual execution environment. Require repeatability evidence in fresh processes.
3. Reproduce the full-width mask and resource audit. Only under the separate data-admission scope, verify the original restricted snapshot, O0 class order, ordered feature and label digests, original row membership, B256 grouping and row-manifest digest on that executable. Keep raw inputs and row lists private. Compare with the [candidate pins](D1A_OWNER_HOST_ADMISSION_EVIDENCE_REVIEW_V1.md) and block on drift. Preserve the admitted row digest separately from the worker's adapted witness manifest.
4. In a **later, separate pre-run record**, link the executable commit and tree, launcher and content hashes, host and data report digests, review dispositions and outstanding limits. Reference that same executable checkout for the run. This avoids a commit referring to its own hash. Any change to the executable revision reopens affected checks. Prospective population, protocol, resource and manual authorization gates still apply.

The generated regression cases cover shifted feature rows, a count-preserving label permutation, wrong mask, module and spec remapping, and source, lock or launcher mutations. No original data or CUDA qualification is included in these tests.

## Owner workstation recheck · 2026-12-26

**Candidate admission passed. SCIENCE_GPU_NO_GO.** The owner supplied the original feature artifact. Under the existing limited inspection approval, two fresh CPU-only collector processes ran from a clean detached local clone of [merged main](https://github.com/ehsanrs2/synaploom/commit/b252b72d49c031b91aa7bcdde7d69f457e1249a6). The data path pointed to the owner's original file. No copy of the dataset entered the clone. The checksum sidecar agreed with the independently pinned H1a2 constant.

| Evidence | Value |
|---|---|
| Executable commit | `b252b72d49c031b91aa7bcdde7d69f457e1249a6` |
| Git tree | `93f303042ee44b148d107f3468a95fc4b18996d2` |
| Host-only record SHA-256 | `b109632cb79c8c61e7b2dffc8dd078ae4e78ac2192ec91fa1b5a7ee92ae6813e` |
| Data-only record SHA-256 | `8523c509b83980c341a4ddcbde034b85d45dce5830079c886bada4d0488e73f4` |
| Original file SHA-256 | `c635bebdc5c67b231b4ff97ab09e01572e0cd5bf843a427091e518113a2b8a47` |
| Admitted O0 row manifest SHA-256 | `0a8b0193487e71e888cf2853e69af8e205b05036fc20f13eed9be92ba98b62d2` |
| Fixed mask SHA-256 | `70b5bb98f68267cf95d00b328ae16c6ef5991b0ff1cf51f066153c4a063983ba` |

Both record hashes were recomputed after removing the record digest field. The source and runtime objects matched exactly. The host record reproduced the earlier cu126 candidate. CUDA was hidden and uninitialized. The restricted weights-only load used the existing scoped TorchVersion exception and left zero additional safe globals. The 511 ms admission included structural checks, ordered tensor digests and original row membership for ten tasks of 5,000 train and 1,000 evaluation rows each. All ten evaluation grouping digests were distinct. The combined row manifest matched the historical candidate.

No raw CIFAR deserialization, model forward, optimizer step, score, scientific draw or GPU computation occurred. Local consistency cannot establish independent authentication. Keep the two JSON reports private. The final executable, actual device runtime and full seed history still need review.
