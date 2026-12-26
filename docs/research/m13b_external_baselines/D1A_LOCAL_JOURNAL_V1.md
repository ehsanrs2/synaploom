# A01 · Owner-local journal V1

Generated qualification for the [owner decision](D1A_OWNER_LOCAL_CUSTODY_DECISION_V1.md). No dispatcher, scientific sampling, live release observation, external custody or analysis authorization. The operator can inspect, rewrite or roll back evidence. Keep the entire directory and detached receipt private.

## Format and ordering

Use `generated_session` with an absent directory under a private parent outside the checkout, the supplied prospective population, registry, detached registry digest, five input digests and an explicit engineering cleanup margin. V1 uses canonical sorted ASCII JSON with a final newline, exclusive writes, file and directory fsync, a 0700 directory and a 0600 advisory writer lock and files. No writer can reopen the directory. The clock is elapsed CLOCK_BOOTTIME from before plan binding, rounded up to ms.

| Durable object | Meaning |
|---|---|
| manifest | M13B_D1A_LOCAL_GENERATED_V1, all indexed values including duplicates, registry digest, source, adapted and admitted row digests, feature, mask and margin. Reconstruct slots with the existing registry validator. |
| NNN.start, running | Prior file SHA-256, ordered slot and start time before returning to the caller, then PID and start ticks. |
| NNN.private | Successful generated full-width worker envelope with slot and running digest. Strictly validate 8,000 hooks and train batches, 1,020 evaluation batches, 255 ordered integer events and their chain, mask checks and state commitments. This is private plaintext. |
| NNN.release, terminal, commit | Process-bound observation commitment unless release is unknown. Terminal binds release and private file digests. Commit records elapsed time sampled after durable terminal. Both writes must fit the reservation. |
| close and detached receipt | Close binds final chain head and attempt count. Return status, elapsed time sampled **after** durable close, remaining count, close digest and contract closure digest. Preserve that return value separately. Any future live collector must also account for external receipt retention. |

`inspect_closed` checks control evidence without opening outcomes. Only the separate `release_generated` action validates all private files and returns them together after complete within-budget replay. Within each indexed pair the batch evidence chains must agree. Different pairs may have different chains. A digest does not verify a live device, model, process or batch observation. A03 must supply those checks. No credential, protection against an administrator or human review is implied.

## Generated post-closure analysis

The explicit `analyze_generated(root, receipt, **plan)` action reuses the release checks. It computes no endpoint until all 720 private envelopes and within-pair batch commitments pass. Keep the returned report private. It binds the registry and closure digests and contains exact rational strings for the two arm means, the 360 progressive-minus-fixed differences in draw-index order, their mean and the fixed-stake product for each endpoint. Each marginal lower bound uses the existing millionth grid. Both endpoints must reach 20 for the generated joint decision.

The generated round trip uses duplicated fixture IDs, alternating execution order and deliberately distinct integer tables at two indices. These are arithmetic checks. They say nothing about actual seed repeatability or model performance. The action grants no scientific authorization and cannot authenticate device release.

## Recovery

| Last evidence or error | Disposition |
|---|---|
| Missing or malformed manifest, torn record, bad permissions, disk error, lock conflict, digest mismatch or clock reversal | Preserve directory. No repair, retry or release. |
| START through commit, including loss of supervisor | Use `inspect_interruption` to inventory identifiable starts only. A START consumes its slot even if dispatch is uncertain. Unparseable starts block attribution. |
| Worker failure, unknown release or insufficient admission budget | Stop. Close when possible, retain reason and unstarted suffix. Never analyze. |
| Close without detached receipt, late close, partial registry or invalid private file | Block the entire release. |
| Complete 720-slot generated replay with matching receipt | Explicit generated read only. All science and external verification flags stay false. |

Recovery rejects orphan records, unknown file names, a mismatched close count and malformed STARTs. Each START must link to the manifest or preceding commit and fit the remaining reservation. Inventory never opens private files. A trusted local audit cannot detect the loss of an entire suffix when no evidence of it remains.

The writer checks elapsed nanoseconds from START through successful worker completion and through the final commit sync. V1 retains rounded-up milliseconds for replay. Replay alone cannot recover sub-millisecond timing. Private write and release errors discard the inner exception and payload-bearing journal frames. The caller must also avoid capturing local variables or logging private inputs.

Run `uv run --locked pytest tests/unit/test_m13b_d1a_local_outcomes.py` on Linux with a private pytest temporary directory outside Git. Fault tests use a fresh writer process and SIGKILL immediately after each durable write from manifest through close. A different process verifies the leftover inventory, lock release and permanent block. They do not simulate a hardware power loss.
