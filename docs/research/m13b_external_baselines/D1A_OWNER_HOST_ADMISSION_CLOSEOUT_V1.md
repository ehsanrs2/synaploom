# M1.3b D1-A — owner-host admission closeout V1

Status: HOST_COLLECTOR_PREPARED / OWNER_HOST_EVIDENCE_PENDING / SCIENCE_GPU_NO_GO. Verified PR #69 merged at e30ed8186be53f286f4962feccf9fb01c3951287; exact PR-head CI #46239965269 SUCCESS. CI retained model identity archive ID 15301946141 (archive SHA-256 8df31b205f441942403830a253d47461a5bfe90ed3af24b8ed8fa29304e34fbe). Archive existence/digest metadata verified, not its internal JSON or independent authenticity.

## 1. Concrete host-only next action

After this PR is merged and exact-head CI passes, on the trusted owner host use a clean checkout of the merged revision and the already installed project environment. Do not silently install/upgrade dependencies. From repository root:

    mkdir -p "$HOME/.local/state/synaploom/d1a-admission"
    CUDA_VISIBLE_DEVICES="" UV_NO_SYNC=1 uv run --no-sync python \
      experiments/scripts/m13b_d1a_owner_host_admission.py \
      --host-only --expected-commit "$(git rev-parse HEAD)" \
      --output "$HOME/.local/state/synaploom/d1a-admission/host-v1.json"

Before running, verify HEAD against the independently recorded merged commit. The command above captures the current HEAD; that is not itself independent authorization. No feature file is opened, no model forward, optimizer step, scientific seed draw or CUDA device query. CPU model construction uses existing engineering seeds. Output is exclusive, mode 0600, fsynced, outside checkout; do not overwrite or reuse an existing output filename. CI tests this same host-only command and missing-approval rejection, retains a CPU report for comparison. Host report contains source inventory, Git commit/tree, lock hash, runtime/package list, full-width mask/resource candidate, and partial seed-range audit. Review before sharing package/system information. Source paths and clean checks are local checks, not signed checkout or runtime attestation. CPU vs CUDA builds can differ; compare mask and semantic identities, not entire record hashes.

## 2. Separate data-only authorization

Prepared CLI mode --data-admission-only requires explicit --feature, --owner-data-admission-authorized, exact checkout pin and external evidence path. The flag is an operator assertion, not an authorization service. Do not run until the owner separately permits opening the pinned protected Feature Bundle for admission only and names the trusted host/witness. No training, forward, scores, scientific seed draws, or GPU. The collector reads the original fixed SHA-256 artifact through the restricted same-byte snapshot loader, builds O0 membership and records only digests/counts. It does not disclose features, labels, raw row lists or predictions. The candidate row-manifest digest must be independently reviewed/held before it can serve as the future worker admission pin. A self-produced hash or two copies from one writer are not independent authentication. Historical TorchVersion metadata compatibility is unknown: if restricted load rejects, stop and retain the error locally. No unsafe fallback, automatic conversion, or broadened allowlist. Do not rerun with different serialization rules without review.

## 3. Seed and runtime closeout

The approved n=360 and no-retry rule remain. Proposed uint32 training-seed range 1,000,000..4,294,867,295 and maximum offset 90,082 fit; known mask seeds 20261026/20261027 should be reserved as proposed, not treated as an approved exhaustive exclusion list. Owner/witness must inventory historical/pilot/manual seed IDs (including records not in Git), record source evidence and explicit exclusions, and review reproducibility and actual deterministic CUDA mapping. No seed generation now. Retain the completed population definition and draw policy before any random draw. Duplicate independent draws are retained as distinct indexed pairs, no rejection sampling based on outcomes. The host-only report does not certify RNG independence, actual CUDA runtime or complete historical inventory.

## 4. Remaining actual worker and operational qualification

1. Use the actual host-only evidence plus separately authorized data-only admission and independent custody to establish candidate full-width source/runtime/mask/data pins.
2. Compose real worker: approved H1a2 full-width builders, admitted original row stream, fixed mask guard before optimizer witness, actual 8000 post-hooks, 9020 batch events, 255 exact count records per trajectory, all 720 indexed slots, no partial confirmatory analysis. Current full-shape CPU evidence is reduced width; the integrated subprocess worker still produces invented counts. Neither is the real science worker. Keep the actual launch entrypoint disabled pending admission. Seal results from design/monitoring until complete registry closure; external witness authenticates manifest and durable attempt roots.
3. Qualify actual process-tree lifetime and occupied GPU accounting on owner host. Separate explicit engineering GPU authorization is required to measure instrumentation overhead; no original protected scores may be produced. Use a prospective train-derived diagnostic workload, retain the approved science configuration, actual guard/hash overhead, failure/cleanup evidence and full occupied time. Do not use prior uninstrumented D4 rates as guarantee. At 360 pairs and 108000s cap, mean occupied allowance is 300s/pair including setup/cleanup/failed attempts; old measured pair 165.8427s leaves arithmetic 134.1573s/pair, not a bound. Worker caps 300s/120s cannot by themselves guarantee 30h. Freeze termination margin after qualification, not from fixture constants. No changing n, endpoint, method or cap to force feasibility.
4. Complete final protocol review and separately authorize the actual science run. No automatic protected admission, draw, engineering GPU or science GPU from this PR. No new method search or generic toy-controller expansion.

Owner-approved design stays unchanged (O0, two arms, 360 pairs, bounded-mean fixed-stake IUT, conditional 80% target, 30h, 300/120s, zero retries). All scientific claims remain NONE pending actual data; final protocol and science permission remain false.
