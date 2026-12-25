# What would distinguish SynapLoom from existing continual learners?

**Evidence review · 2026-12-25** | [Execution queue](../SYNAPLOOM_EXECUTION_PLAN.md) · [Experiment designs](EXPERIMENT_DESIGN_GUIDE.md) · [Persian guide](../ROADMAP_FA.md)

The narrow research opportunity is to learn **when to reuse, recruit, protect or recycle a bounded set of circuits**. An informative result must identify which action mattered, for which examples, at what cost, and whether it still helped after the reserve ran out. Fixed total storage, bounded per-example work, adaptive structure and avoidance of forgetting are four separate claims.

This targeted review uses the [repository snapshot](https://github.com/ehsanrs2/synaploom/tree/16d224b05933fc0aee3d1d5efcb563793f1d1afd), its logged summaries, and selected primary papers available by the review date. Searches covered class-incremental confusion and probing, modular and sparse continual learning, adaptive expansion, plasticity, replay, causal circuit tests, computational budgets and audio-visual streams. Priority went to studies that change a comparator, measurement or decision. Coverage varies from abstracts to full texts. Preprints are identified where relied on as preliminary evidence. No systematic completeness, priority claim, re-analysis of private runs or external replication is implied. Refresh before each protocol freeze and submission.

## 1. What the existing results constrain

Source: [experiment log](../EXPERIMENT_LOG.md), [hypotheses](../RESEARCH_HYPOTHESES.md) and [state](../../PROJECT_STATE.md). A difference of 1 pp means one percentage point. Deltas below are progressive minus all-recruited.

| Study | Observation | Consequence |
|---|---|---|
| H1A-001 and stability calibration | 39/50 runs unstable in the first study. At learning rate 0.01, 15/15 calibration runs finite. | Preserve the invalid study. Stability selection gives no accuracy evidence. |
| H1A-002 | 50/50 finite. Final +0.069 pp, historical paired bootstrap 95% interval [+0.036, +0.103]. Late −0.041 pp [−0.171, +0.087]. Mean forgetting 88.467% vs 88.586%. | Registered verdict **INCONCLUSIVE**. The favorable final estimate corresponds to about seven net predictions per 10,000 on average. Its scale matters even if its historical interval excludes zero. |
| H1A-ORDER-001 | Across three orders and ten shared seed clusters, final −0.0160 pp [−0.0457, +0.0170], late −0.0082 pp [−0.0738, +0.0538]. O0 on fresh seeds gave −0.0010 pp final. | **ORDER_SENSITIVE** describes sign heterogeneity. The original small gain did not persist even on the same order. Seed noise and order effects remain entangled. |
| H1A-EVALBATCH-001 | 20 fresh trajectories reused across six sizes. At B256, final +0.0320 pp, late −0.0015 pp. Final mean for T0–T4 was zero, T9 about 84.7%. | **DIRECTION_FLIP_OBSERVED** near zero. This is a measurement warning. Count 20 trajectories, never 120 independent models. Investigate extreme old/new asymmetry. |

These results give little support for a **large, stable benefit from the scheduled treatment in this setting**. They do not estimate the effect of learned edges, automatic recruitment, consolidation or rehearsal. The [H1a setup](../M1_3_PROTOCOL.md) removes those mechanisms. Earlier checkpoints were absent, so future interventions need new, separately identified states. A bootstrap label from ten pairs should not be exported to a new study without calibration. See [method review #47](https://github.com/ehsanrs2/synaploom/issues/47).

## 2. Six implementation details that change the experiment

1. **The frozen representation ends at the input.** The [model](../../src/synaploom/model.py) still trains the 512-to-128 projection, router, experts and shared linear head. Either shared layer can disrupt old classification even if every old expert is intact. Probe the frozen input, projection and expert mixture separately.
2. **The late metric averages time points.** The [continual loop](../../src/synaploom/training/continual.py) averages current-task accuracy over epochs and then the last two tasks. [Evaluation](../../src/synaploom/training/evaluation.py) allows all seen classes. The word “within” refers to time during learning. An oracle restricted to the correct ten classes would be a new diagnostic. Neither measurement alone identifies loss of plasticity.
3. **Batch composition carries context.** The [router](../../src/synaploom/core/router.py) takes the mean query before top-k. The [task builder](../../src/synaploom/data/features.py) groups rows by task, and evaluation visits each task separately. A batch can thus supply an implicit task cue even with no task ID. Quantify the gap to mixed-stream inference. In the [synthetic report](../rnd/batch_composition_v1/REPORT.md), changing companions flipped 7/216 and 15/216 predictions in two later-capacity fixtures. These correlated comparisons use random initializations. Their population effect on trained models remains unknown.
4. **Recruitment bundles several interventions.** [H1a](../../src/synaploom/protocols/h1a.py) starts at four eligible circuits and adds nine, reaching thirteen of sixteen. The [controller](../../src/synaploom/plasticity/controller.py) imprints each new key using the triggering context after the first update of the incoming task. At four eligible and k=4 the set cannot vary, but weights can. The comparison jointly changes competition, timing, final eligible count and key initialization. Compare static 13, scheduled 13 with untouched keys, then imprinted keys. Test whether new units actually receive gradients.
5. **Protection can leak.** [Gradient scaling](../../src/synaploom/plasticity/consolidation.py) precedes the [optimizer update](../../src/synaploom/training/engine.py). Momentum, decay, shared parameters and route changes can move the function. Measure actual parameter deltas, optimizer buffers and old logits after the step. An unselected module with no gradient and a zero row of a parameter tensor with a gradient can behave differently.
6. **Edges also change depth.** The [executor](../../src/synaploom/core/executor.py) breaks when a round has no executed edges. Otherwise it reapplies each selected circuit, including those with no incoming message. Deleting the final edge can remove an entire nonlinear pass. A no-edge comparison alone cannot attribute gain to transmitted content. Preserve passes and suppress messages in an independent control.

## 3. Prior work translated into experimental decisions

Each row separates what the paper investigates from our proposed test. Results obtained with a different backbone, task identity, training budget or data access policy cannot be copied into a SynapLoom leaderboard.

### Readout and recoverable information

| Evidence | Implication for SynapLoom |
|---|---|
| [Kim et al., NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/20f44da80080d76bbc35bca0027f14e6-Paper-Conference.pdf) separate within-task prediction from task identification. [Huang et al.](https://arxiv.org/abs/2212.14284) examine old/new and inter-task confusion in expanding architectures. | Partition every old error by whether an oracle task mask would recover it. Measure destination task, recency and margin. A new expert could help discrimination yet leave task confusion untouched. |
| [Wu et al., 2019](https://arxiv.org/abs/1905.13260) examine last-layer bias. [Davari et al.](https://arxiv.org/abs/2203.13381) compare representation forgetting through linear readout. [Feature-centric study, 2026 preprint](https://arxiv.org/abs/2601.22012) separates feature changes from impaired readout. | Compare frozen and refitted probes using disjoint diagnostic data. Recovery identifies decodability under that probe. Old labels used by probes give privileged access and must never update the learner. |
| [FeCAM, NeurIPS 2023](https://papers.nips.cc/paper/2023/hash/15294ba2dcfb4521274f7aa1c26f4dd4-Abstract-Conference.html) models heterogeneous feature distributions. [RanPAC, NeurIPS 2023](https://papers.neurips.cc/paper_files/paper/2023/hash/2793dc35e14003dd367684d93d236847-Abstract-Conference.html) studies projections and decorrelation on pretrained features. | A pooled statistical classifier can exploit fixed features while avoiding repeated SGD. Set a streaming class-mean floor and a regularized sufficient-statistics comparator before attributing isolated gains over a fragile SGD head to architecture. |

### Capacity, reuse and loss of plasticity

| Evidence | Implication for SynapLoom |
|---|---|
| [CN-DPM, ICLR 2020](https://arxiv.org/abs/2001.00689) uses a mixture to expand without task boundaries. [LMC, NeurIPS 2021](https://proceedings.nips.cc/paper_files/paper/2021/hash/fe5e7cb609bdbe6d62449d61849c38b0-Abstract.html) estimates module relevance and adds modules for outliers. | Automatic growth and module reuse already have precedents. Distinguish persistent unmet need from single outliers. Evaluate no-change, noise bursts, genuine shifts and returning concepts under a hard cap. |
| [RigL, ICML 2020](https://proceedings.mlr.press/v119/evci20a.html) changes sparse connectivity using weights and gradients. [NISPA, ICML 2022](https://proceedings.mlr.press/v162/gurbuz22a.html) stabilizes paths while rewiring plastic capacity. | Compare edge rewiring and protection separately. Audit task IDs, masks, stabilization rule, rewiring schedule and compute. Preserve native results separately if a single-head adaptation changes the algorithm. |
| [Dohare et al., Nature 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11338828/) study reinitialization of less-used units and the loss of learning ability. [Kong & Sutton, Aug 2026 preprint](https://arxiv.org/abs/2608.01475) examine growth and elastic pruning in online supervised learning. | Include random and utility-based recycling with equal reset counts, a fresh-network reference and a stream longer than reserve life. Their unit-level experiments do not establish modular, task-free class-incremental retention here. |
| [CaRE, ICML 2026](https://proceedings.mlr.press/v306/lou26c.html) studies hierarchical routing over long sequences with pretrained models. | Test scaling at fixed k while increasing eligible circuits, report scoring and dispatch costs, and measure late adaptation beyond ten tasks. Compare directly only with compatible backbone and task information. |

### Memory, causal evidence and multimodal evaluation

| Evidence | Implication for SynapLoom |
|---|---|
| [DER, NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/b704ea2c39778f07c617f6b7ce480e9e-Abstract.html), [CLS-ER](https://arxiv.org/abs/2201.12604) and [SYNERgy](https://proceedings.mlr.press/v199/sarfraz22a.html) cover replayed logits, dual timescales and synaptic protection. | Replay plus protection has substantial prior art. Estimate the incremental structural effect at equal memory. Charge old logits and teacher copies. Escalate to complex memory only after a reservoir baseline. |
| [Hess et al., Aug 2026 preprint](https://arxiv.org/html/2608.18803v1) study benefits of observing data together. [Experience replay and plasticity, 2025 preprint](https://arxiv.org/abs/2503.20018) tests replay with Transformers. | Joint exposure can improve learning independently of retention. In the batch router it also changes the query. Separate forwards with one update and mixed-batch ablations answer different questions. |
| [Circuit faithfulness study](https://arxiv.org/abs/2407.08734) shows sensitivity to ablation design in transformers. | Use two interventions, matched random controls, a held-out localizer split and equal depth. This methodological caution transfers as a design hypothesis. |
| [AV-CIL, ICCV 2023](https://arxiv.org/abs/2308.11073) provides AVE-CI, K-S-CI and VS100-CI. [Forhad et al., ICML 2026](https://proceedings.mlr.press/v306/forhad26a.html) explore expert communication using pretrained multimodal priors. | Require unimodal and fixed fusion controls, clip-disjoint evaluation, missing inputs, contradictory cues and pair shuffles. Separate the value of a pretrained prior from association learned by graph edges. |

### Evaluation discipline

- [Prabhu et al., CVPR 2023](https://arxiv.org/abs/2303.11165) motivate fixed-compute trials. Physical allocation, ideal operations, and measured throughput can rank methods differently. Report each independently.
- [Cha & Cho](https://arxiv.org/abs/2403.09066) challenge tuning on the evaluation scenario. Use train-derived development streams, then lock a new order and transfer scenario. Fresh seeds on CIFAR-100 still reuse the dataset.
- [CORe50](https://proceedings.mlr.press/v78/lomonaco17a.html) offers repeated object observations across sessions. Use its specified evaluation split and scenario to test recurrence. Do not pool it with disjoint CIFAR classes.
- [Waudby-Smith & Ramdas](https://arxiv.org/abs/2010.09686) give a general framework for bounded-mean inference by betting. The project fixes a specific stake. Its sensitivity follows from the project formula in the [execution plan](../SYNAPLOOM_EXECUTION_PLAN.md), independently of any general performance claims about that family.

## 4. Claims worth keeping or dropping

| Candidate statement | Decisive counterexample | Maximum claim if it survives |
|---|---|---|
| The controller spends capacity on useful novelty | Equal-count random timing or untouched-key schedule matches it, or transient noise consumes the reserve | Conditional benefit of a particular trigger on the tested shifts |
| Structural memory adds value beyond rehearsal | Equal-byte replay without growth achieves the same utility frontier | Added retention or plasticity for the named policy under the stated memory and compute tier |
| Graph communication supports reuse | Depth-only or degree-matched shuffled edges preserve the gain | Selective, repeatable functional dependence with measured transfer |
| Cross-modal associations help when a sensor fails | Gains persist after breaking informative pairings or come entirely from one modality | Robustness to the specified missingness and shifts where association controls pass |

A meaningful negative report can delimit scheduled recruitment, quantify how task-grouped evaluation changes routing, or expose a depth confound. Each needs reproducible measurements. Avoid claims of biological equivalence, a general solution to forgetting, or knowledge localization from route overlap alone.
