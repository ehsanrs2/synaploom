# Generated CPU checks for B01, B02 and B03

These engineering fixtures use generated inputs only. They consume zero GPU seconds and draw no study seeds. The stream is deterministic and uses no RNG. The routing test uses explicit development seeds.

## B01 and B02

Two tasks introduce class IDs (0, 1) and (2, 3) with one-dimensional means (0, 8) and (2, 10). Each class receives symmetric supports at ±0.125 from its mean. Repeating pairs changes counts from (2, 2, 2, 2) to (2, 8, 16, 2) while holding means fixed. The classifier stores four float64 sums and four int64 counts (64 bytes of persistent tensor payload). Each task supplies four evaluation anchors. Initial old accuracy is 4/4.

| Old features at final stage | Mean absolute shift | Old correct | Old correct under true-task mask | Old predicted new | New predicted old |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 0 | 2/4 | 4/4 | 2/4 | 2/4 |
| Reflected around 4 | 8 | 0/4 | 0/4 | 0/4 | 2/4 |

Both count settings give identical diagnostics. With fixed features, two old anchors lose to closer new means. With reflection applied to old queries only, all old anchors select the wrong old class. A lower old-to-new error rate can therefore coincide with worse retention. The true-task mask is an offline diagnostic on the same scores. These constructed examples isolate competition and imposed shift. They do not measure learned encoder drift or sensitivity to sampling noise.

## B03

Four CPU SGD steps compare grouped routing to a row-wise reference with momentum and weight decay. Two active nodes grow to four of six through scheduled query imprints. The next batch revisits each imprint and selects the new node. Routes match exactly. Logits, weights, queries, gradients, model and optimizer state agree within absolute 1e-6 and relative 1e-5. A fresh grouped model restores an on-disk checkpoint after step two, including the optimizer, generator and step index. The last two steps match uninterrupted grouped execution at zero tolerance. Adaptive controller decisions and GPU behavior remain unqualified.

## Reproduction

On Python 3.11.17 with torch 2.14.1+cpu, the stream took 1.98 s and the final targeted tests took 2.96 s wall time. There were 41 passes and eight CUDA skips. Use the installed CPU environment at the repository root.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
timeout 900 python -I experiments/scripts/b01_stream.py
timeout 900 python -m pytest -ra tests/unit/test_b0*.py tests/unit/test_grouped_sample_routing.py tests/unit/test_sample_routing.py
```

## Exploratory evidence matrix

All five papers are peer reviewed. Costs below describe scaling mechanisms, not matched measurements. Class-incremental comparisons must withhold task ID at prediction.

| Primary source | Question and evidence | Resource or interpretation limit | Differentiation to test |
|---|---|---|---|
| [iCaRL, CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/papers/Rebuffi_iCaRL_Incremental_Classifier_CVPR_2017_paper.pdf) | Can exemplar means support joint recognition after sequential CIFAR/ImageNet updates? | Stores exemplars and revisits their features as the encoder changes | Nearest means are prior art. Compare fixed-feature streaming sums at equal memory and separate replay. |
| [Yu et al., CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Yu_Semantic_Drift_Compensation_for_Class-Incremental_Learning_CVPR_2020_paper.pdf) | Estimate old prototype movement from current examples in incremental image classification | Requires old and new embeddings. Current classes may poorly cover old neighborhoods | Validate estimates against held-out paired anchors before attributing confusion to drift. |
| [DER, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Yan_DER_Dynamically_Expandable_Representation_for_Class_Incremental_Learning_CVPR_2021_paper.pdf) | Tests frozen old extractors and pruned new features at class increments | Additional extractor storage and inference work despite pruning | Isolate recruitment from expansion using fixed allocation and scheduled controls. |
| [Dohare et al., Nature 2024](https://www.nature.com/articles/s41586-024-07711-7) | Long streams expose declining learning ability and test replacement of low-utility units | Utility tracking and resets can disturb old functions | Compare fresh learners and recycling at equal steps. Measure retention separately. |
| [Shazeer et al., ICLR 2017](https://openreview.net/pdf?id=B1ckMDqlg) | Sparse gating scales language models via selected experts | Expert storage and dispatch overhead persist. Language scaling does not establish retention | Measure routing cost and companion sensitivity independently of growth. |
