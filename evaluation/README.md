# Evaluation

Run commands from the repository root in the environment required by each evaluator.

| Evaluation | Instructions |
|---|---|
| GenEval | [Setup and scoring](geneval/README.md) |
| T2I-CompBench numeracy | [Setup and scoring](compbench/README.md) |
| Inference time | [SDXL and CountGen](timing/README.md) |
| CountGD / YOLOv11 | Coming soon; [exploratory YOLOv8](counting/README.md) is available separately. |
| Image quality | [Code coming soon](quality/README.md) |

Generate images using the [model-specific commands](../generation/README.md), then run the corresponding evaluator above. Use separate image and result directories for each model and split.

The counting inputs are the [seen and zero-shot prompt manifests](prompts/README.md), with 16,000 image jobs per split. GenEval and CompBench use their own benchmark prompts.
