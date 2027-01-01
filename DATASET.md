# Dataset format

The existing SynCount8K imagefolder contains 8,000 PNG images, with 50 images in each of 160 category/count combinations. Counts range from 2 to 9. The source images total approximately 14.27 GB before packaging. The dataset is planned for separate distribution on Hugging Face, following Appendix C.6 of the [paper](https://openreview.net/pdf?id=S0jAFiU5BE). Download links are pending.

## Access and open metadata

Image files will be distributed through a manually reviewed gated repository. Applicants must be verified academic researchers and provide institutional affiliation, an institutional email address, and their intended research use. Approved users must accept a custom research-only data-use agreement prohibiting commercial use, redistribution, public mirroring, account sharing, and use outside the approved research project. This distribution remains subject to applicable service and institutional terms; configuring a gate does not establish compliance with those terms.

Prompts, class/count labels, statistics, and documentation will be available in a separate public metadata repository. This keeps them openly accessible while the image repository is gated. Training and evaluation code are scoped to the GitHub release. Fine-tuned weights are handled separately under applicable model and service conditions.

Hugging Face provides manual access approval and custom request fields. The authors must verify academic status and institutional email themselves. The gate grants access per individual, so project-scope approval must be maintained by the authors; downloaded copies and account sharing are not technically controlled by the gate. See the [official gated-dataset documentation](https://huggingface.co/docs/hub/en/datasets-gated).

## Imagefolder structure

The training implementations read an imagefolder with `metadata.jsonl` at its root:

```text
data/SynCount8K/
  metadata.jsonl
  two/
    two_airplanes/
      airplanes_two_000.png
      ...
  ...
```

Each line is a JSON object with a relative image path, caption, and integer count:

```json
{"file_name":"two/two_airplanes/airplanes_two_000.png","text":"a photo of two airplanes on the grass","count":2}
```

`file_name` is relative to the dataset directory and uses forward slashes. `text` is used as the training caption. The count field supports validation; training uses the image and caption. Keep the original captions, paths, and row order when reproducing a run, especially when reusing cached Qwen caption embeddings.

Categories: airplanes, apples, backpacks, baseball gloves, bears, birds, bowls, cars, cats, cell phones, clocks, cows, cups, dogs, donuts, elephants, horses, sheep, sports balls, ties.

Validate a copy before training:

```bash
python scripts/validate_dataset.py data/SynCount8K --strict --report artifacts/dataset-validation.json
```

The validator checks metadata, image existence, duplicate paths, path confinement, count range, the 20 categories, caption prefixes, and the 50-per-cell balance. It derives categories from `<count_word>_<category>` parent folders; an explicit `category` field is accepted for alternative layouts. Without `--strict`, smaller development subsets are accepted. `--verify-images` additionally checks image file integrity using Pillow. These checks do not recount the objects visible in an image.

Keep full datasets, archives, and model weights outside Git; the default `data/`, `artifacts/`, and model checkpoint paths are ignored.
