# Release preparation

Prepared on a local branch. No dataset or model upload is performed by the code below.

The GitHub release is scoped to source code, prompt manifests, and documentation. Dataset distribution is planned separately on Hugging Face, following the conditions stated in the paper.

- [x] Recover SDXL, FLUX.2 Klein Base 9B, and Qwen-Image training entry points.
- [x] Add portable launch wrappers and per-model dependency specifications.
- [x] Restore original model-specific generation entry points and source prompts; remove the newly written common inference CLI.
- [x] Select the original 16,000-image seen and zero-shot manifests and export spreadsheet CSV copies; retain 1,600-row variants as legacy.
- [x] Add dataset validation and CPU checks.
- [x] Preserve inherited training licenses and website credits.
- [x] Audit the supplied manuscript against wrapper commands, source, prompt manifests, original logs, and dataset headers; record findings in PAPER_SETTINGS_AUDIT.md.
- [ ] Authors select distribution licenses for new code, prompts, and any future LoRA artifacts.
- [x] Read the supplied manuscript's Appendix C.6 and identify the required image access policy and open metadata.
- [ ] Finalize the custom research-only data-use agreement and confirm applicable service/institutional terms.
- [ ] Configure manual gating, institutional affiliation/email/project-use fields, and academic eligibility review for image access; keep metadata publicly accessible separately.
- [ ] Confirm final-paper training settings, benchmark splits, and exact checkpoint selection (especially Qwen checkpoint 10,000).
- [x] Apply the author-selected main-model rate of 1e-4 (Qwen corrected from 2e-4) and retain original effective batches 32/4/8.
- [ ] Reconcile historical checkpoints/results with the corrected Qwen rate; clarify manuscript batch definitions, exact FLUX model, and fused LoRA scope.
- [ ] Resolve the unseen-prefix/background differences and identify which manifests produced the reported scores.
- [x] Include the existing GenEval scoring/metadata path, CompBench numeracy source/integration, and original timing drivers with provenance.
- [ ] Receive the original CountGD (threshold 0.40), detector comparison, GPT-5.2, and quality-metric sources from the author's other PC.
- [ ] Identify the original CompBench Single/Multi aggregation and match benchmark/quality/counting inputs and outputs to the reported tables.
- [ ] Review third-party redistribution conditions for the CompBench subtree and external CountGen core, and preserve all required component notices.
- [ ] Install each environment from scratch and run model loading, one-step training/resume, and LoRA generation on GPUs.
- [ ] Regenerate the counting evaluation with the final protocol and compare to reported results.
- [ ] Decide artifact hosting, publish dataset/LoRA model cards and checksums, and replace pending download links.
- [ ] Update the project's Code / Dataset buttons after those resources are available.

The existing project page remains unchanged while release resources are being prepared. Review the diff and validation results before pushing the branch to the public repository.
