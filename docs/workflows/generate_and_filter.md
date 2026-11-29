# Workflow Example: Generate and Filter

This is the simplest end-to-end workflow. You start from a pre-trained diffusion model, generate a broad pool of molecules, and then filter the output based on validity, uniqueness, or downstream criteria.

## When to Use This

Use this workflow when:

- you want a fast baseline,
- you do not yet have a task-specific fine-tuned model,
- your first goal is to understand what the pre-trained model can already produce.

## Conceptual Flow

:::{figure} ../asset/figures/wf_generate_and_filter.png
:alt: Generate and filter baseline workflow
:class: mc-figure

Fastest baseline workflow: fetch a pretrained checkpoint, generate a broad 3D pool, filter with `analyze metrics`, and inspect the resulting candidate set.
:::

## What This Gives You

This workflow keeps the first pass simple. You use the pre-trained model to produce a broad set of structures, then use analysis and filtering to decide which molecules are worth keeping.

## Typical Outcome

You usually obtain:

- a sense of the chemical space already covered by the model,
- a baseline validity and diversity profile,
- an initial candidate pool for more focused follow-up.

## Where to Go Next

Once the baseline shows you what the pre-trained model already covers, the cheap next step towards a
more target-relevant pool is usually to **fine-tune** it rather than sample harder — see
[Transfer Learning and Generate](transfer_learning.md).

- [Transfer Learning and Generate](transfer_learning.md)
- [Tutorial 5: Generation Overview](../tutorials/05_generation_overview.md)
- [Tutorial 8: Property Prediction and Evaluation](../tutorials/08_eval_predict.md)
- [Tutorial 9: Analysis](../tutorials/09_analyze.md)
