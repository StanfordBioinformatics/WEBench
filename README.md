# WEBench

**Can a language model engineer a neural network directly through its weights, without training it?**

WEBench (Weight Engineering Benchmark) asks this on 210 tasks with small networks, from building and repairing
networks to merging, compressing and verifying them. The tested model solves every task whose answer the weights alone
decide, often with mathematics a person can check. It fails mainly where the network was trained on real data and the
answer depends on data it never sees.

**Paper:** [Generalization, Explainability and Limitation of Weight-Space Programming](https://arxiv.org/pdf/2611.37841)

<p align="center">
  <img src="figures/graphical_abstract.png" alt="Generalization, explainability and limitations of weight-space programming" width="900">
</p>

## How the test works

<p align="center">
  <img src="figures/graphical_abstract_methods.png" alt="How WEBench tests weight-space programming: the tasks, one attempt, a fair test" width="900">
</p>

## Where it fails

<p align="center">
  <img src="figures/graphical_abstract_limits.png" alt="The tasks on which the model failed most instances" width="900">
</p>

## Eight language models

<p align="center">
  <img src="figures/fig_models.png" alt="Instances passed by eight language models on ten tasks, three instances each" width="840">
</p>

<p align="center"><i>Eight language models on ten of the hardest tasks, three instances each.</i></p>

## What is in this repository

- [`tasks/`](tasks/README.md): every task in plain words, the data given to the model, and each attempt (conversation,
  programs, answer and result).
- [`RESULTS.md`](RESULTS.md): all results, and what *counted* means.
- [`terminal_bench/`](terminal_bench): every instance as a runnable Terminal-Bench task, with its hidden test.
- [`webench_harness/`](webench_harness): the program that ran the evaluation.

## How to reproduce

From the root of this repository. `T` is one instance; every folder under `terminal_bench/tasks/` works the same way.
The model is reached through the Codex command-line client; `<codex-home>` is a folder with its signed-in account file.

```bash
T=terminal_bench/tasks/adapt/breed-classifier-through-blurred-camera/case-02
```

With our harness, as in the paper:

```bash
WEBENCH_ROOT_MAP="/WEBENCH_TASK=$PWD/$T" python3 webench_harness/run_model_episode.py \
    $T/original-harness/contract.fields.json runs/case-02 --codex-home <codex-home>
```

With Terminal-Bench (`pip install harbor`), under the same rules:

```bash
PYTHONPATH=$PWD harbor run -p $T \
    -a terminal_bench.agent.webench_agent:WebenchProtocolAgent --ak codex_home=<codex-home>
```

All result tables, from `results.csv`:

```bash
python3 reproduce_results.py results.csv
```

## License

Code is under the [MIT License](LICENSE). Tasks, networks, data and attempt records are under
[CC BY-SA 4.0](LICENSE-DATA), which also covers the photos taken from the Oxford-IIIT Pet dataset. The digits come from
the UCI Optical Recognition of Handwritten Digits dataset (CC BY 4.0). Details are in [`LICENSE-DATA`](LICENSE-DATA).

## Citation

```bibtex
@misc{sharifizarchi2026webench,
  title         = {Generalization, Explainability and Limitation of Weight-Space Programming},
  author        = {Sharifi-Zarchi, Ali and Bahmani, Amir},
  year          = {2026},
  eprint        = {2611.37841},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2611.37841}
}
```
