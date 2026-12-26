# The Butterfly Effect in LLM Social Simulations: From Architecture Sensitivity to Robustness Audits

**Jinyi Ye · Lei Cao · Ding Chen · Emilio Ferrara**<br>
Corresponding author: [jinyiy@usc.edu](mailto:jinyiy@usc.edu)

![ICLR 2027](https://img.shields.io/badge/ICLR-2027-28528a)
[![arXiv:2610.28981](https://img.shields.io/badge/arXiv-2610.28981-b31b1b.svg)](https://arxiv.org/abs/2610.28981)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-yellow.svg)](LICENSE)
[![Data and figures: CC BY 4.0](https://img.shields.io/badge/Data%20%26%20figures-CC%20BY%204.0-0077B5.svg)](https://creativecommons.org/licenses/by/4.0/)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white)

[Overview](#overview) · [Quick start](#quick-start) · [Data and results](#data-and-results) · [Run new simulations](#run-new-simulations) · [Citation](#citation)

**TL;DR:** Small changes in how a simulation describes agents or organizes their interactions can change what the group does. This repository includes two case studies, their recorded results, and an audit card for checking whether a conclusion holds across design choices.

## Overview

Would two LLM agents still cooperate if you changed how you described their roles? In our two-agent Prisoner's Dilemma experiment with GPT-5.2, the average cooperation rate was **98.2% with plain personas** and **23.0% with descriptive personas** across 30 seeds per condition. The [results table](data/plots_and_tables/sensitivity_summary_values.csv) lets you compare the same conditions across models.

[![Two formats for the same persona lead to cooperation rates of 98.2% and 23.0% and opposite conclusions about whether cooperation prevails.](assets/butterfly-effect.png)](https://arxiv.org/pdf/2610.28981#page=2)

*Figure 1 from the [paper](https://arxiv.org/pdf/2610.28981#page=2). Changing only the persona format shifts cooperation by 75.2 percentage points, enough to reverse the conclusion about which behavior prevails.*

We study two settings where individual decisions shape collective outcomes.

| Case study | What agents do | What we vary |
| --- | --- | --- |
| [Prisoner's Dilemma (PD)](code/PD/README.md) | Cooperate or defect over ten rounds against a fixed policy or another LLM agent | Persona format, game framing, and how past rounds are presented |
| [Echo chambers (EC)](code/EC/README.md) | 100 agents with fixed views on AI regulation read their neighbors' posts and choose whether to post, repost, reply, or stay silent | Persona format, activation probability, memory window, and feed size |

**Auditing your own simulation?** Download the [Social Simulation Audit Card](audit-card.html) and open it in a browser. It walks you through stating a claim, choosing design changes to test, planning runs, analyzing sensitivity, and deciding how broadly the claim applies.

## Quick start

### Explore the results on GitHub

No installation or API key is needed. Start with the [sensitivity summary](data/plots_and_tables/sensitivity_summary_values.csv). Find a model and metric, then compare `mean_0` and `mean_1` for the two conditions. For the cooperation example above, the values are proportions, so 0.982 corresponds to 98.2%.

Browse the [paper figures](data/plots_and_tables/figs/) or open the [analysis notebook](data/plots_and_tables/paper_visualizations.ipynb) to see how the plots are made.

### Reproduce the figures locally

Use Python 3.10 or later. Run these commands in a macOS or Linux terminal. The notebook uses the bundled data and makes no model API calls.

```bash
git clone --branch main --single-branch https://github.com/angelayejinyi/butterfly-effect-sim.git
cd butterfly-effect-sim
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab data/plots_and_tables/paper_visualizations.ipynb
```

Run the cells in order. The notebook uses the supplied PD amplification summaries and computes EC metrics and bootstrap intervals from recorded runs. It writes 15 figures in both PNG and PDF to [figs/](data/plots_and_tables/figs/) and updates table and EC design CSVs in [data/plots_and_tables/](data/plots_and_tables/).

### Check the setup offline

From the repository root with the virtual environment active, run the EC tests and preview a paired comparison of bullet and prose personas. The dry run shows the configuration without contacting a model provider.

```bash
python -m unittest discover -s code/EC/tests -v
python code/EC/run_experiments.py persona --model-family gpt --seeds 0 --dry-run
```

## Data and results

| Recorded data | Conditions | Coverage |
| --- | --- | --- |
| [PD](data/results/PD/) | Three persona formats, three game framings, four memory representations, four fixed opponent policies, and a two-agent setting | Four models × 30 seeds per condition, 10 rounds, 6,000 seed files |
| [EC](data/results/EC/) | Bullet or prose personas, activation probability 0.3 or 0.5, memory of 2 or 4 rounds, feeds of 5 or 10 posts | Four models × 30 paired seeds per comparison, 15 rounds, 960 runs |

Both studies use GPT-5.2, Claude Haiku 4.5, and Gemini 2.5 Flash. The fourth model is DeepSeek V3.2 for PD and DeepSeek V4 Flash for EC.

Results are grouped by design choice, model, condition, and seed. PD also separates interaction settings and opponents. PD files record actions, payoffs, and parsing status. EC files record decisions, interaction targets, messages, reasons, exposure metrics, and run metadata. Distributed decision files omit full prompts and raw model responses.

<details>
<summary>Notes on data formats and network experiments</summary>

- In 1,500 PD files, the directory name identifies the model. In 30 EC metadata files, the `persona_format` field is absent.
- The EC runner also supports network homophily and hub assignment. This release includes the [network inputs](code/EC/inputs/README.md) but no recorded runs for these two experiments.
- The `paper` and `recorded` profiles use different high-homophily networks. Check the [network provenance](code/EC/inputs/networks/homophily/paper_high_assortativity/PROVENANCE.md) before comparing runs.

</details>

## Run new simulations

**Live runs incur API charges.** Complete the installation above, then copy the template for your chosen simulation and fill in the listed variables. You can also set them directly in your environment.

| Guide | Setup command | Required variables |
| --- | --- | --- |
| [PD](code/PD/README.md) | `cp .env.example .env` | `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT_NAME` |
| [EC](code/EC/README.md) | `cp code/EC/.env.example code/EC/.env` | `OPENAI_ENDPOINT`, `OPENAI_API_KEY` |

Choose one example to run from the repository root.

```bash
# PD: compare persona formats against fixed opponents for two rounds.
python code/PD/persona_single_agent.py --seed-count 1 --horizon 2

# EC: run both persona formats with the same seed.
python code/EC/run_experiments.py persona --model-family gpt --seeds 0
```

New runs go to `data/results/generated/` by default. Git ignores this directory, keeping new outputs separate from the recorded results. To customize the paper figures, see the [plotting code](code/plots/).

## Citation

If you use this code or data, please cite our ICLR 2027 paper.

```bibtex
@inproceedings{ye2027butterfly,
  title = {The Butterfly Effect in LLM Social Simulations: From Architecture Sensitivity to Robustness Audits},
  author = {Ye, Jinyi and Cao, Lei and Chen, Ding and Ferrara, Emilio},
  booktitle = {International Conference on Learning Representations},
  volume = {2027},
  year = {2027},
}
```

## License

The source code is released under the [MIT License](LICENSE).

The experimental data and figures are released under the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/).

If you use this repository in your research, please [cite our paper](#citation).
