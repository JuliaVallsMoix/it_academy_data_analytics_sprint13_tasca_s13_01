# Perceived empathy, support strategies and distress reduction in emotional support conversations

**IT Academy (Barcelona Activa) · Data Analytics · Sprint 13 · Task S13.01**
Author: Júlia Valls Moix

## Objective

In the 1,150 emotional support conversations of the ESConv dataset with a complete final survey, which strategies used by the supporter and which level of perceived empathy are associated with a greater reduction in emotional distress, and does this reduction vary by type of problem?

The aim is to inform the training and quality indicators of those who design or evaluate emotional support conversations, whether delivered by people or by AI.

## Data

**ESConv** (Liu et al., 2021): written emotional support chats in English between a help-seeker and a supporter. Every supporter message is labelled with one of 8 support strategies. Before and after each conversation, the help-seeker rates their distress (1–5), and at the end they also rate the supporter's empathy and the relevance of the support (1–5).

- 1,496 published conversations: 1,300 kept by the authors and 196 discarded.
- 1,150 analysed: the conversations kept by the authors that have a complete final survey.

Source: https://github.com/thu-coai/Emotional-Support-Conversation

> Liu, S., Zheng, C., Demasi, O., Sabour, S., Li, Y., Yu, Z., Jiang, Y., & Huang, M. (2021). Towards emotional support dialog systems. In *Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing* (Vol. 1, pp. 3469–3483). Association for Computational Linguistics. https://doi.org/10.18653/v1/2021.acl-long.269

**License:** the ESConv data are distributed under **CC BY-NC 4.0**. They are used here for non-commercial, educational purposes only, with attribution to the original authors. The CSV files in `dades/` are derived from ESConv and are subject to the same license.

## Repository structure

| Path | Content |
|---|---|
| `*.ipynb` | Notebook with the full analysis (in Catalan) |
| `mi_biblioteca.py` | Reusable functions used by the notebook |
| `dades/` | The 5 CSV tables exported from the notebook and used in Power BI |
| `powerbi/` | Power BI dashboard (`.pbix`), its PDF export and the DAX formulas document |
| `informe/` | Report in scientific-article format (PDF, in Catalan) |
| `presentacio/` | Presentation and speaker script for the defence (in Catalan) |

## Methods

1. Download the two JSON files and convert them into a conversations table and a turns table (43,595 turns).
2. Clean the data: unify speaker, strategy and problem names, and check for duplicates.
3. Exploratory data analysis: distributions, means and strategy shares.
4. Group differences: Kruskal-Wallis and Mann-Whitney tests.
5. Associations: Spearman correlations.
6. Models: hierarchical linear regression (statsmodels), checked against a random forest (scikit-learn) with 5-fold cross-validation.
7. Export to CSV and build an interactive Power BI dashboard with 3 pages.

**Tools:** Python (pandas, numpy, scipy, statsmodels, scikit-learn, matplotlib, seaborn) and Power BI Desktop.

## Main results

- On average, distress falls from 4.07 to 2.07 (a mean reduction of 1.99 points).
- Type of problem: a significant but small difference (Kruskal-Wallis p = 0.0006; maximum difference 0.37 points). Emotion and experience type show no differences.
- Initial distress is the variable most associated with the reduction (Spearman rho = 0.51), followed by the help-seeker's perceptions: in-conversation rating (0.28), empathy (0.27) and relevance (0.26). In these data, the share of each strategy shows very weak correlations (|rho| < 0.1).
- R²: 0.273 with initial distress only; 0.355 after adding perceptions (p < 0.001); 0.362 after adding strategies and conversation features (p = 0.304). The random forest does not outperform the linear regression.

These results are associations from observational data, not causal effects. See the report for the limitations.

## How to run

1. Install Python 3 and the libraries above, for example:
   ```
   pip install pandas numpy scipy statsmodels scikit-learn matplotlib seaborn
   ```
2. Open the notebook from the repository root, so that `mi_biblioteca.py` can be imported and the CSV files are written to `dades/`.
3. Run all cells. The notebook downloads the data directly from the original ESConv repository.
