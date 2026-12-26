# Estimating biological aging for people who were never tested

My part of a four-person data science capstone at Arizona State University (DAT 490, Spring 2026).

Telomeres are the caps on the ends of chromosomes. They tend to get shorter with age, so their length is used as a marker of aging. The CDC's national health survey (NHANES) measured them only in 1999-2002. **I led Phase 2: use the people who were measured to estimate telomere length for the people who were not.**

![From 5,801 training samples to 57,931 predictions](figures/results_fig4_sample_coverage.png)

## The tradeoff I tested

More health measures could make a better model, but every extra measure drops people who are missing it. So I built two Elastic Net models:

| | Model A | Model B |
|---|---|---|
| Health and background measures used | 19 | 9 |
| Survey records it could score | 44,478 | 57,931 |
| R² (share of variation explained) | 0.201 | 0.183 |
| RMSE (typical miss) | 0.232 | 0.234 |

**Finding:** the simpler model scored about 13,000 more records and lost very little accuracy.

![Predicted telomere length by age group](figures/results_fig2_telomere_by_age.png)

In both models, predicted telomere length falls steadily with age, which matches what is known about telomeres.

## Method

1. Replaced survey codes such as 77, 99 and 888 ("refused", "don't know") with missing values
2. Split the measured group 70/30 into training and test sets
3. Chose the Elastic Net settings with 5-fold cross-validation
4. Scored the wider survey and compared results by age, income and race/ethnicity

## Limits

- The models explain only about 20% of the variation. They can show group patterns, not one person's telomere length.
- They learned from 1999-2002 data and assume the same patterns hold in other years.
- Age is one of the inputs, so the age chart is a sanity check, not a discovery.
- The scaler was fitted before the train/test split. It should be fitted on the training set only.

## Files

| File | What it is |
|---|---|
| `Pilers_eda.py` | Cleaning, exploration, both models and predictions |
| `Pilers_results.py` | Summary charts |
| `figures/` | All charts |

The combined NHANES file is too large to include. The scripts that build it are in the [team repository](https://github.com/electronic-memory-44/telomere-project-dat490).

## Team

Kenton Ward (project design and combined dataset), Kenzie Markley (Phase 1 model and the cleaning rules I reused), Pilers Aldo (Phase 2, this repo), Ty Niskanen (Phase 3 clustering).
