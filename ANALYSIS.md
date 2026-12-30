# Lung Cancer Survey: Analysis and Insights

This document explains what I found in the survey data and what I learned from training the models. The full code is in [`Lung_Cancer_Prediction.ipynb`](Lung_Cancer_Prediction.ipynb).

> ⚠️ This is a learning project, not a medical tool. It must not be used to diagnose anyone.

## Summary

- **The number of YES answers is the strongest signal.** All 182 people with 7 or more YES answers have lung cancer.
- **The best model is a tuned Naive Bayes** with 86% balanced accuracy, up from 74% for the basic version.
- **Accuracy is misleading here.** 86% of the people have lung cancer, so a model that always says YES is already 86% accurate.
- **A simple rule works just as well.** "6 or more YES answers means cancer" gets 88% balanced accuracy.
- **The survey does not represent the real world.** For example, smoking makes almost no difference in it.

## 1. The data

| | |
|---|---|
| Rows in the file | 309 |
| Exact duplicate rows removed | 33 |
| Rows used | 276 |
| With lung cancer | 238 (86%) |
| Without lung cancer | 38 (14%) |
| Missing values | 0 |
| Information per person | Age, gender and 13 yes/no questions |

![Most people in the survey have lung cancer](images/cancer_balance.png)

## 2. Insights from the data

### Some answers separate the two groups much better than others

![Gap between the two groups for every question](images/answer_gaps.png)

| Question | Said YES, with cancer | Said YES, without cancer | Gap (points) |
|---|---|---|---|
| Allergy | 61% | 13% | 48 |
| Alcohol | 61% | 18% | 43 |
| Swallowing difficulty | 52% | 13% | 39 |
| Shortness of breath | 64% | 55% | 9 |
| Smoking | 55% | 50% | 5 |

Smoking is a leading cause of lung cancer in real life, but it has the smallest gap here. This is a warning about how the data was collected, not a finding about smoking.

### Counting the YES answers tells us the most

![Lung cancer by number of YES answers](images/total_yes.png)

I created one new column, `TOTAL_YES`, which counts how many of the 13 questions were answered with YES. Its correlation with lung cancer is **0.60**. The best original column, allergy, has only 0.33.

### Many people gave exactly the same answers

221 of the 276 people have the same gender and the same 13 answers as someone else in the data. With a normal random split, the model would be tested on people it has almost seen before. I kept these look-alikes on the same side of every split, so the scores are more honest.

## 3. Insights from the models

I compared six models. Each one was tested on 20 different splits of the data and tuned again inside every split.

![Default and tuned settings for each model](images/model_comparison.png)

| Tuned model | Balanced accuracy | Cancer found | No-cancer found | Accuracy |
|---|---|---|---|---|
| **Naive Bayes** | **86%** | 90% | 82% | 89% |
| Logistic Regression | 84% | 86% | 82% | 86% |
| Random Forest | 82% | 88% | 76% | 87% |
| Decision Tree | 82% | 83% | 81% | 83% |
| SVM | 80% | 89% | 72% | 87% |
| KNN | 74% | 95% | 52% | 90% |

*Balanced accuracy is the average of "cancer found" and "no-cancer found". Always saying YES gets 50%.*

### How Naive Bayes improved

| Version | Balanced accuracy | Cancer found | No-cancer found |
|---|---|---|---|
| Original columns, no parameters | 74% | 94% | 53% |
| With the `TOTAL_YES` column | 78% | 94% | 62% |
| With tuned parameters | **86%** | 90% | **82%** |

The best parameters were:

- **`priors=[0.4, 0.6]`**: the model starts almost neutral instead of assuming that 86% of people have cancer.
- **`var_smoothing=1`**: the model does not trust small patterns too much, which matters with so little data.

![Scores for every combination of Naive Bayes parameters](images/naive_bayes_tuning.png)

**The price:** the tuned model finds 90% of the people with cancer instead of 94%. In a real medical tool, a missed cancer is the more serious mistake, so this trade-off would need a doctor's opinion.

### What the model uses

![What the model learned from each column](images/model_learned.png)

`TOTAL_YES` is about twice as useful as any other column. Alcohol, allergy and swallowing difficulty come next.

## 4. How much can we trust this?

- **The top two models are almost tied.** Scores move by about 9 points from one split to another, which is more than the gap between Naive Bayes and Logistic Regression. With different random splits (from an older scikit-learn version), both scored 87%.
- **The simple counting rule scores 88%.** I chose the number 6 after looking at the data, so that score is a little flattering. Still, it shows that machine learning adds very little beyond counting YES answers.
- **There are only 38 people without lung cancer.** A few different people could change the results.
- **The scores only apply to this survey.** The model was never tested on data from another source.
- **A link is not a cause.** More allergies in the cancer group does not mean that allergies cause cancer.

## 5. What I would do next

1. Collect more data, especially from people without lung cancer.
2. Test the model on data from a different source.
3. Ask a medical expert which mistake is worse, and adjust the model to match.

## Run the project

```bash
pip install -r requirements.txt
streamlit run app.py
```
