# 🫁 Lung Cancer Prediction from Survey Answers

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)][live-app]

[live-app]: https://lungcancersurveyanalysis-2890.streamlit.app/

A machine learning project that looks at a person's answers to a short survey and predicts whether they belong to the **lung cancer** group or the **no lung cancer** group. It covers the full path from raw data to a working web app: cleaning, charts, feature engineering, model tuning, honest testing and deployment.

**👉 [Try the live app][live-app]**

<img src="images/app_screenshot.png" alt="The app showing the survey form and a prediction" width="600">

> ⚠️ **This is a learning project, not a medical tool.** It cannot tell anyone whether they have cancer.

## Results at a glance

| Average over 20 different tests | First version | Final version |
|---|---|---|
| **Balanced accuracy** | 74% | **86%** |
| People without cancer found | 53% | 82% |
| People with cancer found | 94% | 90% |

- **Final model:** Naive Bayes with tuned parameters and one new column.
- **Why not plain accuracy?** 86% of the people in the survey have lung cancer, so a model that always says YES is already 86% accurate. Balanced accuracy gives both groups equal weight, and "always YES" gets only 50%.
- **The trade-off:** the final version is much better at finding people without cancer, but it misses a few more people with cancer.

## What the data shows

The survey has 309 rows with age, gender and 13 yes/no questions, such as smoking, coughing and chest pain. After removing 33 duplicates, 276 people remain: 238 with lung cancer and 38 without.

![Lung cancer by number of YES answers](images/total_yes.png)

- **The number of YES answers is the strongest signal.** All 182 people with 7 or more YES answers have lung cancer.
- **Allergy, alcohol and swallowing difficulty** separate the two groups best.
- **Smoking makes almost no difference in this survey**, although it is a leading cause of lung cancer in real life. This is a sign that the data does not represent the real world well.

Read all the insights in [ANALYSIS.md](ANALYSIS.md).

## How it works

1. **Clean the data:** remove duplicates, fix the column names and change text into numbers.
2. **Explore:** use charts to see which answers differ between the two groups.
3. **Create a new column:** `TOTAL_YES` counts how many questions a person answered with YES.
4. **Split fairly:** people with exactly the same answers always stay on the same side of the split, so the model is never tested on someone it has almost seen before.
5. **Tune six models:** Naive Bayes, Logistic Regression, KNN, Decision Tree, SVM and Random Forest.
6. **Test 20 times:** one small test can be won by luck, so every model is tested on 20 different splits.

![Default and tuned settings for each model](images/model_comparison.png)

## Run it on your computer

You need Python 3.11 or newer. Download or clone this repository, open a terminal in its folder and run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser. To explore the notebook, install Jupyter and open it:

```bash
pip install notebook
jupyter notebook Lung_Cancer_Prediction.ipynb
```

## Files in this project

| File | What it is |
|---|---|
| `Lung_Cancer_Prediction.ipynb` | The full project, step by step, with explanations |
| `app.py` | The Streamlit web app |
| `ANALYSIS.md` | The insights from the data and the models |
| `survey lung cancer.csv` | The survey data |
| `requirements.txt` | The Python libraries the project needs |
| `images/` | The charts and the screenshot |
| `.streamlit/config.toml` | Turns on dark mode for the app |

**Built with:** Python, pandas, scikit-learn, Matplotlib, Seaborn and Streamlit

## Limitations

- **The data is small.** Only 38 people in it do not have lung cancer.
- **A simple rule does just as well.** "6 or more YES answers means cancer" gets 88% balanced accuracy, so the model adds little beyond counting the YES answers.
- **Naive Bayes and Logistic Regression are almost tied.** The gap between them is smaller than the normal change from one test to another.
- **The model has not been tested on any other data**, so these scores apply only to this survey.
