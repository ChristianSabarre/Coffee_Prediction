# PAPER TEXT FOR GOOGLE DOCS

Copy each block below into your Google Doc. Blocks are in order.
Figure files are in `simple/figures/`. The filename to insert is noted under each
figure caption.

---

## BLOCK 1 — TITLE

```
Predicting Consumer-Perceived Coffee Taste Using Machine Learning Classification Models Based on UC Davis Coffee Center Brewing Data
```

---

## BLOCK 2 — AUTHORS

```
Santos BS – Information Systems De La Salle College of Saint Benilde Manila, Philippines

Sabarre BS – Information Systems De La Salle College of Saint Benilde Manila, Philippines

Franco BS – Information Systems De La Salle College of Saint Benilde Manila, Philippines
```

---

## BLOCK 3 — ABSTRACT

```
Abstract—Coffee flavor is normally measured by trained sensory panels, which are slow and expensive and are not practical for small roasters and cafes. In this paper, machine learning classification models are tested on the UC Davis Coffee Center black coffee dataset to predict the taste descriptors that consumers report. Ten physical and chemical measurements of each brew were used as predictors: brew temperature, pour temperature, 90-second temperature, pH, titratable acidity, total dissolved solids, percent extraction, dose, grind, and brew mass. Five taste descriptors were predicted separately: sour, bitter, sweet, fruit, and citrus. Precision, Recall, F1-score, ROC-AUC, and confusion matrices were used to assess the performance of the following classifiers: Logistic Regression, Random Forest, and Gradient Boosting. For sourness, Gradient Boosting had the highest ROC-AUC (0.651) and all three models had the same F1-score (0.541). Fruit could not be predicted by any model. SHAP analysis showed that brew strength and extraction were the most important measurements and that brew temperature was the least important.
```

---

## BLOCK 4 — KEYWORDS

```
Keywords—coffee taste prediction, machine learning, classification, SHAP, sensory analytics
```

---

## BLOCK 5 — I. INTRODUCTION

```
I. INTRODUCTION

Coffee is one of the most consumed beverages in the world, and flavor is the main thing that separates one specialty coffee from another. The same coffee ordered from two branches of the same chain does not always taste the same. One cup can be sour and another can be flat or bitter, even when the beans are identical. For roasters and cafes, knowing which brewing decisions produce which flavors is directly connected to product quality and to customer satisfaction (Frost et al., 2020).

The standard way to answer that question is a sensory panel, where trained assessors or groups of consumers taste the coffee and describe it. Sensory panels are reliable but they are slow, expensive, and require trained people. Large roasters can afford them. Independent cafes and small roasters, which make up most of the market in the Philippines and elsewhere, cannot run a panel every time they want to change a recipe (Guinard et al., 2023).

At the same time, several properties of a brewed coffee can be measured directly with equipment that many cafes already own. A refractometer gives total dissolved solids, from which percent extraction is computed. A pH meter gives acidity. Dose, grind setting, brew mass, and brewing temperature are recorded by the brewer itself. If these measurements carry enough information about how the coffee tastes, they could be used to screen recipes cheaply before a sensory panel is called in.

Machine learning is useful for this problem because the relationship between brew chemistry and human perception is not a simple straight line, and because explainability methods such as SHAP allow the researcher to check which measurements a model actually depends on instead of assuming it. This second point matters for this study because one previous finding is being re-examined. Batali et al. (2020) found, using analysis of variance, that brew temperature has little effect on the sensory profile when strength and extraction are held constant. That result is surprising, since most brewing guides specify temperature very precisely.

Using the black coffee dataset from the UC Davis Coffee Center, this study assessed machine learning classification models for predicting consumer-perceived taste descriptors from brewing measurements. The study aims to identify which descriptors can be predicted, which measurements drive those predictions, and whether brew temperature or acidity matters more.
```

---

## BLOCK 6 — II. PURPOSE OF THE STUDY

```
II. PURPOSE OF THE STUDY

This study aims to develop and test machine learning models for predicting the taste descriptors that consumers report for drip-brewed black coffee, using only physical and chemical measurements of the brew. It aims to find which taste descriptors can be predicted from brewing measurements and which measurements matter most. The findings may help small roasters and cafes screen recipes at lower cost and may show how machine learning can support sensory research.

A. General Objective

To develop and test machine learning classification models for predicting consumer-perceived taste descriptors of drip-brewed black coffee based on the physical and chemical measurements of each brew from the UC Davis Coffee Center dataset.

B. Specific Objectives

1. Explore the dataset to understand its structure, the distribution of each measurement, the class balance of each taste descriptor, and the relationships among the variables.

2. Preprocess the dataset by handling missing values, deriving titratable acidity, removing variables that would cause data leakage, and scaling the continuous variables.

3. Implement and train machine learning classification models for each of the five taste descriptors.

4. Compare model performance using Precision, Recall, F1-score, ROC-AUC, and Confusion Matrix.

5. Identify the most important measurements contributing to each prediction using SHAP.

6. Determine the best-performing classification model based on the selected evaluation metrics.
```

---

## BLOCK 7 — III. PROBLEM STATEMENT

```
III. PROBLEM STATEMENT

A coffee producer currently cannot tell how a given set of brewing conditions will taste without asking people to drink the coffee. Sensory panels are the accepted method, but they are slow, costly, and out of reach for most small businesses. This makes recipe development a matter of trial and error for the producers who can least afford to waste coffee (Guinard et al., 2023).

At the same time, the properties that can be measured cheaply, such as total dissolved solids, percent extraction, pH, and titratable acidity, are already known to be related to flavor in the sensory literature (Batali et al., 2021). What is not clear is whether those measurements carry enough information for a model to predict what a consumer will actually report tasting.

This study aims to develop and evaluate machine learning classification models for predicting five taste descriptors, namely sour, bitter, sweet, fruit, and citrus, using ten measurements taken from each brew. Logistic Regression, Random Forest, and Gradient Boosting were applied and compared to identify the model with the best and most consistent performance. Each descriptor was treated as a separate binary classification problem, because one cup of coffee can be described using several descriptors at the same time and the labels are not mutually exclusive.

The study also aims to provide hands-on experience with exploratory data analysis, data preprocessing, model development, model evaluation, and model explainability on a real-world dataset. The findings may contribute to the use of machine learning as a low-cost screening tool in coffee quality control.
```

---

## BLOCK 8 — IV. DATASET DESCRIPTION

```
IV. DATASET DESCRIPTION

This study uses the Consumer Preference Data for Black Coffee dataset published on the Dryad Digital Repository by Cotter, Ristenpart, and Guinard of the UC Davis Coffee Center (Cotter et al., 2023). The dataset was collected in a controlled brewing experiment and released under a CC0 public domain license. It was originally gathered for a peer-reviewed study on consumer preference across brew strengths and extraction yields (Cotter et al., 2021), so the measurement protocol is documented rather than assumed.
```

**Table 1. Dataset Information** — make this a 2-column table

| Item | Description |
|---|---|
| Dataset Name | Consumer Preference Data for Black Coffee |
| Publisher | Dryad Digital Repository |
| Original Source | UC Davis Coffee Center, University of California, Davis |
| Authors | Cotter, A. R., Ristenpart, W. D., and Guinard, J.-X. |
| Date Published | January 16, 2023 |
| License | CC0 1.0 Public Domain |
| Machine Learning Task | Binary Classification (five separate targets) |
| Target Variables | Sour, Bitter, Sweet, Fruit, Citrus |
| Number of Predictor Variables | 10 (from 48 available columns) |
| Number of Observations | 3,186 consumer tastings |
| Dataset URL | https://doi.org/10.25338/B8993H |

**Table 2. Variable Categories** — make this a 2-column table

| Category | Variables |
|---|---|
| Temperature | brew temperature, pour temperature, 90-second temperature |
| Acidity | pH, titratable acidity |
| Strength and Extraction | total dissolved solids (TDS), percent extraction |
| Recipe | dose, grind setting, brew mass |
| Target | Sour, Bitter, Sweet, Fruit, Citrus |

```
The data come from a 3x3x3 factorial experiment. Three brew temperatures (87, 90, and 93 degrees Celsius), three levels of total dissolved solids (1.00, 1.25, and 1.50 percent), and three levels of percent extraction (16, 20, and 24 percent) were combined, giving 27 brew conditions. Each condition was brewed six separate times across 18 tasting sessions. A total of 118 consumers tasted the coffees, producing 3,186 individual tastings.

Each row records one consumer tasting one cup. The row contains the design identifiers of the brew, the physical and chemical measurements taken from that brew, and the responses of the consumer. The consumer responses include a 9-point liking score, just-about-right ratings, and 17 binary check-all-that-apply (CATA) descriptors. In a CATA question the consumer is shown a list of taste words and ticks every word that applies to the coffee. Five of those descriptors were used as the target variables in this study.

Each target variable is binary. It takes the value 1 if the consumer ticked that descriptor for that cup, and 0 otherwise. The five descriptors are not mutually exclusive, so one cup can be marked as both sour and citrus by the same person. This is the reason five separate binary classifiers were built instead of one multi-class model.

The researchers chose this dataset because it pairs objective instrument readings with subjective taste labels recorded on the same cups. That combination is exactly what is needed to test whether measurements can stand in for a panel. The dataset also meets the project requirements, since it presents a binary classification problem with relevant predictor variables on a real-world problem.
```

---

## BLOCK 9 — V. EXPLORATORY DATA ANALYSIS (EDA)

```
V. EXPLORATORY DATA ANALYSIS (EDA)

A. Dataset Overview

Before developing the models, the dataset was explored to understand its structure, distribution, and quality. The raw file contains 3,186 rows and 48 columns. No duplicate rows were found.

The structure of the dataset is more layered than the row count suggests. There are 3,186 tastings but only 27 brew conditions, because 118 consumers each tasted the same set of coffees. In addition, each condition was brewed six separate times across the 18 sessions, and a drip brewer does not hit its target exactly every time. Grouping the data by condition and session recovers 162 physically distinct brews. For example, the six batches of condition 87-1.5-24 were all supposed to be the same coffee, but they measured between 1.38 and 1.69 percent TDS and between 21.9 and 26.7 percent extraction.

This layering matters for the rest of the study. The unit of prediction is a brew, while the unit of observation is a tasting. Any evaluation that ignores this would be measuring the wrong thing.

B. Class Distribution
```

**Figure 1. Distribution of the Five Taste Descriptors**
*(insert `simple/figures/fig0_class_balance.png`)*

```
The class distribution shows that every descriptor is a minority class. Sour was reported in 33.9 percent of tastings, bitter in 31.5 percent, sweet in 19.1 percent, citrus in 18.1 percent, and fruit in 15.8 percent. The imbalance is moderate rather than extreme, with the worst case at roughly 5:1.

This imbalance was taken into account when evaluating the models. Weight was given to Precision, Recall, F1-score, and ROC-AUC instead of classification accuracy, because a model that always predicts "not fruit" would already be 84.2 percent accurate while being completely useless. Class weighting was applied during model training rather than resampling the data.

C. Feature Distribution
```

**Figure 2. Distribution of Each Measurement Across the 162 Brews**
*(insert `simple/figures/fig0b_distributions.png`)*

```
The ten predictor variables are single-peaked and well spread out across the 162 brews. Brew temperature ranges from 77.6 to 86.7 degrees Celsius, TDS from 0.93 to 2.29 percent, percent extraction from 13.97 to 36.64 percent, pH from 4.94 to 5.15, and titratable acidity from 3.9 to 10.2 milliliters.

The measured brew temperatures are lower than the target temperatures of 87, 90, and 93 degrees Celsius because the temperature was measured in the brew basket during brewing rather than at the heating element. No extreme or impossible values were found that would suggest a data quality problem.

D. Correlation Analysis
```

**Figure 3. Sourness Rate Against Three Measurements**
*(insert `simple/figures/fig2_signal.png`)*

```
Figure 3 plots the percentage of consumers who reported sourness for each of the 162 brews against three measurements. Total dissolved solids and titratable acidity both track sourness clearly, with correlations of r = 0.56 and r = 0.58. Brew temperature is flat, with a correlation of r = 0.03. This already answers the main question of the study before any model is trained.

The vertical scale of Figure 3 is also important. Even the strongest relationship only moves the proportion of consumers reporting sourness from about 20 percent to about 60 percent. This means brew chemistry shifts how many people taste sourness, but it does not determine what any single person will say.
```

**Figure 4. Correlation Matrix of Predictor Variables**
*(insert `simple/figures/fig1_correlation.png`)*

```
A correlation matrix was computed to explore the relationships among the predictor variables. Dose and TDS are strongly related, which is expected, since putting more coffee into the same amount of water produces a stronger cup. The three temperature readings also move together. Brew mass is negatively related to TDS for the same reason.

At the taste level, the strongest correlations with sourness were dose (r = 0.67), titratable acidity (r = 0.58), brew mass (r = -0.56), TDS (r = 0.56), and percent extraction (r = -0.35). Brew temperature was the weakest at r = 0.03. Bitterness follows a similar pattern, with TDS at r = 0.57 and titratable acidity at r = 0.53. Fruit showed almost no correlation with anything, with the largest value being dose at r = 0.10.

Because several predictors are correlated with each other, regression coefficients would be unstable and hard to interpret. This is why SHAP was used later to measure feature importance instead of simply reading the model coefficients.
```

---

## BLOCK 10 — VI. DATA PREPROCESSING

```
VI. DATA PREPROCESSING

A. Data Cleaning

The dataset was checked for duplicate rows and none were found, so no rows were removed. Missing values were then checked for every column. One column, Titration pH, has 84 missing entries out of 3,186, or 2.6 percent. All other columns are complete, including every column used as a predictor in this study. The dataset documentation attributes these to titration endpoints that were not recorded during the experiment.

Titration pH was dropped rather than imputed. It is a process check on the titration procedure itself, not a property of the coffee, and the value actually needed from the titration, which is the volume of sodium hydroxide used, is complete for every row. No other column has missing values, so no imputation technique was applied.

Extreme values were also examined. The brews at the edges of the design space have unusual TDS and extraction values, but these are real coffees that were measured and served to consumers, not recording errors. They were kept in the dataset, since they cover exactly the range a deployed model would need to handle.

B. Feature Engineering and Variable Selection

Titratable acidity was derived from two existing columns as the difference between the final and initial burette readings. This gives the volume of 0.1 molar sodium hydroxide needed to bring 50 milliliters of coffee to pH 8.2. The derived value matches the volume already recorded in the dataset, which confirms the columns were read correctly.

Both pH and titratable acidity were kept as predictors. They are not interchangeable. pH measures how strong the acids are, while titratable acidity measures how much acid is present. Batali et al. (2021) found that titratable acidity tracks perceived sourness more closely than pH does.

Several columns were deliberately excluded. The Low, Medium, and High design labels and the brewer program code were removed because they identify the factorial cell directly. A model given those columns could look up the average response for that cell instead of learning anything from the chemistry, and those labels would not exist for a new brew. The consumer ID was removed because a model that knows who is tasting is answering a different question. The liking score, purchase intent, and just-about-right ratings were removed because they are recorded at the same moment as the taste descriptors, which would be data leakage.

After this step, 10 predictor variables remained.

C. Feature Encoding

No categorical encoding was required. All ten retained predictors are continuous numeric readings taken from instruments, so no one-hot encoding or label encoding was applied. The five target variables were already binary, coded as 1 if the consumer reported the descriptor and 0 if not.

D. Feature Scaling

The ten predictors are on very different scales, ranging from pH values near 5 to brew masses in the hundreds of grams. For Logistic Regression, all predictors were standardized using StandardScaler so that no variable dominates simply because its numbers are larger. The scaler was fitted on the training set only and then applied to the test set, so no information from the test set leaks into training.

Random Forest and Gradient Boosting are scale-invariant, so they were given the raw values. Both approaches were run inside the same pipeline for a fair comparison.

E. Train-Test Split

The dataset was split into a training set and a test set at an 80:20 ratio using StratifiedGroupKFold with a fixed random_state of 42 for reproducibility. The training set has 2,478 tastings from 21 brew conditions and the test set has 708 tastings from 6 brew conditions. There is zero overlap in brew conditions between the two sets.

Grouping the split by brew condition is essential here and is the reason a plain random split was not used. Because 118 consumers tasted each cup, a plain random 80:20 split would place tastings of the same brew on both sides of the split. The model could then memorize the average response for that specific brew instead of learning anything from the chemistry, and the test score would be far too optimistic.

Stratification was applied so that the positive class ratio stays close between the two sets. For sourness the training set is 33.1 percent positive and the test set is 33.1 percent positive. No synthetic oversampling or undersampling was used, because class imbalance was handled during training through class weighting.
```

---

## BLOCK 11 — VII. METHODOLOGY

```
VII. METHODOLOGY
```

**Figure 5. Machine Learning Workflow**
*(insert `simple/figures/fig0c_workflow.png`)*

```
This study followed an eight-stage machine learning workflow as shown in Figure 5. It started with dataset collection and then Exploratory Data Analysis to check the structure, class distribution, feature distribution, and the relationships among the predictors. Data Preprocessing was performed after this step, including checking for duplicates, handling missing values, deriving titratable acidity, removing leakage variables, and scaling the numerical data.

A grouped and stratified Train-Test Split was then conducted, keeping every brew condition entirely on one side of the split while maintaining the class balance in both sets.

Model Development was then performed. Four models were trained for each of the five taste descriptors, giving 20 fitted models in total:

1. Baseline. A model that always predicts the majority class, which is "not reported". Its ROC-AUC is 0.500 by definition. It is included so that every other result has an honest floor to be compared against.

2. Logistic Regression. A linear model with L2 regularization at C = 0.3. It is simple, fast, and hard to overfit with only ten predictors.

3. Random Forest. An ensemble of 300 decision trees with a maximum depth of 6 and a minimum of 20 samples per leaf (Breiman, 2001). It can capture interactions between variables that a linear model cannot.

4. Gradient Boosting. A histogram-based gradient boosting classifier with 150 iterations, a maximum depth of 3, and a learning rate of 0.05. It is the strongest of the three learners, so if it also fails on a descriptor, the limit is in the data and not in the model.

All models were implemented using the scikit-learn library (Pedregosa et al., 2011). All three real models used balanced class weights. This makes the training process treat the minority class as equally important as the majority class without duplicating or deleting any tastings. This approach was chosen over SMOTE and other oversampling methods because generating synthetic coffee measurements that were never actually brewed is difficult to justify in a physical experiment.

In Model Evaluation, a confusion matrix was built for each model on the held-out test set at a decision threshold of 0.5. Precision, Recall, F1-score, accuracy, and balanced accuracy were computed from that matrix, and ROC-AUC was computed from the predicted probabilities.

ROC-AUC was used as the main metric for comparing models. It does not depend on the choice of threshold, and its no-skill value is 0.500 regardless of how imbalanced the classes are, which makes the five descriptors directly comparable to each other. Accuracy is reported next to the no-information rate, which is the accuracy of always predicting the majority class, because accuracy alone is misleading when prevalence is between 16 and 34 percent.

Two evaluation schemes were used. The main one is the single grouped 80:20 split described in Section VI-E, which is simple to describe and to reproduce. As a robustness check, repeated grouped cross-validation was also run over all 27 brew conditions, using 9 folds repeated 5 times with the brew condition as the grouping key, so that every condition is held out at some point. Results from both are reported in Section VIII.

This was followed by Feature Importance Analysis using SHAP. SHAP was chosen over the impurity-based and permutation importance methods more commonly used with tree models. Impurity-based importance is biased towards variables with many distinct values, and permutation importance becomes unreliable when predictors are correlated, which is the case here, as shown in Section V-D. SHAP is based on Shapley values from cooperative game theory (Shapley, 1953). If the features are treated as players working together to produce a prediction, Shapley values answer how much credit each player deserves. Lundberg and Lee (2017) applied this idea to fitted machine learning models, and the tree-based version used here computes the values exactly. The mean of the absolute SHAP values across the test set gives a ranking of how much each measurement influences the prediction.

Lastly, the Best Model Selection stage compared model performance across the evaluation metrics to decide which model was most appropriate for each descriptor.

An additional analysis was also performed. The 3,186 individual tastings were aggregated up to their 162 physical brews, and ridge regression was used to predict the percentage of consumers who reported each descriptor for each brew. Validation used leave-one-condition-out, where all six batches of one brew condition are held out, the model is trained on the remaining 26 conditions, and the held-out condition is predicted. This is repeated for all 27 conditions.
```

---

## BLOCK 12 — VIII. RESULTS

```
VIII. RESULTS

A. Model Performance
```

**Table 3. Performance Comparison of Machine Learning Models on Sourness**

| Model | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|
| Gradient Boosting | 0.405 | 0.816 | 0.541 | 0.651 |
| Random Forest | 0.405 | 0.816 | 0.541 | 0.649 |
| Logistic Regression | 0.405 | 0.816 | 0.541 | 0.641 |
| Baseline (majority class) | 0.000 | 0.000 | 0.000 | 0.500 |

```
Gradient Boosting performed best on sourness with the highest ROC-AUC (0.651), just ahead of Random Forest (0.649) and Logistic Regression (0.641). All three models achieved the same Precision, Recall, and F1-score.

The identical confusion-matrix metrics are not an error. Every consumer who tasted a given brew is described by the same ten measurements, so a model necessarily outputs one probability for that entire brew. The test set contains only six brew conditions, so there is only a small number of possible confusion matrices. All three models flagged the same four of the six test conditions as sour. This is why ROC-AUC, which uses the predicted probabilities rather than the hard predictions, is the metric that separates the models here.

Recall of 0.816 means the models correctly identified 191 of the 234 test tastings that were actually described as sour, an 82 percent detection rate. Precision of 0.405 means that out of every 100 cups the models flagged as sour, about 41 were actually described that way by the consumer. The models are sensitive but they over-flag.
```

**Table 4. ROC-AUC Across All Five Taste Descriptors**

| Descriptor | Prevalence | Baseline | Logistic Regression | Random Forest | Gradient Boosting |
|---|---|---|---|---|---|
| Sour | 33.9% | 0.500 | 0.641 | 0.649 | 0.651 |
| Bitter | 31.5% | 0.500 | 0.575 | 0.599 | 0.584 |
| Sweet | 19.1% | 0.500 | 0.563 | 0.571 | 0.578 |
| Citrus | 18.1% | 0.500 | 0.556 | 0.558 | 0.560 |
| Fruit | 15.8% | 0.500 | 0.462 | 0.492 | 0.469 |

```
Sourness was the most predictable descriptor at 0.651, followed by bitterness at 0.599. Sweet and citrus were weaker but still above the no-skill line of 0.500.

Fruit could not be predicted at all. Every model scored at or below 0.500, which means the models performed no better than random guessing. This result is reported rather than removed from the study. A pipeline that correctly finds no signal where no signal exists is evidence that the pipeline is working, and the correlation analysis in Section V-D already showed that fruit has almost no relationship with any measurement.

Across all five descriptors, the three models finish within about 0.03 ROC-AUC of each other. A linear model, a bagged ensemble, and a boosted ensemble all landing in the same place suggests the limiting factor is the amount of information in the ten measurements, not the flexibility of the model.
```

**Table 5. Confusion Matrix Results, Logistic Regression**

| Descriptor | TN | FP | FN | TP | Accuracy | No-Info Rate | Balanced Accuracy |
|---|---|---|---|---|---|---|---|
| Sour | 193 | 281 | 43 | 191 | 0.542 | 0.669 | 0.612 |
| Bitter | 186 | 281 | 50 | 191 | 0.532 | 0.660 | 0.595 |
| Sweet | 413 | 154 | 84 | 57 | 0.664 | 0.801 | 0.566 |
| Fruit | 405 | 176 | 93 | 34 | 0.620 | 0.821 | 0.482 |
| Citrus | 381 | 207 | 71 | 49 | 0.607 | 0.831 | 0.528 |

```
Accuracy is below the no-information rate for every descriptor. This looks alarming but it is the expected behavior of a class-weighted model on imbalanced data. Because negative cases outnumber positive cases, a model that actively tries to catch the minority class gives up many true negatives in order to gain a few true positives, and accuracy counts both equally. The accuracy-maximizing model for fruit is the constant prediction "not fruit", which scores 0.821 and detects nothing.

Balanced accuracy, which averages the recall on both classes, gives the same ranking as ROC-AUC. Sour is highest at 0.612 and fruit is the only descriptor below 0.500.
```

**Figure 6. ROC Curves of the Classification Models**
*(insert `simple/figures/fig4_roc.png`)*

```
Figure 6 shows the ROC curves for all five descriptors. The sour curve sits highest and stays above the diagonal chance line across the whole range of thresholds. The fruit curve sits on or below the diagonal, which is the visual form of the same finding reported in Table 4.
```

**Figure 7. Confusion Matrices of the Evaluated Models**
*(insert `simple/figures/fig3_confusion.png`)*

```
Figure 7 shows the confusion matrices for all five descriptors on the held-out test set. The sour matrix shows a model that catches most of the true positives at the cost of many false positives. The fruit matrix shows a model that catches almost nothing, with only 34 of 127 positive cases detected while raising 176 false alarms.
```

```
B. Cross-Validation Check
```

**Table 8. Repeated Grouped Cross-Validation, ROC-AUC (mean plus or minus standard deviation)**

| Descriptor | Logistic Regression | Random Forest | Gradient Boosting |
|---|---|---|---|
| Sour | 0.630 +/- 0.002 | 0.626 +/- 0.003 | 0.618 +/- 0.003 |
| Bitter | 0.601 +/- 0.001 | 0.593 +/- 0.004 | 0.583 +/- 0.003 |
| Sweet | 0.577 +/- 0.003 | 0.572 +/- 0.006 | 0.573 +/- 0.005 |
| Citrus | 0.579 +/- 0.003 | 0.564 +/- 0.004 | 0.553 +/- 0.003 |
| Fruit | 0.488 +/- 0.006 | 0.502 +/- 0.003 | 0.497 +/- 0.007 |

```
A single 80:20 split leaves only six brew conditions in the test set, so the results in Table 4 could depend on which six conditions happened to be held out. To check this, repeated grouped cross-validation was run over all 27 conditions, with 9 folds repeated 5 times and the brew condition used as the grouping key.

Table 8 shows the results. Comparing each model against its own held-out score in Table 4, the two estimates differ by no more than 0.033 ROC-AUC, and the standard deviations across repeats are all below 0.01. The ranking of the descriptors is also unchanged: sour is highest, bitter second, sweet and citrus close behind, and fruit at chance.

This confirms that the conclusions do not depend on the particular split that was drawn. It does not remove the underlying limitation, which is that only 27 brew conditions exist in the entire experiment.
```

```
C. Feature Importance
```

**Figure 8. SHAP Feature Importance Rankings**
*(insert `simple/figures/fig5_shap.png`)*

**Table 6. SHAP Importance Summed by Measurement Family**

| Descriptor | Strength and Extraction | Recipe | Acidity | Temperature |
|---|---|---|---|---|
| Sour | 0.051 | 0.045 | 0.039 | 0.014 |
| Bitter | 0.047 | 0.030 | 0.040 | 0.033 |
| Sweet | 0.046 | 0.035 | 0.027 | 0.016 |
| Citrus | 0.029 | 0.053 | 0.028 | 0.017 |
| Fruit | 0.020 | 0.025 | 0.010 | 0.028 |

```
Figure 8 and Table 6 show the SHAP importance values for the Random Forest models on the held-out brews. The ten measurements were grouped into four families so the results can be read at a glance.

Total dissolved solids was the single most influential measurement for sour, bitter, and sweet. Titratable acidity was second for sour and for bitter. This agrees with the correlation analysis in Section V-D and with the sensory literature, which reports that titratable acidity tracks perceived sourness more closely than pH does (Batali et al., 2021).

The temperature family ranked last for sour, sweet, and citrus, and third for bitter. This supports the earlier finding of Batali et al. (2020) using a completely different method. Their conclusion came from analysis of variance on group means, while this result comes from asking a trained model, with all ten variables competing at the same time, which ones it actually relies on. Two different methods reaching the same answer strengthens the conclusion.

The scope of this finding should be stated clearly. It does not mean brew temperature is unimportant in general. It means that within the range of 87 to 93 degrees Celsius, and with strength and extraction held constant, temperature adds very little predictive information about these five descriptors.

Fruit is the exception, with temperature ranking first. This should not be read as a finding. SHAP explains how a model behaves, not how the world works, and it will still distribute importance among the features even when the model has learned nothing. Because the fruit classifier performs at chance level, its SHAP explanation is describing noise. This is a useful reminder that a model must first demonstrate predictive skill before its explanation means anything.
```

```
D. Predicting the Percentage of Consumers
```

**Table 7. Batch-Level Prediction of Consumer Response Rate**

| Descriptor | R-squared | Mean Absolute Error |
|---|---|---|
| Sour | 0.41 | 9.1 percentage points |
| Bitter | 0.28 | 9.7 percentage points |
| Sweet | 0.19 | 6.4 percentage points |
| Citrus | 0.15 | 7.2 percentage points |
| Fruit | -0.01 | 7.3 percentage points |

**Figure 9. Predicted Against Observed Consumer Percentage**
*(insert `simple/figures/fig6_rate.png`)*

```
A cafe does not need to know whether one specific customer will call a cup sour. It needs to know what fraction of customers will. For this reason the 3,186 individual tastings were aggregated to their 162 physical brews, and the percentage of consumers reporting each descriptor was predicted using ridge regression with leave-one-condition-out validation.

Sourness was predicted with an R-squared of 0.41 and a mean absolute error of 9.1 percentage points. In practical terms, if the model predicts that 40 percent of drinkers will call a cup sour, the true value is usually somewhere between about 31 and 49 percent. This is a moderate predictor. It is good enough to rank candidate recipes by expected sourness, and not good enough to quote an exact percentage.

Fruit again produced a negative R-squared, meaning the model performed worse than simply predicting the average for every brew. This is consistent with every other result for that descriptor.
```

---

## BLOCK 13 — IX. CONCLUSION

```
IX. CONCLUSION

This study aimed to build and test machine learning classification models for predicting five consumer-perceived taste descriptors of drip-brewed black coffee using ten physical and chemical measurements from the UC Davis Coffee Center dataset.

Gradient Boosting had the highest ROC-AUC on sourness (0.651), followed closely by Random Forest (0.649) and Logistic Regression (0.641). Random Forest had the highest ROC-AUC on bitterness (0.599), while Gradient Boosting was best on sweet (0.578) and citrus (0.560). The three models were separated by no more than 0.03 ROC-AUC on any descriptor, which suggests that the amount of information in the measurements, and not the choice of model, is what limits performance.

Fruit could not be predicted by any model, with every ROC-AUC at or below the no-skill value of 0.500. This negative result is consistent across the correlation analysis, the confusion matrices, and the batch-level regression.

Accuracy was below the no-information rate for all five descriptors. This is the expected result of using class-weighted models on imbalanced data, where catching minority cases costs a larger number of true negatives. Balanced accuracy and ROC-AUC give a more meaningful picture of performance here.

The SHAP analysis found that total dissolved solids and percent extraction were the most important measurements for sour, bitter, and sweet, that titratable acidity contributed meaningfully, and that brew temperature contributed the least. This supports the earlier analysis-of-variance finding of Batali et al. (2020) using a predictive method instead of an inferential one.

When the tastings were aggregated to the level of a physical brew, the percentage of consumers reporting sourness was predicted with an R-squared of 0.41 and a mean error of 9.1 percentage points. This aggregated form is the more useful output for a coffee business, since it answers what fraction of customers will perceive a given flavor rather than what one individual will say.

These results show that machine learning can use routine brewing measurements to support early screening of coffee recipes. The model could be used as a decision-support tool in a roastery or cafe quality-control workflow, where the brewer logs measurements that many already take and the system returns expected consumer response rates, allowing recipes to be ranked before a sensory panel is called in.

A further point explains why the ROC-AUC values are modest in absolute terms. The ten predictors describe the cup, but they say nothing about the person drinking it. Two consumers given the identical cup often disagree, and no model built only from brew measurements can predict that disagreement. To estimate how large this effect is, the observed spread in sourness rates across brew conditions was compared with the spread expected from sampling alone, since each condition was rated by a limited number of consumers. After removing that sampling noise, the remaining real spread implies that a model with perfect knowledge of every brew's true sourness rate would still reach an ROC-AUC of only about 0.64. The observed 0.651 is therefore close to what is achievable from brew chemistry alone. The same calculation gives roughly 0.61 for bitter, 0.57 for sweet, and 0.59 for citrus. For fruit the estimate is 0.53 and a permutation test could not distinguish the spread from random variation (p = 0.27), which is consistent with every other fruit result in this study.

The study has several limitations. The experiment used one medium-roast washed Honduran coffee, one commercial drip brewer, and a mostly college-age Californian consumer panel, so the results should not be assumed to transfer to espresso, to other coffee origins, or to other populations. Only 27 brew conditions exist, so the test set contains six conditions and the estimates carry real uncertainty, although the cross-validation check in Section VIII-B showed the conclusions are stable. The estimate of the achievable ceiling described above depends on the assumption that consumer responses to the same brew are independent, which is reasonable here because each consumer tasted each cup once.

Further research could include consumer covariates so that predictions can be personalized beyond a population average, extension to other roast levels and coffee origins to test whether the aromatic descriptors become predictable, threshold tuning and hyperparameter optimization, and validation on a separate brewing experiment.
```

---

## BLOCK 14 — X. AI-TOOL USAGE DISCLAIMER

```
X. AI-TOOL USAGE DISCLAIMER

AI tools were used to support the implementation of this study. Claude was used to help write and debug the Python analysis code, to help structure the Jupyter Notebook, and to troubleshoot programming errors such as library and environment issues. AI assistance was also used to review the manuscript for grammar and clarity.

AI tools were not used to generate, alter, or fabricate any data or result. Every number and figure reported in this paper is computed by the accompanying notebook from the public Dryad dataset, and reproduces exactly on a rerun because all random seeds are fixed. The researchers selected the dataset, defined the research questions, made every analytical decision, interpreted all results, and are able to explain and defend any part of this work.
```

---

## BLOCK 15 — XI. REFERENCES

```
XI. REFERENCES

Batali, M. E., Cotter, A. R., Frost, S. C., Ristenpart, W. D., & Guinard, J.-X. (2021). Titratable acidity, perceived sourness, and liking of acidity in drip brewed coffee. ACS Food Science & Technology, 1(4), 559-569.

Batali, M. E., Ristenpart, W. D., & Guinard, J.-X. (2020). Brew temperature, at fixed brew strength and extraction, has little impact on the sensory profile of drip brew coffee. Scientific Reports, 10, Article 16450.

Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32. https://doi.org/10.1023/A:1010933404324

Cotter, A. R., Batali, M. E., Ristenpart, W. D., & Guinard, J.-X. (2021). Consumer preferences for black coffee are spread over a wide range of brew strengths and extraction yields. Journal of Food Science, 86(1), 194-205.

Cotter, A. R., Ristenpart, W. D., & Guinard, J.-X. (2023). Consumer preference data for black coffee [Data set]. Dryad Digital Repository. https://doi.org/10.25338/B8993H

Frost, S. C., Ristenpart, W. D., & Guinard, J.-X. (2020). Effects of brew strength, brew yield, and roast on the sensory quality of drip brewed coffee. Journal of Food Science, 85(8), 2530-2543.

Guinard, J.-X., Frost, S., Batali, M., Cotter, A., Lim, L. X., & Ristenpart, W. D. (2023). A new Coffee Brewing Control Chart relating sensory properties and consumer liking to brew strength, extraction yield, and brew ratio. Journal of Food Science, 88(5), 2168-2177.

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. In Advances in Neural Information Processing Systems 30 (pp. 4765-4774).

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825-2830.

Shapley, L. S. (1953). A value for n-person games. In Contributions to the Theory of Games, Volume II (pp. 307-318). Princeton University Press. https://doi.org/10.1515/9781400881970-018
```
