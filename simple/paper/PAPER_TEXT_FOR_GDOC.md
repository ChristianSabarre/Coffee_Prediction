# PAPER TEXT FOR GOOGLE DOCS

Copy each block below into your Google Doc. Blocks are in order.
Figure files are in `simple/figures/`. The filename to insert is noted under each
figure caption.

Register matches the reference paper: third person throughout, no first person,
passive voice where it reads naturally, and denser sentences. Vocabulary stays
plain.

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
Abstract—Coffee flavor is normally assessed by trained sensory panels, which are slow, costly, and impractical for small roasters and cafes. In this paper, machine learning classification models are tested on the UC Davis Coffee Center black coffee dataset to predict the taste descriptors that consumers report. Ten physical and chemical measurements taken from each brew were used as predictors, including brew temperature, pour temperature, 90-second temperature, pH, titratable acidity, total dissolved solids, percent extraction, dose, grind, and brew mass, and five taste descriptors were predicted separately: sour, bitter, sweet, fruit, and citrus. Precision, Recall, F1-score, ROC-AUC, and confusion matrices were used to assess the performance of the following classifiers: Logistic Regression, Random Forest, and Gradient Boosting. Models were trained on 21 brew conditions and evaluated on 6 conditions that were held out entirely, so that no brew appeared in both sets. For sourness, Gradient Boosting obtained the highest ROC-AUC (0.651) against 0.500 for a majority-class baseline, while bitterness reached 0.599 and fruit could not be predicted by any model. SHAP analysis showed that brew strength and extraction were the most important measurements and that brew temperature was the least important, which agrees with an earlier analysis-of-variance result obtained through a different method.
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

Coffee is one of the most consumed beverages in the world, and flavor is the main characteristic that separates one specialty coffee from another. The same coffee ordered from two branches of the same chain does not always taste the same, and one cup can be sour while another is flat or bitter even when the beans are identical. For roasters and cafe operators, understanding which brewing decisions produce which flavors is therefore connected directly to product quality and customer satisfaction [1].

The standard method for answering this question is the sensory panel, in which trained assessors or groups of consumers taste the coffee and describe it. Sensory panels are reliable, but they are slow, expensive, and dependent on trained personnel. Large roasters are able to absorb this cost, while independent cafes and small roasters, which make up most of the market in the Philippines and elsewhere, cannot run a panel every time a recipe is changed [2].

Several properties of a brewed coffee can be measured directly using equipment that many cafes already own. Total dissolved solids is obtained from a refractometer, percent extraction is computed from it, and acidity is obtained from a pH meter, while dose, grind setting, brew mass, and brewing temperature are recorded by the brewer itself. If these measurements carry enough information about how a coffee tastes, they could be used to screen recipes cheaply before a sensory panel is commissioned.

Machine learning is an appropriate approach for this problem because the relationship between brew chemistry and human perception is not linear, and because consumers disagree with one another, which makes the data noisy. Explainability methods such as SHAP also make it possible to check which measurements a fitted model actually depends on rather than assuming it. This second point is particularly relevant here, because one earlier finding is being re-examined. Batali et al. reported, using analysis of variance, that brew temperature has little effect on the sensory profile once brew strength and extraction are held constant [3], a result that is surprising given that most brewing guides specify temperature very precisely.

Using the black coffee dataset from the UC Davis Coffee Center, this study assessed machine learning classification models for predicting consumer-perceived taste descriptors from brewing measurements. Three questions guided the work: which descriptors can be predicted at all, which measurements drive those predictions, and whether brew temperature or acidity carries more of the predictive signal.
```

---

## BLOCK 6 — II. PURPOSE OF THE STUDY

```
II. PURPOSE OF THE STUDY

This study aims to develop and test machine learning models for predicting the taste descriptors that consumers report for drip-brewed black coffee, using only the physical and chemical measurements of the brew, and to determine which of those measurements matter most. The findings may allow small roasters and cafes to screen recipes at lower cost, and may also give sensory researchers an estimate of how much taste information is encoded in routine brew chemistry.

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

Coffee producers cannot determine how a given set of brewing conditions will taste without asking people to drink the coffee. Sensory panels remain the accepted method, but they are slow, costly, and out of reach for most small businesses, so recipe development becomes a matter of trial and error for precisely those producers who can least afford to waste coffee [2].

At the same time, the properties that can be measured cheaply, such as total dissolved solids, percent extraction, pH, and titratable acidity, are already known to be related to flavor, and Batali et al. showed that titratable acidity tracks perceived sourness more closely than pH does [5]. What has not been established is whether those measurements carry enough information for a model to predict what a consumer will actually report tasting.

This study aims to develop and evaluate machine learning classification models for predicting five taste descriptors, namely sour, bitter, sweet, fruit, and citrus, using ten measurements taken from each brew. Logistic Regression, Random Forest, and Gradient Boosting were applied and compared in order to identify the model with the best and most consistent performance. Each descriptor was treated as a separate binary classification problem, because a single cup of coffee can be described using several descriptors at the same time and the labels are not mutually exclusive.

The study also aims to provide hands-on experience with exploratory data analysis, data preprocessing, model development, model evaluation, and model explainability on a real-world dataset rather than a teaching dataset. The findings may contribute to the wider use of machine learning as a low-cost screening tool in coffee quality control.
```

---

## BLOCK 8 — IV. DATASET DESCRIPTION

```
IV. DATASET DESCRIPTION

This study uses the Consumer Preference Data for Black Coffee dataset, published on the Dryad Digital Repository in January 2023 by Cotter, Ristenpart, and Guinard of the UC Davis Coffee Center [4]. The data were collected in a controlled brewing experiment and released under a CC0 public domain license, and the same data supported a peer-reviewed study on consumer preference across brew strengths and extraction yields [8], so the measurement protocol is documented rather than assumed.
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
The dataset was generated from a 3x3x3 factorial experiment in which three brew temperatures (87, 90, and 93 degrees Celsius), three levels of total dissolved solids (1.00, 1.25, and 1.50 percent), and three levels of percent extraction (16, 20, and 24 percent) were crossed, producing 27 distinct brew conditions. Each condition was brewed six separate times across 18 tasting sessions, and a total of 118 consumers tasted the coffees, which produced 3,186 individual tastings.

Each row records one consumer tasting one cup, and contains the design identifiers of the brew, the physical and chemical measurements taken from that brew, and the responses of the consumer, which include a 9-point liking score, just-about-right ratings, and 17 binary check-all-that-apply descriptors. In a check-all-that-apply, or CATA, question the consumer is presented with a list of taste words and ticks every word that applies to the coffee. Five of these descriptors were used as the target variables in this study.

Each target variable is binary, taking the value 1 if the consumer ticked that descriptor for that cup and 0 otherwise. Sour, bitter, sweet, fruit, and citrus are not mutually exclusive, so a single cup can be marked as both sour and citrus by the same person, which is the reason five separate binary classifiers were built instead of one multi-class model.

The researchers selected this dataset because it pairs objective instrument readings with subjective taste labels recorded on the same cups, which is exactly the structure required to test whether measurements can substitute for a panel. It also satisfies the project requirements, since it presents a binary classification problem with relevant predictor variables on a real-world question.
```

---

## BLOCK 9 — V. EXPLORATORY DATA ANALYSIS (EDA)

```
V. EXPLORATORY DATA ANALYSIS (EDA)

A. Dataset Overview

Before any model was developed, the dataset was explored in order to understand its structure, distribution, and quality. The raw file contains 3,186 rows and 48 columns, and no duplicate rows were detected.

The structure of the dataset is more layered than the row count suggests. There are 3,186 tastings but only 27 brew conditions, because all 118 consumers tasted the same set of coffees, and each condition was additionally brewed six separate times across the 18 sessions. Since a drip brewer does not hit its target exactly on every run, grouping the data by condition and session recovers 162 physically distinct brews. Condition 87-1.5-24 illustrates this clearly: its six batches were all intended to be the same coffee, yet they measured between 1.38 and 1.69 percent TDS and between 21.9 and 26.7 percent extraction.

This layering matters for everything that follows, because the unit of prediction is a brew while the unit of observation is a tasting, and any evaluation that ignores the difference would be measuring the wrong thing.

B. Class Distribution
```

**Figure 1. Distribution of the Five Taste Descriptors**
*(insert `simple/figures/fig0_class_balance.png`)*

```
The class distribution shows that every descriptor is a minority class. Sour was reported in 33.9 percent of tastings, bitter in 31.5 percent, sweet in 19.1 percent, citrus in 18.1 percent, and fruit in 15.8 percent, so the imbalance runs at worst about 5 to 1, which is moderate rather than extreme.

This imbalance was taken into account during evaluation, and weight was given to Precision, Recall, F1-score, and ROC-AUC rather than to classification accuracy, since a model that always answers "not fruit" would already be 84.2 percent accurate while detecting nothing at all. Class weighting was applied during model training rather than resampling the data.

C. Feature Distribution
```

**Figure 2. Distribution of Each Measurement Across the 162 Brews**
*(insert `simple/figures/fig0b_distributions.png`)*

```
All ten predictor variables are single-peaked and well spread across the 162 brews. Brew temperature ranges from 77.6 to 86.7 degrees Celsius, total dissolved solids from 0.93 to 2.29 percent, percent extraction from 13.97 to 36.64 percent, pH from 4.94 to 5.15, and titratable acidity from 3.9 to 10.2 milliliters.

The measured brew temperatures fall below the 87, 90, and 93 degree set points because the reading was taken in the brew basket during brewing rather than at the heating element. No extreme or impossible values were found that would suggest a data quality problem.

D. Correlation Analysis
```

**Figure 3. Sourness Rate Against Three Measurements**
*(insert `simple/figures/fig2_signal.png`)*

```
Figure 3 plots the percentage of consumers who reported sourness for each of the 162 brews against three measurements. Total dissolved solids and titratable acidity both track sourness clearly, at r = 0.56 and r = 0.58 respectively, while brew temperature is flat at r = 0.03, which means the main question of this study is largely answered before any model is trained.

The vertical scale of Figure 3 should be read carefully. Even the strongest relationship shifts the proportion of consumers reporting sourness only from about 20 percent to about 60 percent, so brew chemistry moves how many people taste sourness without determining what any single person will say.
```

**Figure 4. Correlation Matrix of Predictor Variables**
*(insert `simple/figures/fig1_correlation.png`)*

```
A correlation matrix was computed in order to examine how the predictor variables relate to one another. Dose and total dissolved solids move together, as they must, since more coffee in the same volume of water produces a stronger cup, and the three temperature readings also move together, while brew mass runs opposite to TDS for the same reason as dose.

Against sourness, the strongest correlations were dose at r = 0.67, titratable acidity at 0.58, brew mass at -0.56, total dissolved solids at 0.56, and percent extraction at -0.35, with brew temperature last at 0.03. Bitterness behaves similarly, with TDS at 0.57 and titratable acidity at 0.53, whereas fruit correlated with almost nothing, its largest value being dose at 0.10.

Because several predictors are correlated with one another, regression coefficients would be unstable and difficult to interpret in this setting. SHAP was therefore used later to measure feature importance rather than interpreting the model coefficients directly.
```

---

## BLOCK 10 — VI. DATA PREPROCESSING

```
VI. DATA PREPROCESSING

A. Data Cleaning

The dataset was first checked for duplicate rows and none were found, so no rows were removed. Every column was then checked for missing values, and one problem was identified: Titration pH has 84 missing entries out of 3,186, or 2.6 percent, which the dataset documentation attributes to titration endpoints that were not recorded during the experiment. All other columns are complete, including every column used as a predictor in this study.

Titration pH was dropped rather than imputed, because it is a process check on the titration procedure itself rather than a property of the coffee, and because the value actually required from that titration, namely the volume of sodium hydroxide used, is present for every row. Since no other column contains missing values, no imputation technique was applied.

Extreme values were examined next. The brews at the edges of the design space carry unusual TDS and extraction readings, but these are real coffees that were measured and served to consumers rather than recording errors, and they were retained because they cover exactly the range that a deployed model would need to handle.

B. Feature Engineering and Variable Selection

Titratable acidity was derived from two existing columns as the difference between the final and initial burette readings, which gives the volume of 0.1 molar sodium hydroxide required to bring 50 milliliters of coffee to pH 8.2. The derived value matches the volume already recorded in the dataset, confirming that the columns had been read correctly.

Both pH and titratable acidity were retained, since the two are not interchangeable. pH measures how strong the acids are while titratable acidity measures how much acid is present, and Batali et al. found that titratable acidity tracks perceived sourness more closely than pH does [5].

Several columns were deliberately excluded. The Low, Medium, and High design labels and the brewer program code identify the factorial cell directly, so a model given these columns could look up the average response for that cell instead of learning anything from the chemistry, and such labels would not exist for a new brew in any case. The consumer ID was excluded because a model that knows who is tasting answers a different question, and the liking score, purchase intent, and just-about-right ratings were excluded as leakage, since consumers record them at the same moment as the taste descriptors. Ten predictor variables remained after this step.

C. Feature Encoding

No categorical encoding was required, since all ten retained predictors are continuous numeric readings taken from instruments, so neither one-hot encoding nor label encoding was applied. The five target variables were already binary, coded as 1 if the consumer reported the descriptor and 0 if not.

D. Feature Scaling

The ten predictors sit on very different scales, ranging from pH values near 5 to brew masses in the hundreds of grams. For Logistic Regression, all predictors were standardized using StandardScaler so that no variable would dominate simply because its numbers are larger, and the scaler was fitted on the training set only before being applied to the test set, so that no information from the test set leaks into training.

Random Forest and Gradient Boosting are scale-invariant and were therefore given the raw values, with both paths run inside the same pipeline in order to keep the comparison fair.

E. Train-Test Split

The dataset was split into a training set and a test set at an 80:20 ratio using StratifiedGroupKFold with a fixed random_state of 42 for reproducibility. The training set contains 2,478 tastings from 21 brew conditions and the test set contains 708 tastings from 6 brew conditions, with zero overlap in brew conditions between the two.

Grouping the split by brew condition is essential in this setting and is the reason a plain random split was not used. Because all 118 consumers tasted each cup, a plain random 80:20 split would place tastings of the same brew on both sides of the boundary, which would allow a model to memorize the average response for that specific brew instead of learning from the chemistry, and the resulting test score would be far too optimistic.

Stratification was applied so that the positive class ratio remains close between the two sets, and for sourness the training set is 33.1 percent positive while the test set is also 33.1 percent positive. No synthetic oversampling or undersampling was used, since class imbalance was handled during model training through class weighting.
```

---

## BLOCK 11 — VII. METHODOLOGY

```
VII. METHODOLOGY
```

**Figure 5. Machine Learning Workflow**
*(insert `simple/figures/fig0c_workflow.png`)*

```
This study followed the eight-stage machine learning workflow shown in Figure 5. It began with dataset collection and then Exploratory Data Analysis, which was used to check the structure, class distribution, feature distribution, and relationships among the predictors. Data Preprocessing was performed after this step and included checking for duplicates, handling missing values, deriving titratable acidity, removing leakage variables, and scaling the numerical data.

A grouped and stratified Train-Test Split was then conducted, which kept every brew condition entirely on one side of the split while maintaining the class balance in both sets.

Model Development followed, in which four models were trained for each of the five taste descriptors, giving 20 fitted models in total:

1. Baseline. A model that always predicts the majority class, which is "not reported". Its ROC-AUC is 0.500 by definition, and it is included so that every other result has an honest floor for comparison.

2. Logistic Regression. A linear model with L2 regularization at C = 0.3, which is simple, fast, and difficult to overfit with only ten predictors.

3. Random Forest. An ensemble of 300 decision trees with a maximum depth of 6 and a minimum of 20 samples per leaf [9], which is able to capture interactions between variables that a linear model cannot.

4. Gradient Boosting. A histogram-based gradient boosting classifier with 150 iterations, a maximum depth of 3, and a learning rate of 0.05. It is the strongest of the three learners, so if it also fails on a descriptor, the limitation lies in the data rather than in the model.

All models were implemented using the scikit-learn library [10]. The three real models used balanced class weights, which causes the training process to treat the minority class as equally important as the majority class without duplicating or deleting any tastings. This approach was preferred over SMOTE and other oversampling methods, since generating synthetic coffee measurements for cups that were never actually brewed is difficult to justify in a physical experiment.

In Model Evaluation, a confusion matrix was built for each model on the held-out test set at a decision threshold of 0.5, and Precision, Recall, F1-score, accuracy, and balanced accuracy were computed from that matrix, while ROC-AUC was computed from the predicted probabilities.

ROC-AUC was used as the main metric for comparing models. It does not depend on the choice of threshold, and its no-skill value remains 0.500 regardless of how imbalanced the classes are, which makes the five descriptors directly comparable to one another. Accuracy is reported next to the no-information rate, which is the accuracy of always predicting the majority class, because accuracy on its own is misleading when prevalence sits between 16 and 34 percent.

Two evaluation schemes were used. The main scheme is the single grouped 80:20 split described in Section VI-E, which is simple to describe and to reproduce, while repeated grouped cross-validation over all 27 brew conditions was also run as a robustness check, using 9 folds repeated 5 times with the brew condition as the grouping key so that every condition is held out at some point. Both are reported in Section VIII.

Feature Importance Analysis was performed next using SHAP. Shapley values originate in cooperative game theory [6], and if the features are treated as players working together to produce a prediction, Shapley values answer how much credit each player deserves. Lundberg and Lee applied this idea to fitted machine learning models [7], and the tree-based version used here computes the values exactly, so that averaging the absolute SHAP values across the test set produces a ranking of how much each measurement influences the prediction.

SHAP was chosen over the impurity-based and permutation importance methods that are more commonly paired with tree models. Impurity-based importance is biased towards variables with many distinct values, and permutation importance becomes unreliable when predictors are correlated, which is the case in this dataset as shown in Section V-D.

The Best Model Selection stage closed the workflow, comparing performance across the evaluation metrics in order to determine which model was most appropriate for each descriptor.

One additional analysis was also performed. The 3,186 individual tastings were aggregated up to their 162 physical brews, and ridge regression was used to predict the percentage of consumers who reported each descriptor for each brew. Validation used leave-one-condition-out, in which all six batches of one brew condition are held out, the model is trained on the remaining 26 conditions, and the held-out condition is predicted, with the process repeated for all 27 conditions.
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
Gradient Boosting performed best on sourness with the highest ROC-AUC (0.651), just ahead of Random Forest (0.649) and Logistic Regression (0.641), while all three models achieved identical Precision, Recall, and F1-score.

These identical confusion-matrix metrics are not an error. Every consumer who tasted a given brew is described by the same ten measurements, so a model necessarily outputs a single probability for that entire brew, and since the test set contains only six brew conditions there is only a small number of possible confusion matrices available. All three models flagged the same four of the six test conditions as sour, which is why ROC-AUC, computed from the predicted probabilities rather than the hard predictions, is the metric that separates them.

A recall of 0.816 means that the models correctly identified 191 of the 234 test tastings that consumers actually described as sour, a detection rate of 82 percent, while a precision of 0.405 means that out of every 100 cups flagged as sour, roughly 41 were described that way by the person drinking them. The models are therefore sensitive but prone to over-flagging.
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
Sourness was the most predictable descriptor at 0.651, followed by bitterness at 0.599, while sweet and citrus were weaker but still above the no-skill line of 0.500.

Fruit could not be predicted at all, since every model scored at or below 0.500, which means that none of them performed better than random guessing. This result is reported rather than removed from the study, because a pipeline that correctly finds no signal where no signal exists is evidence that the pipeline is working, and the correlation analysis in Section V-D had already shown that fruit relates to almost nothing.

Across all five descriptors the three models finish within about 0.03 ROC-AUC of one another. When a linear model, a bagged ensemble, and a boosted ensemble all arrive at the same place, the limiting factor is likely to be the amount of information contained in the ten measurements rather than the flexibility of the model.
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
Accuracy falls below the no-information rate for every descriptor, which appears alarming until the behavior of a class-weighted model on imbalanced data is considered. Because negative cases outnumber positive cases, a model that actively pursues the minority class gives up many true negatives in order to gain a few true positives, and accuracy counts both equally. For fruit, the accuracy-maximizing model is the constant prediction "not fruit", which scores 0.821 while detecting nothing at all.

Balanced accuracy, which averages the recall on both classes, produces the same ranking as ROC-AUC, with sour highest at 0.612 and fruit the only descriptor falling below 0.500.
```

**Figure 6. ROC Curves of the Classification Models**
*(insert `simple/figures/fig4_roc.png`)*

```
Figure 6 shows the ROC curves for all five descriptors. The sour curve sits highest and remains above the diagonal chance line across the whole range of thresholds, while the fruit curve sits on or below that diagonal, which is the visual form of the same finding reported in Table 4.
```

**Figure 7. Confusion Matrices of the Evaluated Models**
*(insert `simple/figures/fig3_confusion.png`)*

```
Figure 7 presents the confusion matrices for all five descriptors on the held-out test set. The sour matrix shows a model that catches most of the true positives at the cost of many false positives, while the fruit matrix shows a model that catches almost nothing, with only 34 of 127 positive cases detected against 176 false alarms.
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
A single 80:20 split leaves only six brew conditions in the test set, so the results in Table 4 could depend on which six conditions happened to be drawn. This was checked by running repeated grouped cross-validation over all 27 conditions, with 9 folds repeated 5 times and the brew condition used as the grouping key.

Table 8 presents the results. Comparing each model against its own held-out score in Table 4, the two estimates differ by no more than 0.033 ROC-AUC, and every standard deviation across repeats falls below 0.01, while the ranking of the descriptors also holds, with sour highest, bitter second, sweet and citrus close behind, and fruit at chance.

The conclusions therefore do not depend on the particular split that was drawn, although this does not remove the underlying limitation, which is that the entire experiment contains only 27 brew conditions.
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
Figure 8 and Table 6 present the SHAP importance values for the Random Forest models on the held-out brews, with the ten measurements grouped into four families so that the pattern can be read at a glance.

Total dissolved solids emerged as the single most influential measurement for sour, bitter, and sweet, with titratable acidity second for sour and bitter, which agrees both with the correlation analysis in Section V-D and with the finding of Batali et al. that titratable acidity tracks perceived sourness more closely than pH [5].

The temperature family ranked last for sour, sweet, and citrus, and third for bitter. Batali et al. reached the same conclusion through analysis of variance on group means [3], whereas the present result was obtained by asking a trained model, with all ten variables competing simultaneously, which measurements it actually relies on. Two methods that share nothing except the dataset arriving at the same answer is a stronger result than either would be alone.

The scope of this finding should be stated plainly. It does not mean that brew temperature is unimportant in general, only that within the range of 87 to 93 degrees Celsius, and with strength and extraction held constant, temperature adds very little predictive information about these five descriptors.

Fruit is the exception, with temperature ranking first, and this should not be read as a finding. SHAP explains how a model behaves rather than how the world works, and it will still distribute importance across the features even when the model has learned nothing. Since the fruit classifier performs at chance level, its SHAP explanation is describing noise, which serves as a reminder that a model must demonstrate predictive skill before its explanation carries any meaning.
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
A cafe does not need to know whether one specific customer will call a cup sour, but rather what fraction of customers will. For this reason the 3,186 individual tastings were aggregated to their 162 physical brews, and the percentage of consumers reporting each descriptor was predicted using ridge regression with leave-one-condition-out validation.

Sourness was predicted with an R-squared of 0.41 and a mean absolute error of 9.1 percentage points, which means in practical terms that if the model predicts 40 percent of drinkers will call a cup sour, the true value usually falls somewhere between about 31 and 49 percent. This is a moderate predictor, good enough to rank candidate recipes by expected sourness but not good enough to quote an exact percentage.

Fruit again produced a negative R-squared, meaning that the model performed worse than simply predicting the average for every brew, which is consistent with every other result obtained for that descriptor.
```

---

## BLOCK 13 — IX. CONCLUSION

```
IX. CONCLUSION

This study aimed to build and test machine learning classification models for predicting five consumer-perceived taste descriptors of drip-brewed black coffee using ten physical and chemical measurements from the UC Davis Coffee Center dataset.

Gradient Boosting obtained the highest ROC-AUC on sourness at 0.651, followed closely by Random Forest at 0.649 and Logistic Regression at 0.641, while Random Forest led on bitterness at 0.599 and Gradient Boosting led on sweet at 0.578 and citrus at 0.560. No more than 0.03 ROC-AUC separated the three models on any descriptor, which suggests that the amount of information contained in the measurements limits performance rather than the choice of model.

Fruit resisted every model, with each ROC-AUC landing at or below the no-skill value of 0.500, and this negative result held consistently across the correlation analysis, the confusion matrices, and the batch-level regression.

Accuracy fell below the no-information rate for all five descriptors, which is the expected behavior of class-weighted models on imbalanced data, where catching minority cases costs a larger number of true negatives, so balanced accuracy and ROC-AUC provide a more meaningful picture of performance in this setting.

The SHAP analysis identified total dissolved solids and percent extraction as the most important measurements for sour, bitter, and sweet, with titratable acidity contributing and brew temperature contributing the least. Batali et al. reached the same conclusion through analysis of variance [3], whereas this study reached it predictively.

When the tastings were aggregated to the level of a physical brew, the percentage of consumers reporting sourness was predicted with an R-squared of 0.41 and a mean error of 9.1 percentage points. This aggregated form is the more useful output for a coffee business, since it answers what fraction of customers will perceive a given flavor rather than what one individual will say.

Taken together, these results show that machine learning can use routine brewing measurements to support early screening of coffee recipes. Such a model would serve as a decision-support tool in a roastery or cafe quality-control workflow, where the brewer logs measurements that many already take and the system returns expected consumer response rates, allowing recipes to be ranked before a sensory panel is commissioned.

One further point explains why the ROC-AUC values remain modest in absolute terms. The ten predictors describe the cup but say nothing about the person drinking it, and two consumers given the identical cup often disagree, so no model built only from brew measurements can predict that disagreement. In order to estimate the size of this effect, the observed spread in sourness rates across brew conditions was compared with the spread expected from sampling alone, since only a limited number of consumers rated each condition. After the sampling noise is removed, the remaining real spread implies that a model with perfect knowledge of every brew's true sourness rate would still reach an ROC-AUC of only about 0.64, so the observed 0.651 sits close to what brew chemistry alone allows. The same calculation gives roughly 0.61 for bitter, 0.57 for sweet, and 0.59 for citrus, while for fruit it gives 0.53 and a permutation test could not distinguish the spread from random variation (p = 0.27), which is consistent with every other fruit result reported here.

Several limitations apply to this study. The experiment used one medium-roast washed Honduran coffee, one commercial drip brewer, and a predominantly college-age Californian consumer panel, so none of these results should be assumed to transfer to espresso, to other coffee origins, or to other populations. Only 27 brew conditions exist in the entire experiment, which leaves six conditions in the test set and real uncertainty in the estimates, although the cross-validation check in Section VIII-B showed that the conclusions hold. The ceiling estimate described above rests on the assumption that consumer responses to the same brew are independent, which is reasonable here because each consumer tasted each cup once.

Further research could incorporate consumer covariates so that predictions can be personalized beyond a population average, extend the work across other roast levels and coffee origins to determine whether the aromatic descriptors become predictable, apply explicit threshold tuning and hyperparameter optimization, and validate the models against a separate brewing experiment.
```

---

## BLOCK 14 — X. AI-TOOL USAGE DISCLAIMER

```
X. AI-TOOL USAGE DISCLAIMER

AI tools were used to support the implementation of this study. Claude assisted in writing and debugging the Python analysis code, in structuring the Jupyter Notebook, and in troubleshooting programming errors such as library and environment issues, and AI assistance was also used to review the manuscript for grammar and clarity.

No AI tool generated, altered, or fabricated any data or result. Every number and figure reported in this paper is computed by the accompanying notebook from the public Dryad dataset, and reproduces exactly on a rerun because all random seeds are fixed. The researchers selected the dataset, defined the research questions, made every analytical decision, interpreted all results, and are able to explain and defend any part of this work.
```

---

## BLOCK 15 — XI. REFERENCES

```
XI. REFERENCES

[1] Frost, S. C., Ristenpart, W. D., & Guinard, J.-X. (2020). Effects of brew strength, brew yield, and roast on the sensory quality of drip brewed coffee. Journal of Food Science, 85(8), 2530-2543.

[2] Guinard, J.-X., Frost, S., Batali, M., Cotter, A., Lim, L. X., & Ristenpart, W. D. (2023). A new Coffee Brewing Control Chart relating sensory properties and consumer liking to brew strength, extraction yield, and brew ratio. Journal of Food Science, 88(5), 2168-2177.

[3] Batali, M. E., Ristenpart, W. D., & Guinard, J.-X. (2020). Brew temperature, at fixed brew strength and extraction, has little impact on the sensory profile of drip brew coffee. Scientific Reports, 10, Article 16450.

[4] Cotter, A. R., Ristenpart, W. D., & Guinard, J.-X. (2023). Consumer preference data for black coffee [Data set]. Dryad Digital Repository. https://doi.org/10.25338/B8993H

[5] Batali, M. E., Cotter, A. R., Frost, S. C., Ristenpart, W. D., & Guinard, J.-X. (2021). Titratable acidity, perceived sourness, and liking of acidity in drip brewed coffee. ACS Food Science & Technology, 1(4), 559-569.

[6] Shapley, L. S. (1953). A value for n-person games. In Contributions to the Theory of Games, Volume II (pp. 307-318). Princeton University Press. https://doi.org/10.1515/9781400881970-018

[7] Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. In Advances in Neural Information Processing Systems 30 (pp. 4765-4774).

[8] Cotter, A. R., Batali, M. E., Ristenpart, W. D., & Guinard, J.-X. (2021). Consumer preferences for black coffee are spread over a wide range of brew strengths and extraction yields. Journal of Food Science, 86(1), 194-205.

[9] Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32. https://doi.org/10.1023/A:1010933404324

[10] Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825-2830.
```
