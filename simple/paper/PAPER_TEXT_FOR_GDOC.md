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
Abstract—Sensory panels are the standard way to learn how a coffee tastes. They are also slow, costly, and out of reach for most small roasters. We asked whether cheap instrument readings could stand in. Using 3,186 consumer tastings of 27 controlled drip-brew conditions from the UC Davis Coffee Center, we trained Logistic Regression, Random Forest, and Gradient Boosting classifiers to predict five taste descriptors from ten brew measurements, among them total dissolved solids, percent extraction, pH, and titratable acidity. Each descriptor was modeled on its own, since one cup can be called both sour and citrus by the same person. Training used 21 brew conditions and the remaining 6 were held out and scored once. We compared the models on ROC-AUC and report precision, recall, F1-score, and confusion matrices alongside it. Sourness proved most predictable, with Gradient Boosting reaching 0.651 against 0.500 for a majority-class baseline. Bitterness followed at 0.599. Fruit failed outright, scoring at or below chance for every model. SHAP put brew strength and extraction at the top of the ranking and brew temperature at the bottom, matching an earlier analysis-of-variance finding that was reached by a very different route.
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

Order the same coffee at two branches of the same chain and it will not always taste the same. One cup comes out sour, the next flat or bitter, even when the beans are identical. Flavor is most of what separates one specialty coffee from another, so for a roaster or a cafe owner, knowing which brewing decisions produce which flavors is a commercial question and not an academic one [1].

Answering it normally means running a sensory panel. Trained assessors or groups of consumers taste the coffee and describe it, and the results are reliable. They are also slow and expensive, and they need trained people. Large roasters can absorb that. Independent cafes and small roasters, who make up most of the market here in the Philippines and elsewhere, cannot convene a panel every time somebody wants to change a recipe [2].

Several properties of a brewed coffee can be measured on a counter with equipment many cafes already own. A refractometer gives total dissolved solids, and percent extraction is computed from it. A pH meter gives acidity. Dose, grind setting, brew mass, and brewing temperature come off the brewer itself. Whether those readings carry enough information about taste to be useful is an open question, and answering it is what this project set out to do.

Machine learning suits the problem for two reasons. Brew chemistry and human perception are not related by a straight line, and consumers disagree with each other, so the data are noisy. Explainability methods such as SHAP also let us check what a fitted model actually leans on rather than assume it. That second point matters more here than usual, because one earlier claim is being re-examined. Batali and colleagues at UC Davis reported, using analysis of variance, that brew temperature has little effect on the sensory profile once strength and extraction are held constant [3]. Their result is surprising, since most brewing guides specify temperature to the degree.

We used the black coffee dataset from the UC Davis Coffee Center to test machine learning classification models for predicting consumer-perceived taste descriptors from brewing measurements. Three questions guided the work: which descriptors can be predicted at all, which measurements drive those predictions, and whether brew temperature or acidity carries more of the signal.
```

---

## BLOCK 6 — II. PURPOSE OF THE STUDY

```
II. PURPOSE OF THE STUDY

Our goal was to predict the taste descriptors consumers report for drip-brewed black coffee using only physical and chemical measurements of the brew, and then to find out which of those measurements matter. Small roasters and cafes could use such a model to screen recipes at lower cost. Sensory researchers could use it to gauge how much taste information brew chemistry encodes in the first place.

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

A coffee producer cannot tell how a given set of brewing conditions will taste without asking people to drink the coffee. Sensory panels are the accepted method, but they are slow, costly, and out of reach for most small businesses. Recipe development therefore becomes trial and error for exactly the producers who can least afford to waste coffee [2].

Meanwhile the cheap measurements, total dissolved solids, percent extraction, pH, and titratable acidity, are already known to relate to flavor. Batali and colleagues showed that titratable acidity tracks perceived sourness more closely than pH does [5]. What nobody had checked is whether those readings carry enough information for a model to predict what a consumer will actually report tasting.

We built and evaluated machine learning classification models for five taste descriptors, namely sour, bitter, sweet, fruit, and citrus, using ten measurements taken from each brew. Logistic Regression, Random Forest, and Gradient Boosting were applied and compared to find which performed best and most consistently. Each descriptor got its own binary classifier, because one cup of coffee can be described with several descriptors at once and the labels are not mutually exclusive.

Working through the problem also gave us practice with exploratory data analysis, preprocessing, model development, evaluation, and explainability on a real dataset rather than a teaching one. The findings may contribute to the use of machine learning as a low-cost screening tool in coffee quality control.
```

---

## BLOCK 8 — IV. DATASET DESCRIPTION

```
IV. DATASET DESCRIPTION

Cotter, Ristenpart, and Guinard of the UC Davis Coffee Center published the Consumer Preference Data for Black Coffee dataset on the Dryad Digital Repository in January 2023 [4]. They collected it in a controlled brewing experiment and released it under a CC0 public domain license. The same data supported a peer-reviewed study on consumer preference across brew strengths and extraction yields [8], so the measurement protocol is documented rather than assumed.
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
Three brew temperatures (87, 90, and 93 degrees Celsius), three levels of total dissolved solids (1.00, 1.25, and 1.50 percent), and three levels of percent extraction (16, 20, and 24 percent) were crossed, giving 27 brew conditions in a 3x3x3 factorial design. Each condition was brewed six separate times across 18 tasting sessions. A total of 118 consumers tasted the coffees, producing 3,186 individual tastings.

Every row records one consumer tasting one cup. It holds the design identifiers of the brew, the physical and chemical measurements taken from that brew, and the responses of the consumer, which include a 9-point liking score, just-about-right ratings, and 17 binary check-all-that-apply descriptors. In a check-all-that-apply, or CATA, question the consumer sees a list of taste words and ticks every word that applies. We used five of those descriptors as our targets.

Each target is binary, taking the value 1 if the consumer ticked that descriptor for that cup and 0 otherwise. Sour, bitter, sweet, fruit, and citrus are not mutually exclusive, so one cup can be marked both sour and citrus by the same person. That is why we built five separate binary classifiers instead of a single multi-class model.

We chose this dataset because it pairs objective instrument readings with subjective taste labels recorded on the same cups, which is exactly the structure needed to test whether measurements can stand in for a panel. It also satisfies the project requirements, presenting a binary classification problem with relevant predictor variables on a real-world question.
```

---

## BLOCK 9 — V. EXPLORATORY DATA ANALYSIS (EDA)

```
V. EXPLORATORY DATA ANALYSIS (EDA)

A. Dataset Overview

Before building anything we explored the dataset to understand its structure, distribution, and quality. The raw file holds 3,186 rows and 48 columns, and contains no duplicate rows.

Its structure turns out to be more layered than the row count suggests. There are 3,186 tastings but only 27 brew conditions, because all 118 consumers tasted the same set of coffees. Each condition was also brewed six separate times across the 18 sessions, and a drip brewer does not hit its target exactly every run. Grouping by condition and session recovers 162 physically distinct brews. Take condition 87-1.5-24 as an example. Its six batches were all meant to be the same coffee, yet they measured between 1.38 and 1.69 percent TDS and between 21.9 and 26.7 percent extraction.

This layering matters for everything that follows. A brew is the unit of prediction while a tasting is the unit of observation, and any evaluation that ignores the difference measures the wrong thing.

B. Class Distribution
```

**Figure 1. Distribution of the Five Taste Descriptors**
*(insert `simple/figures/fig0_class_balance.png`)*

```
Every descriptor turns out to be a minority class. Consumers reported sour in 33.9 percent of tastings, bitter in 31.5 percent, sweet in 19.1 percent, citrus in 18.1 percent, and fruit in 15.8 percent. At worst the imbalance runs about 5 to 1, which is moderate rather than extreme.

We took that imbalance into account when evaluating the models, weighting Precision, Recall, F1-score, and ROC-AUC ahead of classification accuracy. A model that always answers "not fruit" would already be 84.2 percent accurate while detecting nothing. Class weighting was applied during training rather than resampling the data.

C. Feature Distribution
```

**Figure 2. Distribution of Each Measurement Across the 162 Brews**
*(insert `simple/figures/fig0b_distributions.png`)*

```
All ten predictors are single-peaked and well spread across the 162 brews. Brew temperature runs from 77.6 to 86.7 degrees Celsius, TDS from 0.93 to 2.29 percent, percent extraction from 13.97 to 36.64 percent, pH from 4.94 to 5.15, and titratable acidity from 3.9 to 10.2 milliliters.

Measured brew temperatures sit below the 87, 90, and 93 degree set points because the reading was taken in the brew basket during brewing rather than at the heating element. We found no extreme or impossible values that would point to a data quality problem.

D. Correlation Analysis
```

**Figure 3. Sourness Rate Against Three Measurements**
*(insert `simple/figures/fig2_signal.png`)*

```
Figure 3 plots the percentage of consumers who called each of the 162 brews sour against three measurements. Total dissolved solids and titratable acidity both track sourness clearly, at r = 0.56 and r = 0.58. Brew temperature is flat at r = 0.03. The main question of the study is largely answered here, before a single model is trained.

Read the vertical scale carefully. Even the strongest relationship only shifts the proportion of consumers reporting sourness from roughly 20 percent to roughly 60 percent. Brew chemistry moves how many people taste sourness. It does not decide what any one person will say.
```

**Figure 4. Correlation Matrix of Predictor Variables**
*(insert `simple/figures/fig1_correlation.png`)*

```
We computed a correlation matrix to see how the predictors relate to each other. Dose and TDS move together, which they must, since more coffee in the same water gives a stronger cup. All three temperature readings also move together, and brew mass runs opposite to TDS for the same reason as dose.

Against sourness the strongest correlations were dose at r = 0.67, titratable acidity at 0.58, brew mass at -0.56, TDS at 0.56, and percent extraction at -0.35. Brew temperature came last at 0.03. Bitterness behaves similarly, with TDS at 0.57 and titratable acidity at 0.53. Fruit correlated with almost nothing, its largest value being dose at 0.10.

Because several predictors are correlated with one another, regression coefficients here would be unstable and hard to read. We therefore used SHAP later to measure feature importance instead of interpreting the model coefficients directly.
```

---

## BLOCK 10 — VI. DATA PREPROCESSING

```
VI. DATA PREPROCESSING

A. Data Cleaning

We checked for duplicate rows first and found none, so no rows were dropped. Checking every column for missing values turned up one problem. Titration pH has 84 missing entries out of 3,186, or 2.6 percent. The dataset documentation attributes these to titration endpoints that were not recorded during the experiment. All other columns are complete, including every column we use as a predictor.

We dropped Titration pH rather than impute it. It is a process check on the titration procedure itself and not a property of the coffee, and the value we actually need from that titration, the volume of sodium hydroxide used, is present for every row. Since no other column has missing values, no imputation technique was applied anywhere.

Extreme values were the next thing to check. Brews at the edges of the design space carry unusual TDS and extraction readings, but these are real coffees that were measured and served to consumers, not recording errors. We kept them, since they cover exactly the range a deployed model would have to handle.

B. Feature Engineering and Variable Selection

Titratable acidity was derived from two existing columns as the difference between the final and initial burette readings. That difference gives the volume of 0.1 molar sodium hydroxide needed to bring 50 milliliters of coffee to pH 8.2. Our derived value matches the volume already recorded in the dataset, which confirmed we had read the columns correctly.

We kept both pH and titratable acidity, since they are not interchangeable. pH measures how strong the acids are while titratable acidity measures how much acid is present, and Batali and colleagues found that titratable acidity tracks perceived sourness more closely than pH does [5].

Several columns were deliberately excluded. The Low, Medium, and High design labels and the brewer program code identify the factorial cell directly, so a model given them could look up the average response for that cell instead of learning anything from chemistry, and they would not exist for a new brew anyway. Consumer ID went out because a model that knows who is tasting answers a different question. Liking score, purchase intent, and the just-about-right ratings went out as leakage, since consumers record them in the same breath as the taste descriptors. Ten predictors remained.

C. Feature Encoding

No categorical encoding was needed. All ten retained predictors are continuous numeric readings from instruments, so neither one-hot nor label encoding was applied. Our five targets were already binary, coded 1 if the consumer reported the descriptor and 0 if not.

D. Feature Scaling

Our ten predictors sit on very different scales, from pH values near 5 to brew masses in the hundreds of grams. For Logistic Regression we standardized all of them with StandardScaler so that no variable dominates simply because its numbers are larger. We fitted the scaler on the training set only and then applied it to the test set, so no test information leaks into training.

Random Forest and Gradient Boosting are scale-invariant, so those two received the raw values. Both paths ran inside the same pipeline to keep the comparison fair.

E. Train-Test Split

We split the dataset 80:20 using StratifiedGroupKFold with a fixed random_state of 42 for reproducibility. Training took 2,478 tastings from 21 brew conditions and testing took 708 tastings from 6, with zero overlap in brew conditions between them.

Grouping the split by brew condition is essential here, and it is why we did not use a plain random split. Since all 118 consumers tasted each cup, a plain random 80:20 would put tastings of the same brew on both sides of the boundary. A model could then memorize the average response for that specific brew instead of learning from chemistry, and the test score would come out far too optimistic.

Stratification kept the positive class ratio close between the two sets. For sourness the training set is 33.1 percent positive and the test set is also 33.1 percent. We used no synthetic oversampling or undersampling, since class imbalance is handled during training through class weighting.
```

---

## BLOCK 11 — VII. METHODOLOGY

```
VII. METHODOLOGY
```

**Figure 5. Machine Learning Workflow**
*(insert `simple/figures/fig0c_workflow.png`)*

```
Figure 5 lays out the eight-stage workflow we followed. It begins with dataset collection and then Exploratory Data Analysis to check the structure, class distribution, feature distribution, and relationships among predictors. Data Preprocessing came next: checking for duplicates, handling missing values, deriving titratable acidity, removing leakage variables, and scaling the numerical data.

A grouped and stratified Train-Test Split followed, keeping every brew condition entirely on one side while holding the class balance steady in both sets.

Model Development came next. We trained four models for each of the five taste descriptors, giving 20 fitted models in total:

1. Baseline. Always predicts the majority class, which is "not reported". Its ROC-AUC is 0.500 by definition. We include it so every other result has an honest floor to sit against.

2. Logistic Regression. A linear model with L2 regularization at C = 0.3. Simple, fast, and hard to overfit with only ten predictors.

3. Random Forest. An ensemble of 300 decision trees with a maximum depth of 6 and a minimum of 20 samples per leaf [9]. It can pick up interactions between variables that a linear model cannot.

4. Gradient Boosting. A histogram-based gradient boosting classifier with 150 iterations, a maximum depth of 3, and a learning rate of 0.05. It is the strongest of the three learners, so if it also fails on a descriptor, the limit lies in the data and not in the model.

We implemented everything with the scikit-learn library [10]. All three real models used balanced class weights, which makes training treat the minority class as equally important as the majority without duplicating or deleting any tastings. We preferred this to SMOTE and other oversampling methods, since generating synthetic coffee measurements for cups that were never brewed is hard to justify in a physical experiment.

For Model Evaluation we built a confusion matrix for each model on the held-out test set at a decision threshold of 0.5, then computed Precision, Recall, F1-score, accuracy, and balanced accuracy from that matrix, with ROC-AUC computed from the predicted probabilities.

ROC-AUC serves as our main comparison metric. It does not depend on the choice of threshold, and its no-skill value stays at 0.500 no matter how imbalanced the classes are, which makes the five descriptors directly comparable. We report accuracy next to the no-information rate, which is the accuracy of always predicting the majority class, because accuracy on its own misleads when prevalence sits between 16 and 34 percent.

We ran two evaluation schemes. The main one is the single grouped 80:20 split described in Section VI-E, which is simple to describe and to reproduce. As a robustness check we also ran repeated grouped cross-validation over all 27 brew conditions, using 9 folds repeated 5 times with the brew condition as the grouping key, so every condition gets held out at some point. Section VIII reports both.

Feature Importance Analysis came next, using SHAP. Shapley values come from cooperative game theory [6]. Treat the features as players working together to produce a prediction, and Shapley values answer how much credit each player deserves. Lundberg and Lee applied that idea to fitted machine learning models [7], and the tree-based version we use computes the values exactly. Averaging the absolute SHAP values across the test set ranks how much each measurement influences the prediction.

We chose SHAP over the impurity-based and permutation importance methods more commonly paired with tree models. Impurity-based importance leans towards variables with many distinct values, and permutation importance turns unreliable when predictors are correlated, which is the case here, as Section V-D showed.

Best Model Selection closed the workflow, comparing performance across the evaluation metrics to decide which model suited each descriptor.

We also ran one additional analysis. Aggregating the 3,186 individual tastings up to their 162 physical brews, we used ridge regression to predict the percentage of consumers who reported each descriptor for each brew. Validation was leave-one-condition-out: hold out all six batches of one brew condition, train on the remaining 26, predict the held-out one, and repeat for all 27.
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
Gradient Boosting came out on top for sourness with an ROC-AUC of 0.651, just ahead of Random Forest at 0.649 and Logistic Regression at 0.641. All three landed on identical Precision, Recall, and F1-score.

Those identical numbers are not a mistake. Every consumer who tasted a given brew is described by the same ten measurements, so a model necessarily outputs one probability for that whole brew. Our test set holds only six brew conditions, which leaves a small number of possible confusion matrices, and all three models flagged the same four of the six as sour. ROC-AUC uses the predicted probabilities rather than the hard predictions, which is why it is the metric that separates them.

Recall of 0.816 means the models caught 191 of the 234 test tastings that consumers actually called sour, a detection rate of 82 percent. Precision of 0.405 means that out of every 100 cups the models flagged as sour, about 41 were described that way by the person drinking them. Sensitive models, in other words, that over-flag.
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
Sourness proved the most predictable descriptor at 0.651, with bitterness behind it at 0.599. Sweet and citrus came out weaker but still above the no-skill line of 0.500.

Fruit could not be predicted at all. Every model scored at or below 0.500, meaning none beat random guessing. We report the failure rather than dropping the descriptor from the study. A pipeline that correctly finds no signal where none exists is evidence the pipeline works, and our correlation analysis in Section V-D had already shown fruit relating to almost nothing.

Across all five descriptors the three models finish within about 0.03 ROC-AUC of each other. When a linear model, a bagged ensemble, and a boosted ensemble all land in the same place, the limiting factor is likely the amount of information in the ten measurements rather than the flexibility of the model.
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
Accuracy sits below the no-information rate for every descriptor. That looks alarming until you consider what a class-weighted model does on imbalanced data. Negative cases outnumber positive ones, so a model that actively chases the minority gives up many true negatives to gain a few true positives, and accuracy counts both equally. For fruit, the accuracy-maximizing model is the constant prediction "not fruit", which scores 0.821 and detects nothing at all.

Balanced accuracy averages the recall on both classes and gives the same ranking as ROC-AUC. Sour leads at 0.612, and fruit is the only descriptor to fall below 0.500.
```

**Figure 6. ROC Curves of the Classification Models**
*(insert `simple/figures/fig4_roc.png`)*

```
Figure 6 shows the ROC curves for all five descriptors. Sour sits highest and stays above the diagonal chance line across the whole range of thresholds. Fruit sits on or below that diagonal, which is what the numbers in Table 4 look like when drawn.
```

**Figure 7. Confusion Matrices of the Evaluated Models**
*(insert `simple/figures/fig3_confusion.png`)*

```
Figure 7 gives the confusion matrices for all five descriptors on the held-out test set. Sour shows a model catching most of the true positives at the price of many false positives. Fruit shows a model catching almost nothing, with 34 of 127 positive cases detected against 176 false alarms.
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
A single 80:20 split leaves only six brew conditions in the test set, so the numbers in Table 4 might depend on which six happened to be drawn. We checked by running repeated grouped cross-validation over all 27 conditions, with 9 folds repeated 5 times and the brew condition as the grouping key.

Table 8 gives the result. Comparing each model against its own held-out score in Table 4, the two estimates differ by no more than 0.033 ROC-AUC, and every standard deviation across repeats falls below 0.01. Descriptor ranking holds too: sour highest, bitter second, sweet and citrus close behind, fruit at chance.

So the conclusions do not hinge on the particular split we drew. That does not make the underlying limitation go away, which is that the entire experiment contains only 27 brew conditions.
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
Figure 8 and Table 6 give the SHAP importance values for the Random Forest models on the held-out brews. We grouped the ten measurements into four families so the pattern can be read at a glance.

Total dissolved solids came out as the single most influential measurement for sour, bitter, and sweet, with titratable acidity second for sour and bitter. That agrees with our correlation analysis in Section V-D and with what Batali and colleagues reported about titratable acidity tracking perceived sourness more closely than pH [5].

Temperature ranked last for sour, sweet, and citrus, and third for bitter. Batali's group reached the same conclusion by analysis of variance on group means [3]. We reached it by asking a trained model, with all ten variables competing at once, which ones it actually relies on. Two methods that share nothing but the dataset arriving at the same answer is worth more than either alone.

The scope of that finding needs stating plainly. It does not mean brew temperature is unimportant in general. It means that within 87 to 93 degrees Celsius, and with strength and extraction held constant, temperature adds very little predictive information about these five descriptors.

Fruit is the exception, with temperature ranking first, and we would not read that as a finding. SHAP explains how a model behaves, not how the world works, and it still distributes importance across features when the model has learned nothing. Our fruit classifier performs at chance, so its SHAP explanation is describing noise. A model has to demonstrate predictive skill before its explanation means anything.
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
A cafe does not need to know whether one specific customer will call a cup sour. It needs to know what fraction will. So we aggregated the 3,186 individual tastings to their 162 physical brews and predicted the percentage of consumers reporting each descriptor, using ridge regression with leave-one-condition-out validation.

Sourness came out at an R-squared of 0.41 with a mean absolute error of 9.1 percentage points. Put practically, if the model says 40 percent of drinkers will call a cup sour, the true figure usually falls somewhere between about 31 and 49 percent. Good enough to rank candidate recipes by expected sourness. Not good enough to quote an exact percentage.

Fruit again produced a negative R-squared, meaning the model did worse than simply predicting the average for every brew. That matches every other fruit result in this study.
```

---

## BLOCK 13 — IX. CONCLUSION

```
IX. CONCLUSION

We set out to build and test machine learning classification models for predicting five consumer-perceived taste descriptors of drip-brewed black coffee using ten physical and chemical measurements from the UC Davis Coffee Center dataset.

Gradient Boosting took the highest ROC-AUC on sourness at 0.651, followed closely by Random Forest at 0.649 and Logistic Regression at 0.641. Random Forest led on bitterness at 0.599, while Gradient Boosting led on sweet at 0.578 and citrus at 0.560. No more than 0.03 ROC-AUC separated the three models on any descriptor, which suggests the amount of information in the measurements limits performance rather than the choice of model.

Fruit resisted every model, with each ROC-AUC landing at or below the no-skill value of 0.500. That negative result held across the correlation analysis, the confusion matrices, and the batch-level regression alike.

Accuracy fell below the no-information rate for all five descriptors, which is what class-weighted models do on imbalanced data, where catching minority cases costs a larger number of true negatives. Balanced accuracy and ROC-AUC give a more meaningful picture here.

Our SHAP analysis put total dissolved solids and percent extraction at the top for sour, bitter, and sweet, with titratable acidity contributing and brew temperature contributing least. Batali and colleagues reached that same conclusion by analysis of variance [3]; we reached it predictively.

Aggregating the tastings to the level of a physical brew, the percentage of consumers reporting sourness came out at an R-squared of 0.41 with a mean error of 9.1 percentage points. That aggregated form is the more useful output for a coffee business, since it answers what fraction of customers will perceive a given flavor rather than what one individual will say.

Taken together, these results suggest machine learning can use routine brewing measurements to support early screening of coffee recipes. Such a model would sit as a decision-support tool in a roastery or cafe quality-control workflow, where the brewer logs measurements many already take and the system returns expected consumer response rates, letting recipes be ranked before a sensory panel is called in.

One further point explains why the ROC-AUC values stay modest in absolute terms. Our ten predictors describe the cup, but they say nothing about the person drinking it. Two consumers handed the identical cup often disagree, and no model built only from brew measurements can predict that disagreement. To gauge how large the effect is, we compared the observed spread in sourness rates across brew conditions with the spread expected from sampling alone, since only a limited number of consumers rated each condition. Removing that sampling noise leaves a real spread implying that a model with perfect knowledge of every brew's true sourness rate would still reach an ROC-AUC of only about 0.64. Our observed 0.651 sits close to what brew chemistry alone allows. The same calculation gives roughly 0.61 for bitter, 0.57 for sweet, and 0.59 for citrus. For fruit it gives 0.53, and a permutation test could not distinguish the spread from random variation (p = 0.27), which matches every other fruit result here.

Several limitations apply. The experiment used one medium-roast washed Honduran coffee, one commercial drip brewer, and a mostly college-age Californian consumer panel, so none of this should be assumed to transfer to espresso, to other coffee origins, or to other populations. Only 27 brew conditions exist, leaving six in the test set and real uncertainty in the estimates, though our cross-validation check in Section VIII-B showed the conclusions hold up. The ceiling estimate above rests on the assumption that consumer responses to the same brew are independent, which is reasonable here because each consumer tasted each cup once.

Further work could add consumer covariates so predictions can be personalized beyond a population average, extend to other roast levels and coffee origins to see whether the aromatic descriptors become predictable, tune decision thresholds and hyperparameters, and validate against a separate brewing experiment.
```

---

## BLOCK 14 — X. AI-TOOL USAGE DISCLAIMER

```
X. AI-TOOL USAGE DISCLAIMER

We used AI tools to support the implementation of this study. Claude helped write and debug the Python analysis code, helped structure the Jupyter Notebook, and helped troubleshoot programming errors such as library and environment issues. We also used AI assistance to review the manuscript for grammar and clarity.

No AI tool generated, altered, or fabricated any data or result. Every number and figure reported in this paper is computed by the accompanying notebook from the public Dryad dataset, and reproduces exactly on a rerun because all random seeds are fixed. We selected the dataset, defined the research questions, made every analytical decision, interpreted all results, and can explain and defend any part of this work.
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
