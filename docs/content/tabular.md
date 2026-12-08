---
status: ready
summary: Exploratory analysis, preprocessing, and stroke-prediction modeling for a highly imbalanced tabular dataset.
problem: Classify recorded stroke status from ten demographic, lifestyle, and clinical predictors.
dataset: "[Stroke Prediction](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset), 5,110 observations with 12 attributes."
colab: "https://colab.research.google.com/drive/1RPY8iYSJSIQKrHuNFOY_rPZk5jpeMDRQ?usp=sharing"
notebook: "https://github.com/tatkien/programming-for-ai/blob/main/tabular_part_assingment.ipynb"
pdf: "assets/tabular/tabular-report.pdf"
video: "https://youtu.be/GYrOLCSj9Vo"
---

## Stroke Prediction Using Tabular Machine Learning

[Download the full report (PDF)](assets/tabular/tabular-report.pdf)

## Introduction

Of the 5,110 records in the Stroke Prediction Dataset, 249 carry a positive stroke label. A classifier that labels everyone negative would reach 95.13% accuracy and miss every recorded stroke. This assignment asks how many positive cases four classifiers can identify, and how many false alarms accompany those detections.

We compare logistic regression, random forest, XGBoost and a support vector classifier (SVC). Each model uses the same training split and the same recall-based selection criterion. After tuning, a separate validation set determines the decision threshold for each model. The held-out test set measures how well those thresholds transfer to new records.

The choice of metric changes the model comparison. Logistic regression has the highest test ROC AUC (0.8417). At the validation-selected thresholds, random forest detects the most test strokes (41 of 50), while SVC has the highest precision (0.1518). The pipeline and experimental results sections describe how these decisions were made and what the differences mean in patient counts.

## Dataset and Exploratory Analysis

### Dataset description and class balance

The public [Stroke Prediction Dataset (fedesoriano, Kaggle)](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) contains 12 columns and no duplicate rows. The target records whether the patient has experienced a stroke. The ten model inputs comprise age, average glucose, BMI, hypertension, heart disease, gender, marital status, work type, residence type and smoking status. The patient ID is excluded. The smoking category `Unknown` is retained.

*Observed stratified partitions, using random seed 42.*

| Partition | Records | No stroke | Stroke | Positive share |
| --- | --- | --- | --- | --- |
| Training | 3,270 | 3,111 | 159 | 4.86% |
| Validation | 818 | 778 | 40 | 4.89% |
| Test | 1,022 | 972 | 50 | 4.89% |

The code reserves 20% of all records for testing and then 20% of the remainder for validation. This yields approximately 64%, 16% and 20% for training, validation and testing, respectively.

### Missing-value analysis

BMI accounts for all 201 missing values, including 145 in training. The notebook compares two estimates on the same missing entries. A 15-neighbor imputer uses standardized numeric inputs and ordinal-encoded categories. A decision tree predicts BMI from age and gender. For one 67-year-old man, the estimates were 34.97 and 30.28 respectively. His BMI is unobserved, so their difference measures disagreement between methods. The model pipeline uses a separate five-neighbor imputer fitted on numeric training inputs.

### Numerical distributions

![Distributions of age, glucose and BMI by stroke status](assets/tabular/distributions.png)

*Training distributions of age, average glucose and BMI. The lower panels normalize each stroke group separately.*

Age shows the clearest shift between groups. In the training set, the median age is 45 years and the upper quartile is 61. Glucose shows a pronounced upper tail: its median is 92.03 and its maximum is 271.74. Observed BMI ranges from 11.3 to 97.6, with a median of 28.1. The overlap in both glucose and BMI shows why a single cutoff would be a poor classifier.

[View the measurement comparison by stroke label (PDF)](assets/tabular/feature-comparison.pdf)

*Which measurements differ by stroke label? Among training patients the median age was 71 years for stroke and 43 for no stroke. Median glucose was 105.92 versus 91.65, and median observed BMI was 30.2 versus 28.0. Dots mark medians and lines span the middle 50% within each group.*

The comparison uses raw training values before capping. Age and glucose are observed in all 159 stroke and 3,111 non-stroke records. The BMI panel uses the 127 and 2,998 records, respectively, with observed BMI.

### Categorical patterns and age

![Category shares by stroke status and cumulative stroke prevalence by age](assets/tabular/groups.png)

*Training-set category shares within each stroke group and cumulative stroke prevalence by completed year of age.*

Each categorical panel reports the share within a stroke group. For example, the hypertension panel compares the proportion with hypertension among stroke cases to the corresponding proportion among non-stroke cases. The age panel uses a different denominator: each point includes everyone up to that age. Its final point therefore approaches the overall training prevalence.

### Outlier detection and treatment

The notebook caps continuous inputs at Q1 − 1.5 × IQR and Q3 + 1.5 × IQR. On the training split, none of the ages fell outside the fences. Capping affected 401 glucose values (12.26%) and 70 observed BMI values (2.24%). The respective upper fences were 170.90 and 47.85. Each cross-validation fit recomputes its own fences.

![Observed and capped training values for age, glucose and BMI](assets/tabular/capping.png)

*Capping changes 401 glucose values and 70 BMI values in training. All observed ages fall within their fences.*

## Pipeline Description

### Input records and data splits

The pipeline takes one row per patient and predicts the binary `stroke` label. The notebook reserves 1,022 records for testing, then splits the remaining records into 3,270 for training and 818 for validation. Both splits preserve the proportion of stroke cases and use random seed 42. The model receives ten predictors per record. The patient identifier is excluded, and the stroke label is passed separately during fitting.

### Preprocessing and feature construction

A `ColumnTransformer` processes numeric and categorical inputs in parallel. During cross-validation, each training fold supplies the statistics and category lists for its own transformations.

**Numeric inputs.** The numeric branch first clips age, glucose and BMI to the fold's interquartile-range fences. It then standardizes those measurements together with the hypertension and heart-disease flags so that a large numerical range does not dominate the neighbor search. For a missing BMI, the imputer averages the standardized BMI of five training neighbors selected using the available measurements. It converts that estimate back to BMI units and fills the missing entry.

Feature construction uses these values in their original units. For example, a patient aged 67 with a BMI of 34 activates both the older-age and obesity indicators. Other features include squared age, age multiplied by glucose, a count of cardiovascular conditions, and age divided by BMI. The order affects the result: on the full training partition the glucose cap is 170.90, so the subsequent indicator for glucose of at least 200 is always zero. A second scaler standardizes the 30 numeric columns produced by this branch.

**Categorical inputs.** The encoder creates one indicator per observed category for gender, marital status, work type, residence and smoking history. It retains the recorded smoking category `Unknown`. An unseen category at prediction time produces zeros for that field. On the full training partition, the encoder produces 16 columns. Joining both branches in patient order gives a 3,270 × 46 feature matrix.

### Resampling and classifier fitting

Regular SMOTE interpolates between neighboring stroke examples in the transformed feature space. On the full training partition, it adds 2,952 synthetic examples to the 159 observed stroke cases. The resulting training matrix contains 3,111 examples per class, or 6,222 in total. During cross-validation, SMOTE instead operates on the training portion of each fold. Each held-out fold retains its original patients and class frequencies.

Logistic regression and SVC fit PCA on the resampled features and retain enough components to explain 98% of their variance. Random forest and XGBoost use the transformed features directly. GridSearchCV evaluates each parameter setting on five shuffled, stratified folds. In each round it fits the entire pipeline on four folds and measures stroke recall on the fifth at the classifier's default decision rule.

*Search size and best mean five-fold stroke recall.*

| Model | Parameters varied | Settings | Recall |
| --- | --- | --- | --- |
| Logistic regression | Regularization strength and penalty mix | 10 | 0.8171 |
| Random forest | Trees, depth, leaf and split sizes, features per split | 48 | 0.5532 |
| XGBoost | Trees, depth, learning rate, child weight and subsampling | 32 | 0.1069 |
| SVC | Kernel, regularization strength and RBF gamma | 16 | 0.8300 |

The 106 settings yield 530 scored fits. For each classifier, the notebook takes the setting with the highest mean recall and refits its pipeline on all 3,270 training patients. The final SVC fit enables probability estimation for threshold selection.

### Validation thresholds and test predictions

Each fitted pipeline transforms the 818 validation records using the fences, imputer, encoder, scalers and, where applicable, PCA learned during training. Prediction skips SMOTE, so each patient receives one stroke score. For each classifier the notebook chooses the highest cutoff that detects at least 34 of the 40 validation strokes, meeting the 85% recall target.

The notebook applies those same fitted transformations and cutoffs to the 1,022 test records. A score at or above the model's cutoff produces a stroke alert. The experimental results section compares those alerts with the 50 observed test strokes and reports how performance changes from each classifier's default decision rule.

## Experimental Results

### Evaluation metrics and default decisions

Recall is the fraction of observed strokes detected. Precision is the fraction of alerts that correspond to observed strokes. F1 summarizes both, while ROC AUC assesses how well the model ranks cases across thresholds. The first comparison uses each fitted classifier's `predict` method.

*Held-out test performance at the default decision rules.*

| Model | Recall | Precision | F1 | Accuracy | ROC AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | .8200 | .1289 | .2228 | .7202 | .8417 |
| Random forest | .7400 | .1721 | .2792 | .8131 | .8292 |
| XGBoost | .1200 | .2500 | .1622 | .9393 | .7499 |
| SVC | .8000 | .1143 | .2000 | .6869 | .8302 |

At its default decision rule, XGBoost correctly labels 93.93% of all test records but detects only six of the 50 stroke cases. Logistic regression detects 41 at its default rule.

### Validation-selected thresholds

For each model the notebook chooses the highest observed score threshold that detects at least 85% of validation strokes. All four reach 34 of 40 on validation. Applying the fixed thresholds to test scores yields the results below.

*Test metrics using thresholds selected on validation. Thresholds are rounded for display.*

| Model | Threshold | Recall | Precision | F1 | Accuracy |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | .5378 | .80 | .1375 | .2346 | .7446 |
| Random forest | .3715 | .82 | .1224 | .2130 | .7035 |
| XGBoost | .0013 | .70 | .0774 | .1394 | .5773 |
| SVC | .6169 | .78 | .1518 | .2541 | .7759 |

Validation ROC AUC was 0.8415 for logistic regression, 0.8145 for random forest, 0.7341 for XGBoost and 0.8374 for SVC. A change in cutoff changes which cases receive alerts while preserving the ordering of their scores.

### Confusion matrices and discussion

![Test confusion matrices for the four classifiers](assets/tabular/confusion.png)

*Held-out test counts at the validation-selected thresholds. Rows are observed labels and columns are predicted labels.*

Random forest detects 41 strokes and raises 294 false alarms. SVC detects 39 and raises 218 false alarms. These are differences in aggregate counts; the two models need not flag the same patients. Logistic regression detects 40 strokes with 251 false alarms. XGBoost's lower threshold raises its detections from six to 35, at a cost of 417 false alarms at that operating point.

### Importance of individual engineered features

Which of the 25 engineered features contributed most to logistic regression's ranking of the 818 validation patients? The notebook shuffles one transformed column at a time, then applies the fitted PCA and classifier to the altered matrix. Each shuffle holds the other columns fixed. Importance is the decrease from the original validation ROC AUC of 0.8415, averaged over ten shuffles per feature.

![Validation ROC AUC decrease after shuffling each engineered feature](assets/tabular/engineered-importance.png)

*The largest mean AUC decreases came from shuffling age divided by glucose (0.0119), age divided by BMI (0.0100), and squared age (0.0065). Error bars show one standard deviation across shuffles.*

Shuffling raw age before preprocessing had a larger effect: mean AUC fell by 0.285. That shuffle changes age and every feature derived from it together. Shuffling squared age after preprocessing leaves age, its ratios and its interactions available to the model. The two measurements answer different questions, and the individual drops cannot be added to recover the effect of raw age.

## Limitations and Future Work

Only 40 validation and 50 test records carry a positive label. One additional test miss changes recall by two percentage points, so the recall gap between random forest and logistic regression corresponds to one case. The notebook evaluates a single held-out split. Repeated splits could quantify how much the selected thresholds and their precision vary.

SMOTE operates after one-hot encoding and feature engineering. Interpolation can create fractional indicator values, so a synthetic row need not describe a realizable patient. A follow-up could compare this pipeline with class weighting alone under the same splits and recall target. Probability calibration and a threshold chosen from explicit costs of missed cases and false alarms would also clarify how to interpret the scores.

## Conclusion

Logistic regression ranked the test records best, with ROC AUC 0.8417. At the validation-selected thresholds, random forest detected 41 of 50 strokes, while SVC produced 76 fewer false alarms and detected two fewer strokes. None reached 85% recall on the held-out set. The validation target defines how thresholds were selected, and the test counts show the detection and alert burden actually observed.
