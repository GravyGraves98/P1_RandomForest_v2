# P1_RandomForests
## How to run the program

1. Make sure coding environment is appropriately set up (all libraries
   are at the top of each python file).
2. In **configuration_files** directory, adjust parameters to
desired setting in config1.yaml file. The values you chose must 
follow these guidelines otherwise you will get a **ValueError**:
- action_type must be one of the following: ["test", "validate"]
- model_type must be one of the following: ["decision_tree", "random_forest"]
- ig_type must be one of the following: ["entropy", "mis_error", "gini"]
- alpha_level must be a float in the range [0.01 - 0.9]
- min_sample_split must be an int in the range [2 - 40]
- max_depth must be an int in the range [1 - 100]
- num_features must be an int in the range [1 - 20]
- num_trees must be an int in the range [1 - 50] 
***(set to 1 if model_type=decision_tree)*** 
3. Once you had set your configurations, make sure to *save* your 
changes to the config file, once you've done this, you only need to 
run the main.py file as normal and the program will tell you what 
action you are running early on and once the program finishes it will 
print out a program run report to the terminal which will verify the 
config settings you ran the program runtime, and if applicable, it will 
output accuracy.
4. To access the input dataset, go to the data\input. To access any output
the program generates, go to data\output within the data folder of this project.
The program is set up to read in files from the input folder, however, if you
utilize a different file than the provided train.csv and test.csv, you will need
to manually change this in main.py.
***
## File Manifest
Describe each file in our program with one sentence.
1. main: This file trains and evaluates Decision Tree and Random 
Forest classifiers for fraud detection, handling data processing, model 
configuration, and prediction output based on YAML configuration files.
2. dt_classifier: This file defines a Decision Tree classifier class, 
capable of building decision trees for binary or multiclass classification 
tasks by recursively splitting training data to maximize information gain and 
utilizing parallelization for optimal threshold finding.
3. rt_classifier: This file implements a RandomForest class that constructs 
a random forest classifier by bootstrapping training data to train multiple 
Decision Tree models, and predicts outcomes on validation data through majority 
voting among the ensemble of trees.
4. helper_functions: This file provides utility functions for reading 
configurations, data processing, calculating information gain, balanced accuracy, 
and chi-square statistics, and it supports operations for decision trees and random 
forests in machine learning tasks.

## Project Collaborators and Contributions
#### Team Name: We don't have a team name but on Kaggle, "Ester Aguilera" submitted for the team
#### Ester: 
- Created and set up repo and development environment. 
- Organized and led team meetings every week. 
- Authored all content in README except for my teammates 
  list of contributions below this. 
- Kept record of and created all tests for this project. 
- Performed significant testing in all stages of project. 
- Set up our report and it's sections based on rubric. 
- Wrote the following sections in report: 2.2, 3 and part
  of 4.1 and part of 4.2
- Performed information gain experiments for project. 
- Wrote data visualization code for experiments 
  (experiments_visualization.ipynb) 
- Wrote the following code: 
  - all of main.py (Jacob wrote code to write results 
  from test.csv to new and appropriately formatted csv file) 
  - rt_classifier (collaboration with Manju) 
  - dt_classifer: Decision Tree class and all of its 
  methods (Jacob parallelized code in build_tree, 
  Manju wrote Node class)
#### Jacob: 
- Implemented each form of information gain and chi-square. 
- Implemented parallelization into build_tree function to run faster.
- Wrote 2.2 Different Alpha Values for Chi-Square Calculation in Project Report
- Wrote 4.2 Improving Performance in Project Report
#### Manju:
- Participated in every meeting for brainstorming ideas.
- Performed significant testing for both decision tree and Ramdom forest for tuning hyperparamters.
- Wrote the 4.1 Improving Accuracy section of report
- Wrote down the following code:
  - dt_classifier: Node class
  - helper_function: calc_balanced_accuracy
  - rt_classifier: Written all the code for random forest in collaboration with  Ester from the beginning.

## Kaggle Submission
- Kaggle Score (of final entry) : 0.70283
- Team Name on Kaggle : "Ester Aguilera"
- Accuracy : 0.70283
- Date Run (of final entry) : 03/09/24
***
## For Devs: How to set up the project locally
We will be utilizing the following:
- Python 3.12.1
- Pycharm 2022.2.5 (Community Edition)
- Pandas 2.2.0 (install/add on Pycharm)
- Numpy 1.26.3 (install/add on Pycharm)
- Scipy 1.12.0 (install/add on Pycharm)
- scikit-learn 1.4.0 (install/add on Pycharm)
- pip (if you don't already have it; steps below)
```commandline
curl https://bootstrap.pypa.io/get-pip.py -o get-pip.py
python3 get-pip.py
pip --version
```
- Kaggle API 1.6.5 (installation below)
  - Go to https://www.kaggle.com/settings/account and "create a new API token".
  - This will download a kaggle.json file you will need. 
  - Commands below are for Mac/Linux but process should be similar for Windows.
  - Line 1 installs kaggle; if you get permission errors, try: ```pip install --user kaggle```.
  - Line 2 is to move the kaggle.json file you downloaded to ~/.kaggle/kaggle.json.
  - Line 3 is to ensure that other users of your computer do not have read access to your credentials.
  - Line 4 is to ensure your have the correct API version.
```commandline
pip install kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
kaggle --version
```

**To install or add packages on Pycharm**, go to Pycharm's
settings and type in "interpreter"; select "python interpreter"
which should show you a list of your currently added python packages.
Here you can install any packages your missing. Some packages may already 
installed and only need to be added.


**Clone the project repo** using the lobogit repo URL (ssh/https).
Remember to always pull before pushing anything to prevent version 
conflicts & please add a commit message to all commits.

In order to **download the project data** you must first install the Kaggle API.
After you've done all the steps, on the terminal, navigate to where you want to 
dump the data files and run the following command:
```commandline
kaggle competitions download -c cs429529-project1-random-forests
```

***If you have any issues setting up the environment, please DM 
me on discord. - Ester***
## Tools we are allowed to use:
- Pandas library to deal with our data
- train_test_split or other data split methods from skleanr.model_selection
  (**we will be using scikit-learn** instead of skleanr since the latter is a 
   deprecated library)
- Any visualization tool or analysis library to obtain insights from your 
results
- scipy.stats.chi2.ppf

## Project goal

Code the following from scratch:
- Decision tree that uses IG as split criterium and chi square as alternate 
termination rule.
- Implement Information Gain (IG) with: 1. Entropy, 2. Gini Index, 3. Misclassification Error
- Implement a random forest based on your decision tree and any criteria 
of your choosing.

Perform the following experiments:

1. Compare & contrast the trees built by IG with entropy, gini index & ME, 
in terms of their structural properties and accuracy. Include for example 
maximum depth, average depth, average accuracy, etc.
2. Use chi-square as a termination rule with alpha = 0.01, 0.05, 0.1, 0.25, 
0.5, 0.9. Compare & contrast the resulting trees.

***

## Major Changes in Version 2.0
1. Most function names have been changed
2. Functions that could be moved outside of Decision Tree file have begun to be moved into
a helper_functions file. 
3. Previously our program was using entropy to calculate the parent's impurity for both
gini and misclassification error which was very wrong of course so that was corrected, however,
it created major issues when running the program using mis_error. More details in #3.
4. **representative_class()/_most_common_label()** now handles cases where y is empty in which
case it will return the most common class. This issue only happened whenever we ran a corrected
version of our program using ig_type=mis_error. The issue never happened with gini index or
entropy.


## Program Flow

    # PROCESS DATA:
    # (1) Split data into: IDs, Cat. features, Num. features, Classes
    # (2) Imputate numerical & categorical features
    # (3) Encode categorical features
    # (4) Concatenate num + cat features back into one
    # (5) TODO: attach IDs back to corresponding rows of features/classes
    # (6) Split data into "train" and "test" 
    # MAKE DTs -> TRAIN -> PREDICT -> TEST ACCURACY
    # TESTING ACCURACY:
    # 1. Calculate the True Negative(TN), FalsePositive(FP), FalseNegative (FN)
    #    and TruePositive(TP) and put them in an array
    # 2. Calculate True Positive Rate(TPR) and True Negative Rate(TNR)
    # 3. Calculate Balanced Accuracy
    # Process is available to be implemented via entropy, mis. class error
    # and gini index.


    # Random Forest
    # TRAIN:
    # - Get a subset of the dataset
    # - Create a DT
    # - Repeat for as many times as the number of trees
    # TEST:
    # - Get the predictions from each tree
    # - Classification: hold a majority vote
    # - Regression: get the mean of the predictions

