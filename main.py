import random
import time
import pandas as pd
from sklearn.model_selection import train_test_split
from dt_classifier import DecisionTree
from rt_classifier import RandomForest
from helper_functions import *


# Program Version 3.54
def main():
    # READ IN FILES
    # todo: add in config file + read_config()
    df_train_val = pd.read_csv("data/input/train.csv")
    df_test = pd.read_csv("data/input/test.csv")

    # CONFIGURATIONS
    # todo: make alpha an actual field of all classes that use it
    action_type = "test"
    model_type = "random_forest"
    ig_type = "entropy"
    alpha_level = "0.05"
    min_sample_split = 10
    max_depth = 45
    num_features = 5
    num_trees = 1

    # TRAINING / VALIDATING
    X, y, train_trans_ID = process_data(df_train_val, "validate")  # We won't actually need or use these trans_IDs
    X_train, X_validation, y_train, y_validation = (
        train_test_split(X, y, test_size=0.2, random_state=1234, stratify=y))

    accuracy = None
    run_ID = random.randint(1, 10000)
    print("Run ID: ", run_ID)

    # todo: one last round of renaming variables
    if action_type == "validate":
        if model_type == "decision_tree":
            print("Training Decision Tree Classifier in VALIDATE mode...")
            dt_model = DecisionTree(X_train, y_train, ig_type=ig_type, node_split_min=min_sample_split,
                                    max_depth=max_depth, num_features=num_features)
            dt_prediction = dt_model.predict(X_validation)
            accuracy = calc_balanced_accuracy(y_validation, dt_prediction)
        elif model_type == "random_forest":
            print("Training Random Forest Classifier in VALIDATE mode...")
            random_forest = RandomForest(ig_type=ig_type, node_split_min=min_sample_split,
                                         max_depth=max_depth, num_features=num_features, num_trees=num_trees)
            rf_prediction = random_forest.build_classifier(X_train, y_train, X_validation)
            accuracy = calc_balanced_accuracy(y_validation, rf_prediction)
        else:
            print("model_type ERROR\n")
    elif action_type == "test":
        # y_test is empty and won't be used
        X_test, y_empty, test_trans_ID = process_data(df_test, "test")
        if model_type == "decision_tree":
            print("Training Decision Tree Classifier in TEST mode...")
            dt_model = DecisionTree(X_train, y_train, ig_type=ig_type, node_split_min=min_sample_split,
                                    max_depth=max_depth, num_features=num_features)
            dt_prediction = dt_model.predict(X_test)
            df_dt_pred = pd.DataFrame({'TransactionID': test_trans_ID, 'isFraud': dt_prediction})
            df_dt_pred.to_csv(f"data/output/dt_{run_ID}.csv", index=False)
            pass
        elif model_type == "random_forest":
            print("Training Random Forest Classifier in TEST mode...")
            # Random Forests Classifier
            random_forest = RandomForest(ig_type=ig_type, node_split_min=min_sample_split,
                                         max_depth=max_depth, num_features=num_features, num_trees=num_trees)
            rf_prediction = random_forest.build_classifier(X_train, y_train, X_test)
            predictions_rf = pd.DataFrame({'TransactionID': test_trans_ID, 'isFraud': rf_prediction})
            predictions_rf.to_csv(f"data/output/kaggle_{run_ID}.csv", index=False)
        else:
            print("model_type ERROR\n")
    else:
        print("Action type ERROR\n")

    print("Accuracy: ", accuracy)
    # todo: add in print_run_report(config, accuracy, run_ID)

    # # Decision Tree Classifier
    # dt_model = DecisionTree(X_train, y_train, ig_type=impurity_type,
    #                         node_split_min=10, max_depth=45, num_features=5)  # TRAIN
    # dt_prediction = dt_model.predict(X_test)  # PREDICT
    # accuracy = calc_balanced_accuracy(y_validation, dt_prediction)  # MEASURE ACCURACY
    # print("Decision Tree Classifier: Using ",
    #       impurity_type, " our balanced accuracy is: ", accuracy)

    # # # Random Forests Classifier
    # random_forest = RandomForest(ig_type=ig_type, node_split_min=min_sample_split,
    #                              max_depth=max_depth, num_features=num_features, num_trees=num_trees)
    # VALIDATING
    # rf_prediction = random_forest.build_classifier(X_train, y_train, X_validation)
    # accuracy = calc_balanced_accuracy(y_validation, rf_prediction)
    # print("Random Forest Classifier: Using ",
    #       impurity_type, " our balanced accuracy is: ", accuracy)
    # TESTING
    # rf_prediction = random_forest.build_classifier(X_train, y_train, X_test)
    # predictions_rf = pd.DataFrame({'TransactionID': test_trans_ID, 'isFraud': rf_prediction})
    # predictions_rf.to_csv(f"data/output/kaggle_{run_ID}.csv", index=False)
    # predictions_rf.to_csv(f"C:/Users/Ester/Desktop/rf_predictions/{run_ID}.csv", index=False)


if __name__ == '__main__':
    start_time = time.time()
    main()
    time_elapsed = time.time() - start_time
    print('Runtime (secs): ', time_elapsed)