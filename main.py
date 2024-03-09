import random
import time
import pandas as pd
from sklearn.model_selection import train_test_split
from dt_classifier import DecisionTree
from rt_classifier import RandomForest
from helper_functions import *


# Program Version 3.56
def main():
    # READ IN FILES
    # todo: add in config file + read_config()
    config = read_config("configuration_files/config1.yaml")
    df_train_val = pd.read_csv("data/input/train.csv")
    df_test = pd.read_csv("data/input/test.csv")

    # Access specific configurations
    action_type = config['action_type']
    model_type = config['model_type']
    ig_type = config['ig_type']
    alpha_level = float(config['alpha_level'])
    min_sample_split = config['min_sample_split']
    max_depth = config['max_depth']
    num_features = config['num_features']
    num_trees = config['num_trees']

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
            dt_model = DecisionTree(X_train, y_train, ig_type=ig_type, alpha_level=alpha_level,
                                    node_split_min=min_sample_split, max_depth=max_depth,
                                    num_features=num_features)
            dt_prediction = dt_model.predict(X_validation)
            accuracy = calc_balanced_accuracy(y_validation, dt_prediction)
        elif model_type == "random_forest":
            print("Training Random Forest Classifier in VALIDATE mode...")
            random_forest = RandomForest(ig_type=ig_type, alpha_level=alpha_level,
                                         node_split_min=min_sample_split, max_depth=max_depth,
                                         num_features=num_features, num_trees=num_trees)
            rf_prediction = random_forest.build_classifier(X_train, y_train, X_validation)
            accuracy = calc_balanced_accuracy(y_validation, rf_prediction)
        else:
            print("model_type ERROR\n")
    elif action_type == "test":
        # y_test is empty and won't be used
        X_test, y_empty, test_trans_ID = process_data(df_test, "test")
        if model_type == "decision_tree":
            print("Training Decision Tree Classifier in TEST mode...")
            dt_model = DecisionTree(X_train, y_train, ig_type=ig_type, alpha_level=alpha_level,
                                    node_split_min=min_sample_split, max_depth=max_depth,
                                    num_features=num_features)
            dt_prediction = dt_model.predict(X_test)
            df_dt_pred = pd.DataFrame({'TransactionID': test_trans_ID, 'isFraud': dt_prediction})
            df_dt_pred.to_csv(f"data/output/dt_{run_ID}.csv", index=False)
            pass
        elif model_type == "random_forest":
            print("Training Random Forest Classifier in TEST mode...")
            # Random Forests Classifier
            random_forest = RandomForest(ig_type=ig_type, alpha_level=alpha_level,
                                         node_split_min=min_sample_split, max_depth=max_depth,
                                         num_features=num_features, num_trees=num_trees)
            rf_prediction = random_forest.build_classifier(X_train, y_train, X_test)
            predictions_rf = pd.DataFrame({'TransactionID': test_trans_ID, 'isFraud': rf_prediction})
            predictions_rf.to_csv(f"data/output/kaggle_{run_ID}.csv", index=False)
        else:
            print("model_type ERROR\n")
    else:
        print("Action type ERROR\n")

    print("Accuracy: ", accuracy)
    # todo: add in print_run_report(config, accuracy, run_ID)
    print_run_report(config, accuracy, run_ID)


if __name__ == '__main__':
    start_time = time.time()
    main()
    time_elapsed = time.time() - start_time
    print('Runtime (secs): ', time_elapsed)
