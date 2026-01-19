## this file contains the code to classify the papers

# classification is done with a ML model using the LLM generated table
# or
# classification is done directly with the LLM (either full paper text or abstract)


import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from llm_handler import LLMHandler
from prompts import PROMPTS
from pdf_reader import PaperReader


AUTHORIZED_MODELS = ["decision_tree", "linear_regression", "log_regression_threshold"]


def optimize_DT(x_train: pd.DataFrame,
                y_train: pd.DataFrame,
                verbose: int = 0) -> dict:
    """
    Optimize a decision tree classifier on the given training set using  gridsearchCV

    Parameters
    ----------
    x_train : pd.DataFrame
        The training set containing the papers information. Must contain a column 'decision' with the decision for each paper.
    y_train : pd.DataFrame
        The labels for the training set
    verbose : int, default=0
        Verbosity degree

    Returns
    -------
    dict
        A dictionary with the best hyperparameters found by the grid search.
    """
    params = {
        "criterion": ["gini", "entropy"],
        "max_depth": [2, 3, 4],
        "min_samples_split": np.arange(2, 11, 1),
        "min_samples_leaf": np.arange(1, 11, 1),
        "min_impurity_decrease": np.arange(0.0, 0.5, 0.05)
    }
    dt = DecisionTreeClassifier()
    grid_search = GridSearchCV(dt, params, cv=3, scoring="accuracy", n_jobs=-1)
    grid_search.fit(x_train, y_train)
    best_params = grid_search.best_params_
    if verbose > 0:
        print(f"Best parameters for decision tree classifier: {best_params}")
        print(f"Best score: {grid_search.best_score_:.4f}")
    return best_params


def log_regression_threshold(X_train: pd.DataFrame,
                             train_ids: pd.Series,
                             y_train: pd.DataFrame,
                             X_test: pd.DataFrame,
                             test_ids: pd.Series,
                             prop_rejected_test: float = 0.5,
                             verbose: int = 0):
    """
    Classify the papers using a logistic regression model with a threshold to decide which papers are accepted or rejected.
    Threshold can be set by the user, recommended to set it according to the acceptance rate of the conference.

    Parameters
    ----------
    X_train : pd.DataFrame
        The training set containing the papers information. Must contain a column 'decision' with the decision for each paper.
    train_ids : pd.Series
        The ids for the training set, ordered as in X_train
    y_train : pd.DataFrame
        The labels for the training set
    X_test : pd.DataFrame
        The test set containing the papers information. Must contain a column 'decision' with the decision for each paper.
    test_ids : pd.Series
        The ids for the test set, ordered as in X_test
    prop_rejected_test : float, default=0.5
        The proportion of papers to classify as rejected in the test set. Papers from test set are first ranked by their probability of being rejected, then the top prop_rejected_test are classified as rejected.
    verbose : int, default=0
        Verbosity degree

    Returns
    -------
    y_train_pred : pd.DataFrame
        The predictions for the training set.
    y_test_pred : pd.DataFrame
        The predictions for the test set.
    log_reg : LogisticRegression
        The trained logistic regression model.
    """
    log_reg = LogisticRegression()
    log_reg.fit(X_train, y_train)
    coefs = log_reg.coef_
    intercept = log_reg.intercept_

    # show most important features
    if verbose > 0:
        print(f"Intercept: {intercept[0]:.3f}")
        feat_importance = {feat: value for feat, value in zip(X_train.columns, coefs[0])}
        feat_importance = dict(sorted(feat_importance.items(), key=lambda item: abs(item[1]), reverse=True))
        print("Feature importance:")
        for feat, value in feat_importance.items():
            print(f"  {feat:<15s}: {value:.3f}")

    # get train preds
    train_pred = log_reg.predict(X_train)
    train_pred_df = pd.DataFrame({"id": train_ids, "decision": train_pred})
    train_pred_df["decision"] = train_pred_df["decision"].apply(lambda x: "accepted" if x == 1 else "rejected")

    # get test preds with threshold
    class_idx_rejected = log_reg.classes_.tolist().index(0)  # find at which index in the model the class 0 (rejected) is located
    probas_test_rejected = log_reg.predict_proba(X_test)[:, class_idx_rejected]
    ids_probas_test = [(id, proba) for id, proba in zip(test_ids, probas_test_rejected)]
    ranked_test = sorted(ids_probas_test, key=lambda x: x[1], reverse=True)  # most likely to be rejected are first in the list
    n_rejected_test = int(len(X_test) * prop_rejected_test)
    rejected_ids = [id for id, _ in ranked_test[:n_rejected_test]]
    
    threshold_proba = ranked_test[n_rejected_test - 1][1]   # also reject papers after threshold that may have the same probability
    for id, proba in ranked_test[n_rejected_test:]:
        if proba == threshold_proba:
            rejected_ids.append(id)
        else:
            break

    test_pred = ["rejected" if id in rejected_ids else "accepted" for id in test_ids]
    test_pred_df = pd.DataFrame({"id": test_ids, "decision": test_pred})
    return train_pred_df, test_pred_df, log_reg


def classify_papers(table_values_train: pd.DataFrame,
                    table_values_test: pd.DataFrame,        # for log reg threshold this should be the rejected version (not merged)
                    model: str = "decision_tree",
                    verbose: int = 0
                    ):
    """
    Classify the given papers as Accepted or Rejected using their information in the table.

    Parameters
    ----------
    table_values_train : pd.DataFrame
        The training set containing the papers information. Must contain a column 'decision' with the decision for each paper.
    table_values_test : pd.DataFrame
        The test set containing the papers information. Must contain a column 'decision' with the decision for each paper.
    model : str, default="decision_tree"
        The model to use for classification.
    verbose : int, default=0
        Verbosity degree

    Returns
    -------
    dict, model, encoder
        A dictionary with the following scores for the test set: accuracy, precision, recall, f1-score.
        model : sklearn model
        encoder : OneHotEncoder
    """
    if model not in AUTHORIZED_MODELS:
        raise ValueError(f"Model {model} not supported. Only {AUTHORIZED_MODELS} are supported.")
    
    train_df = table_values_train.copy()
    test_df = table_values_test.copy()

    X_train = train_df.drop(columns=["decision", "id"], errors="ignore")
    y_train = train_df["decision"].apply(lambda x: 1 if x == "accepted" else 0)
    X_test = test_df.drop(columns=["decision", "id"], errors="ignore")
    y_test = test_df["decision"].apply(lambda x: 1 if x == "accepted" else 0)

    # One-hot encode the features
    cols_to_encode = X_train.select_dtypes(include=["object"]).columns.tolist()
    encoder = None
    if len(cols_to_encode) > 0:
        encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        X_train_encoded = encoder.fit_transform(X_train[cols_to_encode])
        X_test_encoded = encoder.transform(X_test[cols_to_encode])
        X_train_encoded = pd.DataFrame(X_train_encoded, columns=encoder.get_feature_names_out(cols_to_encode)).reset_index(drop=True)
        X_test_encoded = pd.DataFrame(X_test_encoded, columns=encoder.get_feature_names_out(cols_to_encode)).reset_index(drop=True)
        X_train = X_train.drop(cols_to_encode, axis=1).reset_index(drop=True)
        X_test = X_test.drop(cols_to_encode, axis=1).reset_index(drop=True)
        X_train = pd.concat([X_train, X_train_encoded], axis=1).reset_index(drop=True)
        X_test = pd.concat([X_test, X_test_encoded], axis=1).reset_index(drop=True)

    # train classifier
    clf = None
    if model == "decision_tree":
        best_params = optimize_DT(X_train, y_train, verbose=verbose)
        clf = DecisionTreeClassifier(**best_params)
    elif model == "linear_regression":
        clf = LinearRegression()
    elif model == "log_regression_threshold":
        accept_rate = y_train.value_counts(normalize=True).get(1, 0.0)
        if verbose > 0:
            print(f"Using acceptance rate of {accept_rate:.3f} from training set to set rejection proportion in test set.")
        train_pred_df, test_pred_df, clf = log_regression_threshold(
            X_train,
            train_df["id"],
            y_train,
            X_test,
            test_df["id"],
            prop_rejected_test=1 - accept_rate,
            verbose=verbose
        )
        return train_pred_df, test_pred_df, clf, encoder
    else:
        raise ValueError(f"Model {model} not supported. Only {AUTHORIZED_MODELS} are supported.")
    
    clf.fit(X_train, y_train)
    y_train_pred = clf.predict(X_train)
    y_pred = clf.predict(X_test)

    # convert preds to dataframe
    train_pred_df = pd.DataFrame(train_df["id"], columns=["id"])
    train_pred_df["decision"] = y_train_pred
    test_pred_df = pd.DataFrame(test_df["id"], columns=["id"])
    test_pred_df["decision"] = y_pred

    train_pred_df["decision"] = train_pred_df["decision"].apply(lambda x: "accepted" if x == 1 else "rejected")
    test_pred_df["decision"] = test_pred_df["decision"].apply(lambda x: "accepted" if x == 1 else "rejected")

    return train_pred_df, test_pred_df, clf, encoder


def evaluate_papers_predictions(predictions: pd.DataFrame,
                                ground_truth: pd.DataFrame,
                                ):
    """
    Evaluate the predictions of the papers classification according to different metrics.
    Considered metrics are accuracy, precision, recall and f1-score.

    Parameters
    ----------
    predictions : pd.DataFrame
        The predictions of the papers classification. Must contain two columns: 'id' and 'decision'.
    ground_truth : pd.DataFrame
        The ground truth of the papers classification. Must contain columns: 'id' and 'decision'.

    Returns
    -------
    dict
        A dictionary with the following scores: accuracy, precision, recall, f1-score.    
    """
    if len(predictions) != len(ground_truth):
        raise ValueError(f"Predictions and ground truth must have the same length, {len(predictions)} != {len(ground_truth)}")
    if 'id' not in predictions.columns or 'decision' not in predictions.columns:
        raise ValueError("Predictions must contain 'id' and 'decision' columns.")
    if 'id' not in ground_truth.columns or 'decision' not in ground_truth.columns:
        raise ValueError("Ground truth must contain 'id' and 'decision' columns.")
    y_true = ground_truth["decision"].apply(lambda x: 1 if x == "accepted" else 0)
    y_pred = predictions["decision"].apply(lambda x: 1 if x == "accepted" else 0)

    scores = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred),
        "distribution_truth": {
            "accepted": y_true.value_counts(normalize=True).get(1, 0.0),
            "rejected": y_true.value_counts(normalize=True).get(0, 0.0)
        },
        "distribution_pred": {
            "accepted": y_pred.value_counts(normalize=True).get(1, 0.0),
            "rejected": y_pred.value_counts(normalize=True).get(0, 0.0)
        }
    }
    return scores





def classify_papers_all(papers_table: pd.DataFrame,    # TODO: modify for train and test + model optimization on train set
                        model: str = "decision_tree",
                        ):
    """
    Classify the given papers as Accepted or Rejected using their information in the table.
    
    Parameters
    ----------
    papers_table : pd.DataFrame
        The table containing the papers information. Must contain a column 'decision' with the decision for each paper.
    model : str, default="decision_tree"
        The model to use for classification. Currently only 'decision_tree' is supported.

    Returns
    -------
    float
        The accuracy of the classification on the test set.
    """
    if model not in AUTHORIZED_MODELS:
        raise ValueError(f"Model {model} not supported. Only {AUTHORIZED_MODELS} are supported.")
    
    n_folds = 3
    X = papers_table.drop(columns=["decision"])
    y = papers_table["decision"].apply(lambda x: 1 if x == "accepted" else 0)

    # One-hot encode the features
    cols_to_encode = X.select_dtypes(include=["object"]).columns.tolist()
    if len(cols_to_encode) > 0:
        encoder = OneHotEncoder(sparse_output=False)
        X_encoded = encoder.fit_transform(X[cols_to_encode])
        X_encoded = pd.DataFrame(X_encoded, columns=encoder.get_feature_names_out(cols_to_encode)).reset_index(drop=True)
        X = X.drop(cols_to_encode, axis=1).reset_index(drop=True)
        X = pd.concat([X, X_encoded], axis=1).reset_index(drop=True)

    # Train a decision tree classifier
    if model == "decision_tree":
        clf = DecisionTreeClassifier()
    elif model == "linear_regression":
        clf = LinearRegression()
    cross_val_scores = cross_val_score(clf, X, y, cv=n_folds, scoring="accuracy")

    print(f"True y distribution:\n{y.value_counts(normalize=True)}", flush=True)
    print(f"Cross-validation scores: {cross_val_scores}")
    print(f"Mean accuracy: {cross_val_scores.mean():.2f}")
    print(f"Standard deviation: {cross_val_scores.std():.2f}")


    





def classify_papers_llm(llm_handler: LLMHandler,
                        papers: pd.DataFrame,
                        paper_text: str = "full",
                        temp: float = 0.0,
                        folder: str = "iclr25_papers",
                        save_filename: str = None) -> dict:
    """
    Classify the given papers as Accepted or Rejected using only the LLM.

    Parameters
    ----------
    llm_handler : LLMHandler
        The LLM to use for classification
    papers : pd.DataFrame
        The papers to classify, must have column 'decision'
    paper_text : str, default="full"
        The type of text to use for classification. If "full", the full paper text is used. If "abstract", only the abstract is used.
    temp : float, default=0.0
        The temperature to use for the LLM generation. 0.0 means deterministic output.
    folder : str, default="iclr25_papers"
        The folder where the papers are stored. Folder is added to the filename of the papers to load them.
    save_filename : str, default=None
        If provided, the classification predictions will be saved to this file as a CSV file.
        
    Returns
    -------
    dict
        A dictionary with the classification scores for the given papers.
    """
    if paper_text not in ["full", "abstract"]:
        raise ValueError(f"paper_text must be 'full' or 'abstract', got {paper_text} instead.")

    system_prompt = PROMPTS["system_classification"]
    decisions = []  # list of dict with 'id' and 'decision' keys
    reader = PaperReader()
    answers_count = {"accepted": 0, "rejected": 0, "failure": 0}
    papers = papers.reset_index(drop=True, inplace=False)

    for i, row in papers.iterrows():
        id = row["id"]
        title = row["title"]

        if paper_text == "abstract":
            text = row["abstract"]
        else:
            decision = row["decision"]
            text = reader.read_file(f"{folder}/{row['pdf_filename']}", decision, [], title)
        
        prompt = PROMPTS["classification"]
        prompt = prompt.format(title=title, paper=text)

        # check if prompt is too long
        try:
            tok_prompt = llm_handler.tokenizer(prompt)
        except TypeError as e:
            print(f"Error tokenizing prompt for paper {id}, likely due to invalid characted. Skipping paper.", flush=True)
            answers_count["failure"] += 1
            continue

        if len(tok_prompt["input_ids"]) > llm_handler.token_limit:
            print(f"Prompt for paper {id} is too long ({len(tok_prompt['input_ids'])} tokens). Skipping paper.", flush=True)
            answers_count["failure"] += 1
            continue

        do_sample = temp > 0.0
        answer = llm_handler.generate_text(
            prompt_history=[{"role": "system", "content": system_prompt},
                            {"role": "user", "content": prompt}],
            max_new_tokens=4,
            temperature=temp,
            do_sample=do_sample
        )
        answer = answer.strip().lower()

        # print(prompt)
        # print(f"--Answer: {answer}\n", flush=True)
        # print(f"paper {id}: {answer} - {title}", flush=True)

        if "accepted" in answer:
            decision = "accepted"
            answers_count["accepted"] += 1
        elif "rejected" in answer:
            decision = "rejected"
            answers_count["rejected"] += 1
        else:
            answers_count["failure"] += 1
            decision = None
            print(f"Failed to classify paper {id} with title '{title}'. Got answer:\n'{answer}'")

        if decision is not None:
            decisions.append({"id": id, "decision": decision})
    
        if i % 25 == 0:
            print(f"{i}/{len(papers)}...", flush=True)

    print(f"Recap of answers:\n  Accepted: {answers_count['accepted']}\n  Rejected: {answers_count['rejected']}\n  Failure: {answers_count['failure']}", flush=True)

    decisions_df = pd.DataFrame(decisions)
    return decisions_df





