import pandas as pd
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import roc_auc_score
from utils import prepare_df, convert_str_to_list, prepare_df_generic
import os
from scipy.stats import spearmanr

from sklearn.metrics import accuracy_score

import warnings
warnings.filterwarnings("ignore")


def compute_confusion_matrix(y_test: dict,
                             y_pred: dict,
                             positive_case: str = "accepted",
                             negative_case: str = "rejected") -> dict:
    """
    Compute the confusion matrix given the true and predicted labels.
    positive class is "accepted", negative class is "rejected".

    Parameters
    ----------
    y_test : dict
        Dict mapping paper_id to its true decision ('accepted' or 'rejected').
    y_pred : dict
        Dict mapping paper_id to its predicted decision ('accepted' or 'rejected').
    positive_case : str, optional
        The label for the positive case. Default is "accepted".
    negative_case : str, optional
        The label for the negative case. Default is "rejected".
    """
    conf_matrix = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
    for paper_id in y_pred:
        true_decision = y_test[paper_id]
        pred_decision = y_pred[paper_id]
        if pred_decision == "unclassified":
            continue
        if true_decision == positive_case and pred_decision == positive_case:
            conf_matrix["TP"] += 1
        elif true_decision == negative_case and pred_decision == negative_case:
            conf_matrix["TN"] += 1
        elif true_decision == negative_case and pred_decision == positive_case:
            conf_matrix["FP"] += 1
        elif true_decision == positive_case and pred_decision == negative_case:
            conf_matrix["FN"] += 1
    return conf_matrix


def compute_accuracy(conf_matrix: dict) -> float:
    """
    Compute the accuracy given the confusion matrix.

    Parameters
    ----------
    conf_matrix : dict
        Dict containing the confusion matrix with keys 'TP', 'TN', 'FP', 'FN
    
    Returns
    -------
    float
        Accuracy value
    """
    TP = conf_matrix["TP"]
    TN = conf_matrix["TN"]
    FP = conf_matrix["FP"]
    FN = conf_matrix["FN"]
    return (TP + TN) / (TP + TN + FP + FN)


def compute_precision(conf_matrix: dict) -> float:
    """
    Compute the precision given the confusion matrix.
    Parameters
    ----------
    conf_matrix : dict
        Dict containing the confusion matrix with keys 'TP', 'TN', 'FP', 'FN'
    Returns
    -------
    float
        Precision value
    """
    TP = conf_matrix["TP"]
    TN = conf_matrix["TN"]
    FP = conf_matrix["FP"]
    FN = conf_matrix["FN"]
    if TP + FP == 0:
        return 0.0
    return TP / (TP + FP)


def compute_recall(conf_matrix: dict) -> float:
    """
    Compute the recall given the confusion matrix.

    Parameters
    ----------
    conf_matrix : dict
        Dict containing the confusion matrix with keys 'TP', 'TN', 'FP', 'FN'
    Returns
    -------
    float
        Recall value
    """
    TP = conf_matrix["TP"]
    TN = conf_matrix["TN"]
    FP = conf_matrix["FP"]
    FN = conf_matrix["FN"]
    if TP + FN == 0:
        return 0.0
    return TP / (TP + FN)


def compute_f1_score(conf_matrix: dict) -> float:
    """
    Compute the F1 score given the confusion matrix.

    Parameters
    ----------
    conf_matrix : dict
        Dict containing the confusion matrix with keys 'TP', 'TN', 'FP', 'FN'
    Returns
    -------
    float
        F1 score
    """
    precision = compute_precision(conf_matrix)
    recall = compute_recall(conf_matrix)
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def compute_balanced_accuracy(conf_matrix: dict) -> float:
    """
    Compute the balanced accuracy given the confusion matrix.

    Parameters
    ----------
    conf_matrix : dict
        Dict containing the confusion matrix with keys 'TP', 'TN', 'FP', 'FN'
    Returns
    -------
    float
        Balanced accuracy value
    """
    TP = conf_matrix["TP"]
    TN = conf_matrix["TN"]
    FP = conf_matrix["FP"]
    FN = conf_matrix["FN"]
    sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0.0
    return (sensitivity + specificity) / 2


def compute_original_ranking(papers_df: pd.DataFrame):
    """
    Compute the original ranking of the papers based on the average scores (rating) given by reviewers.

    Parameters
    ----------
    papers_df : pd.DataFrame
        DataFrame containing the papers and their review scores.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns 'id', 'original_ranking', 'average_score'
    """
    scoring_features = ["rating"]
    scores = {}
    for _, row in papers_df.iterrows():
        paper_id = row["id"]
        total_score = 0
        count = 0
        for feature in scoring_features:
            feat_scores = row.get(feature, [])
            if len(feat_scores) > 0:
                feat_scores = convert_str_to_list(feat_scores)
                total_score += sum(feat_scores)
                count += len(feat_scores)
        average_score = total_score / count if count > 0 else 0
        scores[paper_id] = average_score

    ranked_papers_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    ranked_papers = [
        {"id": paper_id, "original_ranking": rank, "average_score": score}
        for rank, (paper_id, score) in enumerate(ranked_papers_scores)
    ]
    ranked_df = pd.DataFrame(ranked_papers)
    return ranked_df


def get_ranking_original(ranked_original: pd.DataFrame, ranked_generated: dict) -> dict:
    """
    Compute the ranking from the original DataFrame.

    Parameters
    ----------
    ranked_original : pd.DataFrame
        DataFrame containing the original rankings with columns 'id', 'average_score' and 'original_ranking'.
    ranked_generated : dict
        Dict mapping the id to the ranking (0 = highest rank = best paper).

    Returns
    -------
    dict
        Dict mapping the id to the ranking (0 = highest rank = best paper)
    """
    rankings = {}
    scores = {}
    for _, row in ranked_original.iterrows():
        paper_id = row["id"]
        if paper_id in ranked_generated:
            scores[paper_id] = row["average_score"]
    ranked_papers_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    rankings = {id: rank for rank, (id, _) in enumerate(ranked_papers_scores)}
    return rankings


def get_ranking_generated(test_df_probas: pd.DataFrame) -> dict:
    """
    Compute the ranking with the probabilities obtained by the logistic regression

    Parameters
    ----------
    test_df_probas : pd.DataFrame
        DataFrame containing the test data with 'id' and 'probas' columns.

    Returns
    -------
    dict
        Dict mapping the id to the ranking (0 = highest rank = best paper)
    """
    scores_dict = {}
    for _, row in test_df_probas.iterrows():
        scores_dict[row["id"]] = row["probas"]
    ranked_papers_scores = sorted(scores_dict.items(), key=lambda x: x[1])
    rankings = {id: rank for rank, (id, _) in enumerate(ranked_papers_scores)}
    return rankings


def compute_spearman_correlation(original_ranking: dict,
                                 generated_ranking: dict) -> float:
    """
    Compute the Spearman correlation between two rankings.

    Parameters
    ----------
    original_ranking : dict
        Dictionary mapping paper_id to its rank in the original ranking.
    generated_ranking : dict
        Dictionary mapping paper_id to its rank in the log regression ranking.
    
    Returns
    -------
    float
        Spearman correlation coefficient between the two rankings.
    """
    assert len(original_ranking) == len(generated_ranking), "Rankings must have the same number of papers."
    n = len(original_ranking)
    diff_ranked_squared_sum = 0
    for paper_id in original_ranking:
        d = original_ranking[paper_id] - generated_ranking[paper_id]
        diff_ranked_squared_sum += d**2
    return 1 - (6 * diff_ranked_squared_sum) / (n * (n**2 - 1))


def classify_all(test_df_probas: pd.DataFrame,
                 n_papers_to_accept: int,
                 positive_case: str = "accepted",
                 negative_case: str = "rejected") -> dict:
    """
    Classify all papers based on their ranking from probabilities and the number of papers to accept.

    Parameters
    ----------
    test_df_probas : pd.DataFrame
        Ranked DataFrame containing the test data with 'id' and 'probas' columns. Best paper is on top.
    n_papers_to_accept : int
        Number of papers to accept.
    positive_case : str, optional
        The label for the positive case. Default is "accepted".
    negative_case : str, optional
        The label for the negative case. Default is "rejected".

    Returns
    -------
    dict
        Dict mapping paper_id to its decision ('accepted' or 'rejected').
    """
    # get ids to accept
    ids_to_accept = test_df_probas["id"].to_list()[:n_papers_to_accept]

    # print("last accepted probability:", test_df_probas["probas"].to_list()[n_papers_to_accept-1])
    
    decisions = {}
    for _, row in test_df_probas.iterrows():
        paper_id = row["id"]
        if paper_id in ids_to_accept:
            decisions[paper_id] = positive_case
        else:
            decisions[paper_id] = negative_case
    return decisions


def classify_top_threshold(test_df_probas: pd.DataFrame,
                           n_papers_to_accept: int,
                           prop_to_reject: float = 0.2,
                           positive_case: str = "accepted",
                           negative_case: str = "rejected") -> dict:
    """
    Classify the top of the ranking (above the conference acceptance rate) as 'accepted'
    and some elements below the acceptance threshold as 'rejected'. Remaining papers are not classified because consider trivial.

    Parameters
    ----------
    test_df_probas : pd.DataFrame
        Ranked DataFrame containing the test data with 'id' and 'probas' columns. Best paper is on top.
    n_papers_to_accept : int
        Number of papers to accept.
    prop_to_reject : float, optional
        Proportion of papers to reject just below the acceptance threshold. Default is 0.2 (20%).
    positive_case : str, optional
        The label for the positive case. Default is "accepted".
    negative_case : str, optional
        The label for the negative case. Default is "rejected".

    Returns
    -------
    dict
        Dict mapping paper_id to its decision ('accepted' or 'rejected').
    """
    # get ids to accept
    ids_to_accept = test_df_probas["id"].to_list()[:n_papers_to_accept]

    # get ids to reject
    n_to_reject = int(prop_to_reject * (len(test_df_probas) - n_papers_to_accept))
    # n_to_reject = n_papers_to_accept
    ids_to_reject = test_df_probas["id"].to_list()[n_papers_to_accept:n_papers_to_accept + n_to_reject]

    decisions = {}
    for _, row in test_df_probas.iterrows():
        paper_id = row["id"]
        if paper_id in ids_to_accept:
            decisions[paper_id] = positive_case
        elif paper_id in ids_to_reject:
            decisions[paper_id] = negative_case
        else:
            decisions[paper_id] = "unclassified"
    return decisions


def classify_top_bottom_n(test_df_probas: pd.DataFrame,
                          n: int,
                          positive_case: str = "accepted",
                          negative_case: str = "rejected") -> dict:
    """
    Classify the top n papers as 'accepted' and the bottom n papers as 'rejected'.
    Remaining papers are not classified.

    Parameters
    ----------
    test_df_probas : pd.DataFrame
        Ranked DataFrame containing the test data with 'id' and 'probas' columns.
    n : int
        Number of top and bottom papers to classify.
    positive_case : str, optional
        The label for the positive case. Default is "accepted".
    negative_case : str, optional
        The label for the negative case. Default is "rejected".

    Returns
    -------
    dict
        Dict mapping paper_id to its decision ('accepted', 'rejected', or 'unclassified').
    """
    # get ids to accept
    ids_to_accept = set(test_df_probas["id"].to_list()[:n])

    # get ids to reject
    ids_to_reject = set(test_df_probas["id"].to_list()[-n:])

    decisions = {}
    for _, row in test_df_probas.iterrows():
        paper_id = row["id"]
        if paper_id in ids_to_accept:
            decisions[paper_id] = positive_case
        elif paper_id in ids_to_reject:
            decisions[paper_id] = negative_case
        else:
            decisions[paper_id] = "unclassified"
    return decisions


def show_feature_importances(log_reg: LogisticRegression):
    """
    Show the feature importances from the logistic regression model.

    Parameters
    ----------
    log_reg : LogisticRegression
        Trained logistic regression model.
    """
    coefs = log_reg.coef_[0]
    intercept = log_reg.intercept_[0]
    feats = {feat: value for feat, value in zip(log_reg.feature_names_in_, coefs)}
    # sorted_feats = dict(sorted(feats.items(), key=lambda item: abs(item[1]), reverse=True))
    print("Feature importances:")
    for feat, importance in feats.items(): #sorted_feats.items():
        print(f"  {feat:<15s}: {importance:.5f}")
    print(f"Intercept       : {intercept:.5f}")


def compute_log_regression(train_df: pd.DataFrame,
                           y_train: pd.Series,
                           test_df: pd.DataFrame,
                           ids_test: list,
                           show_feat_importance: bool = True,
                           mapping_label: dict = {"accepted": 1, "rejected": 0}) -> pd.DataFrame:
    """
    Train the logistic regression model on the train set and get the scores for the test set.

    Parameters:
    ----------
    train_df : pd.DataFrame
        DataFrame containing the training data with features.
    y_train: pd.Series
        Series containing the true labels for the training data.
    test_df : pd.DataFrame
        DataFrame containing the test data with features.
    ids_test : list
        List of paper ids for the test data.
    show_feat_importance : bool, optional
        Whether to show the feature importances after training. Default is True.
    
    Returns
    -------
    pd.DataFrame
        DataFrame containing the test data with additional column 'probas' containing the predicted scores. Ordered by increasing scores (lowest score = best paper).
    """
    # train model
    log_reg = LogisticRegression(max_iter=1000)
    y_train = y_train.map(mapping_label)
    log_reg.fit(train_df, y_train)

    # get test preds
    class_idx_rejected = log_reg.classes_.tolist().index(0)  # find index the 'rejected' (= 0) is located
    test_probas_rejected = log_reg.predict_proba(test_df)[:, class_idx_rejected]

    # with open("log_reg_model.pkl", "wb") as f:
    #     import pickle
    #     pickle.dump(log_reg, f)

    res_test_df = test_df.copy()
    res_test_df["id"] = ids_test
    res_test_df["probas"] = test_probas_rejected

    # show feature importances
    if show_feat_importance:
        show_feature_importances(log_reg)

    # sort according to probas
    res_test_df = res_test_df.sort_values(by="probas", ascending=True).reset_index(drop=True)
    return res_test_df, log_reg


def compute_log_regression_tuning(train_df: pd.DataFrame,
                                  y_train: pd.Series,
                                  test_df: pd.DataFrame,
                                  ids_test: list,
                                  show_feat_importance: bool = True,
                                  mapping_label: dict = {"accepted": 1, "rejected": 0},
                                  validation_folds: int = 5) -> pd.DataFrame:
    # define parameter grid for hyperparameter tuning
    param_grid = {
        "penalty": ["l1", "l2", "elasticnet", None],
        "C": np.arange(0.0, 1.1, 0.005).tolist() + np.arange(1.0, 10.1, 0.5).tolist(),
        "l1_ratio": np.arange(0, 1.1, 0.1).tolist(),
        "fit_intercept": [True, False],
        "max_iter": [1000],
        "solver": ["lbfgs", "liblinear"]
    }
    # create logistic regression model
    log_reg = LogisticRegression()
    # create grid search object
    grid_search = GridSearchCV(estimator=log_reg,
                               param_grid=param_grid,
                               scoring="accuracy",
                               cv=validation_folds,
                               n_jobs=-1,
                               verbose=1)
    # fit grid search to training data
    y_train = y_train.map(mapping_label)
    grid_search.fit(train_df, y_train)

    # get best model
    log_reg = grid_search.best_estimator_
    print("Best hyperparameters found:", grid_search.best_params_)

    # get test preds
    class_idx_rejected = log_reg.classes_.tolist().index(0)  # find index the 'rejected' (= 0) is located
    test_probas_rejected = log_reg.predict_proba(test_df)[:, class_idx_rejected]

    # with open("log_reg_model.pkl", "wb") as f:
    #     import pickle
    #     pickle.dump(log_reg, f)

    res_test_df = test_df.copy()
    res_test_df["id"] = ids_test
    res_test_df["probas"] = test_probas_rejected

    # show feature importances
    if show_feat_importance:
        show_feature_importances(log_reg)

    # sort according to probas
    res_test_df = res_test_df.sort_values(by="probas", ascending=True).reset_index(drop=True)
    return res_test_df, log_reg


def compute_auc_score(test_df_probas: pd.DataFrame, papers: pd.DataFrame) -> float:
    df = test_df_probas.copy()
    df, _ = prepare_df(papers, df, df)
    y_true = df["decision"].map({"accepted": 1, "rejected": 0}).values
    y_scores = - df["probas"].values  # - because lower probas = better paper
    auc = roc_auc_score(y_true, y_scores)
    return auc


def compute_auc_score_generic(test_df_probas: pd.DataFrame, og_df: pd.DataFrame, mapping_label: dict, column_label_name: str) -> float:
    df = test_df_probas.copy()
    df, _ = prepare_df_generic(og_df, df, df, column_label_name)
    y_true = df[column_label_name].map(mapping_label).values
    y_scores = - df["probas"].values  # - because lower probas = better paper
    auc = roc_auc_score(y_true, y_scores)
    return auc


def show_rankings(ranked_original: dict,
                  ranked_generated: dict,
                  original_ranking: pd.DataFrame,
                  test_df_probas: pd.DataFrame,
                  original_df: pd.DataFrame):
    rev_original = {v: k for k, v in ranked_original.items()}
    rev_generated = {v: k for k, v in ranked_generated.items()}

    for i in range(len(ranked_original)):
        id_orig = rev_original[i]
        id_gen = rev_generated[i]
        score_orig = original_ranking[original_ranking["id"] == id_orig]["average_score"].values[0]
        score_gen = test_df_probas[test_df_probas["id"] == id_gen]["probas"].values[0]
        true_label_orig = original_df[original_df["id"] == id_orig]["decision"].values[0]
        true_label_gen = original_df[original_df["id"] == id_gen]["decision"].values[0]
        print(f"{i+1:03}    {id_orig} - {score_orig:.3f} - {true_label_orig}    |    {id_gen} - {score_gen:.3f} - {true_label_gen}")


def compute_baseline_all_rejected(y_test: dict):
    """
    Get the scores for the baseline where all papers are rejected.
    """
    y_pred = {paper_id: "rejected" for paper_id in y_test}
    conf_matrix = compute_confusion_matrix(y_test, y_pred)
    acc = compute_accuracy(conf_matrix)
    prec = compute_precision(conf_matrix)
    rec = compute_recall(conf_matrix)
    f1 = compute_f1_score(conf_matrix)
    bcr = compute_balanced_accuracy(conf_matrix)
    return {
        "n_papers_classified": len(y_pred),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "balanced_accuracy": bcr
    }


def compute_baseline_random(y_test: dict, accept_rate: float):
    """
    Get the scores for the baseline where papers are randomly accepted/rejected based on the acceptance rate.

    Parameters
    ----------
    y_test : dict
        Dict mapping paper_id to its true decision ('accepted' or 'rejected').
    accept_rate : float
        Acceptance rate to use for random classification.
    """
    np.random.seed(42)
    y_pred = {}
    for paper_id in y_test:
        if np.random.rand() < accept_rate:
            y_pred[paper_id] = "accepted"
        else:
            y_pred[paper_id] = "rejected"
    conf_matrix = compute_confusion_matrix(y_test, y_pred)
    acc = compute_accuracy(conf_matrix)
    prec = compute_precision(conf_matrix)
    rec = compute_recall(conf_matrix)
    f1 = compute_f1_score(conf_matrix)
    bcr = compute_balanced_accuracy(conf_matrix)
    return {
        "n_papers_classified": len(y_pred),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "balanced_accuracy": bcr
    }


def compute_baseline_llm(llm_json_test: dict, y_test: dict,
                         ids_n: list, ids_threshold: list,
                         positive= "accepted", negative="rejected",
                         ) -> dict:
    """
    Get the scores for the predictions made by the LLM directly.

    Parameters
    ----------
    llm_json_test : dict
        The JSON generated during the generation phase. Keys correspond to paper ids and must have 'decision' field.
    y_test : dict
        Dict mapping paper_id to its true decision ('accepted' or 'rejected').
    ids_n : list
        list of paper ids to classify, corresponding to the top and bottom n papers
    ids_threshold : list
        list of paper ids to classify, corresponding to the top papers

    Returns
    -------
    dict
        Dict containing the scores for the LLM baseline.
    """
    y_test_llm_all = {}
    y_test_llm_n = {}
    y_test_llm_threshold = {}
    for paper_id in llm_json_test:
        value = llm_json_test[paper_id]["decision"]
        y_test_llm_all[paper_id] = value
        if paper_id in ids_n:
            y_test_llm_n[paper_id] = value
        if paper_id in ids_threshold:
            y_test_llm_threshold[paper_id] = value

    conf_matrix_all = compute_confusion_matrix(y_test, y_test_llm_all, positive_case=positive, negative_case=negative)
    acc_all = compute_accuracy(conf_matrix_all)
    prec_all = compute_precision(conf_matrix_all)
    rec_all = compute_recall(conf_matrix_all)
    f1_all = compute_f1_score(conf_matrix_all)
    bcr_all = compute_balanced_accuracy(conf_matrix_all)

    conf_matrix_n = compute_confusion_matrix(y_test, y_test_llm_n, positive_case=positive, negative_case=negative)
    acc_n = compute_accuracy(conf_matrix_n)
    prec_n = compute_precision(conf_matrix_n)
    rec_n = compute_recall(conf_matrix_n)
    f1_n = compute_f1_score(conf_matrix_n)
    bcr_n = compute_balanced_accuracy(conf_matrix_n)

    conf_matrix_top = compute_confusion_matrix(y_test, y_test_llm_threshold, positive_case=positive, negative_case=negative)
    acc_top = compute_accuracy(conf_matrix_top)
    prec_top = compute_precision(conf_matrix_top)
    rec_top = compute_recall(conf_matrix_top)
    f1_top = compute_f1_score(conf_matrix_top)
    bcr_top = compute_balanced_accuracy(conf_matrix_top)

    return {
        "all": {
            "n_classified": len(y_test_llm_all),
            "accuracy": acc_all,
            "precision": prec_all,
            "recall": rec_all,
            "f1_score": f1_all,
            "balanced_accuracy": bcr_all
        },
        "top_bottom_n": {
            "n_classified": len(y_test_llm_n),
            "accuracy": acc_n,
            "precision": prec_n,
            "recall": rec_n,
            "f1_score": f1_n,
            "balanced_accuracy": bcr_n
        },
        "top_n": {
            "n_classified": len(y_test_llm_threshold),
            "accuracy": acc_top,
            "precision": prec_top,
            "recall": rec_top,
            "f1_score": f1_top,
            "balanced_accuracy": bcr_top
        }
    }


def compute_mean_results(scores: dict) -> dict:
    all_scores = {}
    for fold in scores:
        for key in scores[fold]:
            if isinstance(scores[fold][key], dict):
                if key not in all_scores:
                    all_scores[key] = {}
                for subkey in scores[fold][key]:
                    if isinstance(scores[fold][key][subkey], dict):
                        if subkey not in all_scores[key]:
                            all_scores[key][subkey] = {}
                        for metric in scores[fold][key][subkey]:
                            if metric not in all_scores[key][subkey]:
                                all_scores[key][subkey][metric] = []
                            all_scores[key][subkey][metric].append(scores[fold][key][subkey][metric])
                    else:
                        if subkey not in all_scores[key]:
                            all_scores[key][subkey] = []
                        all_scores[key][subkey].append(scores[fold][key][subkey])
            else:
                if key not in all_scores:
                    all_scores[key] = []
                all_scores[key].append(scores[fold][key])

    mean_scores = {}
    for key in all_scores:
        if isinstance(all_scores[key], dict):
            mean_scores[key] = {}
            for subkey in all_scores[key]:
                if isinstance(all_scores[key][subkey], dict):
                    mean_scores[key][subkey] = {}
                    for metric in all_scores[key][subkey]:
                        mean_scores[key][subkey][metric] = {
                            "mean": np.mean(all_scores[key][subkey][metric]),
                            "std": np.std(all_scores[key][subkey][metric])
                        }
                else:
                    mean_scores[key][subkey] = {
                        "mean": np.mean(all_scores[key][subkey]),
                        "std": np.std(all_scores[key][subkey])
                    }
        else:
            mean_scores[key] = {
                "mean": np.mean(all_scores[key]),
                "std": np.std(all_scores[key])
            }
    return mean_scores


def main_generic(original_df_path,
                 generated_df_path,
                 n_folds,
                 top_n_classif,
                 column_label_name,
                 mapping_label,
                 file_specifier="",
                 threshold_classif=None,
                 show_ranking: bool = True,):
    scores = {}

    for fold in range(n_folds):
        original_df = pd.read_csv(original_df_path)
        generated_df_train = pd.read_csv(f"{generated_df_path}_train/table_generated_train_{fold}{file_specifier}.csv")
        generated_df_test = pd.read_csv(f"{generated_df_path}_test/table_generated_test_{fold}{file_specifier}.csv")

        if top_n_classif * 2 > len(generated_df_test):
            raise ValueError(f"top_n_classif ({top_n_classif}) is too large for the test set size ({len(generated_df_test)}).")
        
        if os.path.exists(f"{generated_df_path}_test/table_generated_test_{fold}{file_specifier}.json"):
            with open(f"{generated_df_path}_test/table_generated_test_{fold}{file_specifier}.json", "r") as f:
                generated_json_test = json.load(f)
        else:
            generated_json_test = None

        # scale values
        scaler = StandardScaler()
        feats_to_scale = generated_df_train.columns.difference(["id", "decision"])
        generated_df_train[feats_to_scale] = scaler.fit_transform(generated_df_train[feats_to_scale])
        generated_df_test[feats_to_scale] = scaler.transform(generated_df_test[feats_to_scale])

        train_df, test_df = prepare_df_generic(original_df, generated_df_train, generated_df_test, column_label_name)
        y_train = train_df[column_label_name]
        y_test = {}
        for _, row in test_df.iterrows():
            y_test[row["id"]] = row[column_label_name]
        train_df = train_df.drop(columns=["id", column_label_name])
        ids_test = test_df["id"].to_list()
        test_df = test_df.drop(columns=["id", column_label_name])
        test_df_probas, _ = compute_log_regression(train_df, y_train, test_df, ids_test,
                                                show_feat_importance=True, mapping_label=mapping_label)

        # get ranking
        # ranked_generated = get_ranking_generated(test_df_probas)
        auc_score = compute_auc_score_generic(test_df_probas, original_df, mapping_label, column_label_name)

        pos_case = list(mapping_label.keys())[0]
        neg_case = list(mapping_label.keys())[1]

        # classify all papers
        if threshold_classif is None:
            threshold_classif = y_train.value_counts(normalize=True).get(pos_case, 0)
        n_to_accept = int(threshold_classif * len(test_df_probas))
        classified_test_all = classify_all(test_df_probas, n_to_accept, positive_case=pos_case, negative_case=neg_case)

        # classify top and bottom n
        classified_test_n = classify_top_bottom_n(test_df_probas, top_n_classif, positive_case=pos_case, negative_case=neg_case)

        # classify top
        classified_test_top = classify_top_threshold(test_df_probas, n_to_accept, prop_to_reject=0.2, positive_case=pos_case, negative_case=neg_case)

        # compute confusion matrices
        conf_matrix_all = compute_confusion_matrix(y_test, classified_test_all, positive_case=pos_case, negative_case=neg_case)
        conf_matrix_n = compute_confusion_matrix(y_test, classified_test_n, positive_case=pos_case, negative_case=neg_case)
        conf_matrix_top = compute_confusion_matrix(y_test, classified_test_top, positive_case=pos_case, negative_case=neg_case)

        # compute metrics
        acc_all = compute_accuracy(conf_matrix_all)
        prec_all = compute_precision(conf_matrix_all)
        rec_all = compute_recall(conf_matrix_all)
        f1_all = compute_f1_score(conf_matrix_all)
        bcr_all = compute_balanced_accuracy(conf_matrix_all)

        acc_n = compute_accuracy(conf_matrix_n)
        prec_n = compute_precision(conf_matrix_n)
        rec_n = compute_recall(conf_matrix_n)
        f1_n = compute_f1_score(conf_matrix_n)
        bcr_n = compute_balanced_accuracy(conf_matrix_n)

        acc_top = compute_accuracy(conf_matrix_top)
        prec_top = compute_precision(conf_matrix_top)
        rec_top = compute_recall(conf_matrix_top)
        f1_top = compute_f1_score(conf_matrix_top)
        bcr_top = compute_balanced_accuracy(conf_matrix_top)

        y_test = {str(int(k)): "positive" if v == pos_case else "negative" for k, v in y_test.items()}        
        baseline_llm = compute_baseline_llm(generated_json_test, y_test, positive="positive", negative="negative")

        scores[fold] = {
            "auc_score": auc_score,
            "all":{
                "n_classified": len(classified_test_all),
                "accuracy": acc_all,
                "precision": prec_all,
                "recall": rec_all,
                "f1_score": f1_all,
                "balanced_accuracy": bcr_all
            },
            "top_bottom_n": {
                "n_classified": top_n_classif * 2,
                "accuracy": acc_n,
                "precision": prec_n,
                "recall": rec_n,
                "f1_score": f1_n,
                "balanced_accuracy": bcr_n
            },
            "top_threshold": {
                "n_classified": n_to_accept,
                "accuracy": acc_top,
                "precision": prec_top,
                "recall": rec_top,
                "f1_score": f1_top,
                "balanced_accuracy": bcr_top
            },
            "baseline_llm": baseline_llm
        }
    return scores


def main(original_papers_path: str,
         generated_papers_path: str,
         top_n_classif: int,
         threshold_classif: float = None,
         n_folds: int = 3,
         file_specifier: str = "",
         print_rankings: bool = True,
         show_feat_importance: bool = True,
         generated_papers_path_train: str = None,
         generated_papers_path_test: str = None,
         original_papers_path_train: str = None,
         original_papers_path_test: str = None):
    """
    Run the full evaluation for all the folds at the given paths.
    Performs the following evaluations:
    - Logistic regression
    - Compute and compare rankings (Spearman correlation)
    - Classify all papers
    - Classify top and bottom n papers
    - Performance measured with accuracy, precision, recall, F1-score

    Parameters
    ----------
    original_papers_path : str
        Path to the CSV file containing the original papers with true decisions.
    generated_papers_path : str
        Path to the folder containing the generated tables for each fold.
    top_n_classif : int
        Number of top and bottom papers to classify.
    threshold_classif : float, optional
        Threshold to apply for classification of all papers. If None, the acceptance rate from the train will be used.
    n_folds: int, optional
        Number of folds to evaluate. Default is 3.
    file_specifier : str, optional
        Specifier to append to the generated table filenames (e.g., "_accepted" or "_rejected"). Default is "".
    show_rankings : bool, optional
        Whether to show the rankings after each fold. Default is True.
    show_feat_importance : bool, optional
        Whether to show the feature importances after training. Default is True.
    generated_papers_path_train : str, optional
        Path to the folder containing the generated tables for the training set. If None, uses generated_papers_path.
    generated_papers_path_test : str, optional
        Path to the folder containing the generated tables for the test set. If None, uses generated_papers_path.
    original_papers_path_train : str, optional
        Path to the CSV file containing the original papers for the training set. If None, uses original_papers_path.
    original_papers_path_test : str, optional
        Path to the CSV file containing the original papers for the test set. If None, uses original_papers_path.
    """
    scores = {}

    for fold in range(n_folds):

        # if fold > 1:
        #     exit()

        # print("---"*20)
        # print(f"Evaluating fold {fold}...")

        if generated_papers_path_train is None:
            generated_papers_path_train = generated_papers_path + "_train"
        if generated_papers_path_test is None:
            generated_papers_path_test = generated_papers_path + "_test"
        if original_papers_path_train is None:
            original_papers_path_train = original_papers_path
        if original_papers_path_test is None:
            original_papers_path_test = original_papers_path

        original_df_train = pd.read_csv(original_papers_path_train)
        original_df_test = pd.read_csv(original_papers_path_test)
        generated_df_train = pd.read_csv(f"{generated_papers_path_train}/table_generated_train_{fold}{file_specifier}.csv")
        generated_df_test = pd.read_csv(f"{generated_papers_path_test}/table_generated_test_{fold}{file_specifier}.csv")

        if top_n_classif * 2 > len(generated_df_test):
            raise ValueError(f"top_n_classif ({top_n_classif}) is too large for the test set size ({len(generated_df_test)}).")

        if os.path.exists(f"{generated_papers_path_test}/table_generated_test_{fold}{file_specifier}.json"):
            with open(f"{generated_papers_path_test}/table_generated_test_{fold}{file_specifier}.json", "r") as f:
                generated_json_test = json.load(f)
        else:
            generated_json_test = None

        # scale values
        # scaler = StandardScaler()
        # feats_to_scale = generated_df_train.columns.difference(["id", "decision"])
        # generated_df_train[feats_to_scale] = scaler.fit_transform(generated_df_train[feats_to_scale])
        # generated_df_test[feats_to_scale] = scaler.transform(generated_df_test[feats_to_scale])

        # if fold == 1:
        #     import pickle
        #     with open("scaler.pkl", "wb") as f:
        #         pickle.dump(scaler, f)

        # compute original ranking
        original_ranking = compute_original_ranking(original_df_test)

        # compute logistic regression probabilities for the test set
        train_df, _ = prepare_df(original_df_train, generated_df_train, generated_df_train)
        _, test_df = prepare_df(original_df_test, generated_df_test, generated_df_test)
        y_train = train_df["decision"]
        y_test = {}
        for _, row in test_df.iterrows():
            y_test[row["id"]] = row["decision"]
        train_df = train_df.drop(columns=["id", "decision"])
        ids_test = test_df["id"].to_list()
        test_df = test_df.drop(columns=["id", "decision"])

        

        test_df_probas, log_reg = compute_log_regression(train_df, y_train, test_df, ids_test, show_feat_importance=show_feat_importance)

        with open(f"log_reg_iclr25_all_fold_{fold}.pkl", "wb") as f:
            import pickle
            pickle.dump(log_reg, f)

        # get train acc
        # train_predictions = log_reg.predict(train_df)
        # train_acc = np.mean(train_predictions == y_train.map({"accepted": 1, "rejected": 0}).to_numpy())
        # print(f"Train acc fold {fold}: {train_acc:.4f}")

        # test_predictions = log_reg.predict(test_df)
        # test_acc = np.mean(test_predictions == pd.Series(y_test).map({"accepted": 1, "rejected": 0}).to_numpy())
        # print(f"Test acc fold {fold}: {test_acc:.4f}")

        # get rankings
        ranked_generated = get_ranking_generated(test_df_probas)
        test_df_probas = test_df_probas.sort_values(by="probas", ascending=True).reset_index(drop=True)
        test_df_probas.to_csv(f"ranked_generated_iclr25_all_fold_{fold}.csv", index=False)
        ranked_original = get_ranking_original(original_ranking, ranked_generated)

        # if fold == 1:
        #     import pickle
        #     with open("ranked_generated.pkl", "wb") as f:
        #         pickle.dump(ranked_generated, f)

        # show rankings
        if print_rankings:
            print()
            show_rankings(ranked_original, ranked_generated, original_ranking, test_df_probas, original_df_test)
            print()

        compare_rankings_original = original_ranking[["id", "average_score"]]
        compare_rankings_generated = test_df_probas[["id", "probas"]]
        compare_rankings_generated["probas"] = -compare_rankings_generated["probas"]
        compare_rankings_merged = compare_rankings_original.merge(compare_rankings_generated, on="id", how="inner")
        spearman_coef, _ = spearmanr(compare_rankings_merged["average_score"], compare_rankings_merged["probas"])

        # compare rankings with spearman correlation
        # spearman_coef = compute_spearman_correlation(ranked_original, ranked_generated)

        # compute AUC score
        auc_score = compute_auc_score(test_df_probas, original_df_test)

        # classify all papers
        if threshold_classif is None:
            threshold_classif = y_train.value_counts(normalize=True).get("accepted", 0)
        n_papers_to_accept = int(threshold_classif * len(test_df_probas))
        print(f"Classifying top {n_papers_to_accept} papers as accepted based on threshold_classif = {threshold_classif:.2f}...")
        classified_test_all = classify_all(test_df_probas, n_papers_to_accept)
        
        # classify top and bottom n papers
        classified_test_n = classify_top_bottom_n(test_df_probas, top_n_classif)

        # classify top with threshold
        classified_test_threshold = classify_top_threshold(test_df_probas, n_papers_to_accept, prop_to_reject=0.2)
        n_classif_threshold = sum(1 for v in classified_test_threshold.values() if v != "unclassified")

        # get ids classified in each case
        ids_classified_n = [paper_id for paper_id, decision in classified_test_n.items() if decision != "unclassified"]
        ids_classified_threshold = [paper_id for paper_id, decision in classified_test_threshold.items() if decision != "unclassified"]

        # compute confusion matrices
        conf_matrix_all =   compute_confusion_matrix(y_test, classified_test_all)
        conf_matrix_n   =   compute_confusion_matrix(y_test, classified_test_n)
        conf_matrix_top =   compute_confusion_matrix(y_test, classified_test_threshold)

        # compute metrics
        acc_all     = compute_accuracy(conf_matrix_all)
        prec_all    = compute_precision(conf_matrix_all)
        rec_all     = compute_recall(conf_matrix_all)
        f1_all      = compute_f1_score(conf_matrix_all)
        bcr_all     = compute_balanced_accuracy(conf_matrix_all)

        acc_n       = compute_accuracy(conf_matrix_n)
        prec_n      = compute_precision(conf_matrix_n)
        rec_n       = compute_recall(conf_matrix_n)
        f1_n        = compute_f1_score(conf_matrix_n)
        bcr_n       = compute_balanced_accuracy(conf_matrix_n)

        acc_top     = compute_accuracy(conf_matrix_top)
        prec_top    = compute_precision(conf_matrix_top)
        rec_top     = compute_recall(conf_matrix_top)
        f1_top      = compute_f1_score(conf_matrix_top)
        bcr_top     = compute_balanced_accuracy(conf_matrix_top)

        # baselines
        baseline_all_rejected = compute_baseline_all_rejected(y_test)
        baseline_random = compute_baseline_random(y_test, threshold_classif)
        if generated_json_test is not None:
            baseline_llm = compute_baseline_llm(generated_json_test,
                                                y_test,
                                                ids_n=ids_classified_n,
                                                ids_threshold=ids_classified_threshold)

        scores[fold] = {
            "spearman_correlation": spearman_coef,
            "auc_score": auc_score,
            "all": {
                "n_papers_classified":  len(classified_test_all),
                "accuracy":             acc_all,
                "precision":            prec_all,
                "recall":               rec_all,
                "f1_score":             f1_all,
                "balanced_accuracy":    bcr_all
            },
            "top_bottom_n": {
                "n_papers_classified":  2 * top_n_classif,
                "accuracy":             acc_n,
                "precision":            prec_n,
                "recall":               rec_n,
                "f1_score":             f1_n,
                "balanced_accuracy":    bcr_n
            },
            "top_n" : {
                "n_papers_classified":  n_classif_threshold,
                "accuracy":             acc_top,
                "precision":            prec_top,
                "recall":               rec_top,
                "f1_score":             f1_top,
                "balanced_accuracy":    bcr_top
            },
            "baseline_all_rejected":    baseline_all_rejected,
            "baseline_random":          baseline_random
        }
        if generated_json_test is not None:
            scores[fold]["baseline_llm"] = baseline_llm

    return scores


def run_all_evaluations(df_files: list, conf_name: str, llms: list = ["llama3"]):
    tests = {
        "2_hyp": {
            "path": "grading_twice_both_handcraft_features",
            "specifiers": ["", "_accepted", "_rejected"]
        },
        "critic": {
            "path": "grading_critic_handcraft_features",
            "specifiers": ["_critic", "_reviewer"]
        },
        "direct": {
            "path": "grading_direct_handcraft_features",
            "specifiers": [""]
        }
    }

    for llm_name in llms:

        # special case for llama as it is our base model
        conf_path = None
        if llm_name == "llama3":
            conf_path = conf_name
        else:
            conf_path = f"{llm_name}/{conf_name}"

        if not os.path.exists(f"evaluations/{conf_name}/"):
            os.makedirs(f"evaluations/{conf_name}/")

        for df_name in df_files:
            if "strong" in df_name:
                if not "ICLR" in conf_name:
                    df_case = "very_strong_"
                else:
                    df_case = "strong_"
            elif 'soft' in df_name:
                df_case = "soft_"
            else:
                df_case = ""

            df_all_papers = pd.read_csv(df_name)
            top_n_classif = int(len(df_all_papers) * 0.3 * 0.3 // 2)
            print(f"Using top_n_classif = {top_n_classif} for dataset {df_name}")

            for test in tests:
                for specifier in tests[test]["specifiers"]:
                    print(f"Evaluating {df_case}{test}{specifier}...")
                    test_name = tests[test]["path"]
                    scores = main(
                        original_papers_path=df_name,
                        generated_papers_path=f"results/{conf_path}/{df_case}{test_name}/table_generated",
                        top_n_classif=top_n_classif,
                        file_specifier=specifier,
                        n_folds=3,
                        print_rankings=False,
                        show_feat_importance=False
                    ) 
                    mean_scores = compute_mean_results(scores)

                    if llm_name == "llama3":
                        save_filename = f"evaluations/{conf_name}/{df_case}{test_name}{specifier}.json"
                    else:
                        save_filename = f"evaluations/{conf_name}/{df_case}{test_name}{specifier}_{llm_name}.json"

                    with open(save_filename, "w") as f:
                        json.dump({
                            "folds": scores,
                            "mean_scores": mean_scores
                        }, f, indent=4)
                    print(f"    saved at {save_filename}")



def run_all_evaluations_train_test(df_files_train: list, df_files_test: list, save_name: str,conf_name_train: str, conf_name_test: str, top_n_classif: int = 50):
    tests = {
        "2_hyp": {
            "path": "grading_twice_both_handcraft_features",
            "specifiers": ["", "_accepted", "_rejected"]
        },
        "critic": {
            "path": "grading_critic_handcraft_features",
            "specifiers": ["_critic", "_reviewer"]
        },
        "direct": {
            "path": "grading_direct_handcraft_features",
            "specifiers": [""]
        }
    }

    if not os.path.exists(f"evaluations/{save_name}/"):
        os.makedirs(f"evaluations/{save_name}/")

    for idx_df, df_name_train in enumerate(df_files_train):
        if "strong" in df_name_train:
            df_case = "strong_"
        else:
            df_case = ""

        df_name_test = df_files_test[idx_df]

        for test in tests:
            for specifier in tests[test]["specifiers"]:
                print(f"Evaluating {df_case}{test}{specifier}...")
                test_name = tests[test]["path"]
                scores = main(
                    original_papers_path=None,
                    generated_papers_path=None,
                    top_n_classif=top_n_classif,
                    file_specifier=specifier,
                    n_folds=3,
                    print_rankings=False,
                    show_feat_importance=False,
                    original_papers_path_train=df_name_train,
                    original_papers_path_test=df_name_test,
                    generated_papers_path_train=f"results/{conf_name_train}/{df_case}{test_name}/table_generated_train",
                    generated_papers_path_test=f"results/{conf_name_test}/{df_case}{test_name}/table_generated_test",
                ) 
                mean_scores = compute_mean_results(scores)

                save_filename = f"evaluations/{save_name}/{df_case}{test_name}{specifier}.json"
                with open(save_filename, "w") as f:
                    json.dump({
                        "folds": scores,
                        "mean_scores": mean_scores
                    }, f, indent=4)
                print(f"    saved at {save_filename}")




if __name__ == "__main__":


    ### RUN ALL ###


    # top_n_classif = 50
    # df_files = ["neurips25_papers.csv", "neurips25_papers_very_strong.csv"]
    # conf_name = "NeurIPS 2025"

    # df_files = ["icml25_papers.csv", "icml25_papers_very_strong.csv"]
    # conf_name = "ICML 2025"

    # df_files = ["iclr24_papers.csv", "iclr24_papers_strong.csv"]
    # conf_name = "ICLR 2024"

    # df_files = ["iclr25_papers.csv", "iclr25_papers_strong.csv"]
    # conf_name = "ICLR 2025"

    # df_files = ["iclr26_papers_strong.csv", "iclr26_papers.csv", "iclr26_papers_soft.csv"]
    # conf_name = "ICLR 2026"

    # df_files = ["iclr25_papers_strong.csv"]
    # conf_name = "ICLR 2025"

    # llms = ["phi4", "qwen3", "llama3"]
    # llms = ["llama3"]


    # run_all_evaluations(df_files, conf_name, llms)


    df_files_train = ["iclr24_papers.csv", "iclr24_papers_strong.csv"]
    df_files_test = ["iclr25_papers.csv", "iclr25_papers_strong.csv"]
    conf_name_train = "ICLR 2024"
    conf_name_test = "ICLR 2025"
    save_name = "ICLR 24-25"
    run_all_evaluations_train_test(df_files_train, df_files_test, save_name, conf_name_train, conf_name_test, top_n_classif=45)





    ### SINGLE RUN PAPER CLASSIF ###
    
    # path_original_df = "iclr25_papers_strong.csv"
    # path_generated_tables = "results/ICLR 2025/strong_grading_twice_both_handcraft_features/table_generated"
    # top_n_classif = 50
    # file_specifier = ""
    # print_rankings = True

    # print("Evaluation for data located at:")
    # print(f"    {path_generated_tables} with file specifier '{file_specifier}'")
    # print(f"Using original papers file: {path_original_df}")
    # print(f"Classifying top and bottom {top_n_classif} papers")

    # scores = main(
    #     original_papers_path=path_original_df,
    #     generated_papers_path=path_generated_tables,
    #     top_n_classif=top_n_classif,
    #     threshold_classif=None,
    #     n_folds=3,
    #     file_specifier=file_specifier,
    #     print_rankings=print_rankings,
    #     show_feat_importance=True,
    # )

    # print(json.dumps(scores, indent=4))

    # print(json.dumps(compute_mean_results(scores), indent=4))

    # mean_scores = compute_mean_results(scores)
    # with open(f"evaluations/ICLR 2025/strong_grading_direct_handcraft_features_injection{file_specifier}.json", "w") as f:
    #     json.dump({
    #         "folds": scores,
    #         "mean_scores": mean_scores
    #     }, f, indent=4)

    # # compute mean scores (+std) across folds
    # mean_scores = compute_mean_results(scores)

    # print("\n\n")
    # print("---"*20)
    # print("\n\n")
    # for fold in scores:
    #     print(f"Fold {fold} scores:")
    #     print(json.dumps(scores[fold], indent=4))
    #     print("---"*20)

    # print("\n\n")
    # print("==="*20)
    # print("Mean scores")
    # print(json.dumps(mean_scores, indent=4))






    ### SINGLE GENERIC CLASSIF ###

    # path_original_df = "rotten_tomatoes_movie_reviews.csv"
    # path_original_df = "yelp_reviews.csv"
    # data_name = "rotten_tomatoes"
    # data_name = "yelp_reviews"

    # test_name = "direct"
    # file_specifier = ""

    # top_n_classif = 500
    # path_gen_tables = f"results/{data_name}/grading_{test_name}_handcraft_features/table_generated"
    # column_label_name = "label"
    # mapping_label = {1: 1, 0: 0}

    # scores = main_generic(
    #     original_df_path=path_original_df,
    #     generated_df_path=path_gen_tables,
    #     n_folds=3,
    #     top_n_classif=top_n_classif,
    #     column_label_name=column_label_name,
    #     mapping_label=mapping_label,
    #     file_specifier=file_specifier,
    #     threshold_classif=None,
    #     show_ranking=True,
    # )

    # mean_scores = compute_mean_results(scores)

    # print("\n\n")
    # print("---"*20)
    # print("\n\n")
    # for fold in scores:
    #     print(f"Fold {fold} scores:")
    #     print(json.dumps(scores[fold], indent=4))
    #     print("---"*20)

    # print("\n\n")
    # print("==="*20)
    # print("Mean scores")
    # print(json.dumps(mean_scores, indent=4))

    # with open(f"evaluations/{data_name}/grading_{test_name}_handcraft_features{file_specifier}.json", "w") as f:
    #     json.dump({
    #         "folds": scores,
    #         "mean_scores": mean_scores
    #     }, f, indent=4)
    # print(f"saved at evaluations/{data_name}/grading_{test_name}_handcraft_features{file_specifier}.json")



