import pandas as pd
import numpy as np
import json
import matplotlib
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from evaluation import main as evaluate_model
from evaluation import compute_mean_results
from sklearn.preprocessing import StandardScaler
from utils import prepare_df
from evaluation import compute_log_regression, get_ranking_generated, classify_all, classify_top_bottom_n, compute_confusion_matrix
import os
from sklearn.linear_model import LogisticRegression, Lasso
import pickle
import seaborn as sns


COLOR_ACCEPT = "#009E73"
COLOR_REJECT = "#E69F00"
COLOR_SYCOPHANCY = "#CC79A7"

COLOR_BASELINE_REJECT = "#000000"
COLOR_2_HYP = "#0072B2"
COLOR_META_REVIEWER = "#D55E00"


# other colors: #56B4E9 (light blue), #F0E442 (yellow)


def cm_to_inch(value_cm):
    return value_cm / 2.54


def plot_pca_sycophancy(path_conf="results/ICLR 2025", strong=False, fold=0, llm_name=None):
    """
    Compare the results from direct evaluation approach and 2 hypotheses approach (either strong or all papers) 
    """
    if strong and "NeurIPS" in path_conf:
        supp_path = "very_strong_"
    elif strong:
        supp_path = "strong_"
    else:
        supp_path = ""
    conf_name = path_conf.split("/")[-1]

    df_direct = pd.read_csv(f"{path_conf}/{supp_path}grading_direct_handcraft_features/table_generated_test/table_generated_test_{fold}.csv")
    df_hyp_accepted = pd.read_csv(f"{path_conf}/{supp_path}grading_twice_both_handcraft_features/table_generated_test/table_generated_test_{fold}_accepted.csv")
    df_hyp_rejected = pd.read_csv(f"{path_conf}/{supp_path}grading_twice_both_handcraft_features/table_generated_test/table_generated_test_{fold}_rejected.csv")

    df_direct = df_direct.drop(["id"], axis=1)
    df_hyp_accepted = df_hyp_accepted.drop(["id"], axis=1)
    df_hyp_rejected = df_hyp_rejected.drop(["id"], axis=1)

    cols_og = df_hyp_accepted.columns.tolist()
    cols = []
    for c in cols_og:
        size_to_remove = len("_accepted")
        if c.endswith("_accepted"):
            cols.append(c[:-size_to_remove])
    df_hyp_accepted.columns = cols
    df_hyp_rejected.columns = cols

    df_hyp_total = pd.concat([df_hyp_accepted, df_hyp_rejected], axis=0).reset_index(drop=True)
    pca = PCA(n_components=2)
    pca.fit(df_hyp_total)

    pca_hyp_accepted = pca.transform(df_hyp_accepted)
    pca_hyp_rejected = pca.transform(df_hyp_rejected)
    pca_direct = pca.transform(df_direct)

    plt.figure(figsize=(cm_to_inch(12), cm_to_inch(8)))
    plt.scatter(pca_hyp_accepted[:, 0], pca_hyp_accepted[:, 1], color=COLOR_ACCEPT, alpha=0.5, label="Hyp. Accept", marker="o")
    plt.scatter(pca_hyp_rejected[:, 0], pca_hyp_rejected[:, 1], color=COLOR_REJECT, alpha=0.5, label="Hyp. Reject", marker="X")
    plt.scatter(pca_direct[:, 0], pca_direct[:, 1], color=COLOR_SYCOPHANCY, alpha=0.5, label="Naive 2-Steps", marker="d")
    plt.legend(fontsize=11)#, loc="upper left", bbox_to_anchor=(1.05, 1.05))
    plt.xticks([])
    plt.yticks([])

    os.makedirs(f"plots/sycophancy/{conf_name}", exist_ok=True)

    if llm_name is None or llm_name == "llama3":
        llm_name = ""
    else:
        llm_name = f"_{llm_name}"

    filename = f"plots/sycophancy/{conf_name}/pca_sycophancy_{supp_path}fold_{fold}{llm_name}"
    plt.savefig(f"{filename}.pdf", bbox_inches='tight')
    plt.savefig(f"{filename}.png", bbox_inches='tight')
    print(f"saved plots to {filename}")


def plot_distrib_sycophancy(path_conf="ICLR 2025", strong=False, fold=0, llm_name=None):
    if strong and "NeurIPS" in path_conf:
        supp_path = "very_strong_"
    elif strong:
        supp_path = "strong_"
    else:
        supp_path = ""
    conf_name = path_conf.split("/")[-1]
    df_direct = pd.read_csv(f"{path_conf}/{supp_path}grading_direct_handcraft_features/table_generated_test/table_generated_test_{fold}.csv")
    df_hyp_accepted = pd.read_csv(f"{path_conf}/{supp_path}grading_twice_both_handcraft_features/table_generated_test/table_generated_test_{fold}_accepted.csv")
    df_hyp_rejected = pd.read_csv(f"{path_conf}/{supp_path}grading_twice_both_handcraft_features/table_generated_test/table_generated_test_{fold}_rejected.csv")

    df_direct = df_direct.drop(["id"], axis=1)
    df_hyp_accepted = df_hyp_accepted.drop(["id"], axis=1)
    df_hyp_rejected = df_hyp_rejected.drop(["id"], axis=1)

    cols_og = df_hyp_accepted.columns.tolist()
    cols = []
    for c in cols_og:
        size_to_remove = len("_accepted")
        if c.endswith("_accepted"):
            cols.append(c[:-size_to_remove])
    df_hyp_accepted.columns = cols
    df_hyp_rejected.columns = cols

    means_direct = df_direct.mean(axis=0)
    means_hyp_accepted = df_hyp_accepted.mean(axis=0)
    means_hyp_rejected = df_hyp_rejected.mean(axis=0)

    plt.figure(figsize=(cm_to_inch(14), cm_to_inch(8)))
    x = np.arange(len(means_direct)) - 0.2
    plt.bar(x + 0.0, means_hyp_accepted, width=0.2, color=COLOR_ACCEPT, alpha=0.7, label="Hyp. Accept", hatch="o")
    plt.bar(x - 0.2, means_hyp_rejected, width=0.2, color=COLOR_REJECT, alpha=0.7, label="Hyp. Reject", hatch='x')
    plt.bar(x + 0.2, means_direct, width=0.2, color=COLOR_SYCOPHANCY, alpha=0.7, label="Naive 2-Steps", hatch='/')
    
    plt.xticks(x, df_direct.columns, rotation=80, fontsize=9)
    plt.xlabel("Features", fontsize=11)
    plt.ylabel("Mean", fontsize=11)
    plt.legend(fontsize=11, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False)
    plt.tight_layout()

    if llm_name is None or llm_name == "llama3":
        llm_name = ""
    else:
        llm_name = f"_{llm_name}"
    
    filename = f"plots/sycophancy/{conf_name}/distrib_sycophancy_{supp_path}fold_{fold}{llm_name}"

    plt.savefig(f"{filename}.pdf", bbox_inches='tight')
    plt.savefig(f"{filename}.png", bbox_inches='tight')
    print(f"saved at {filename}")


def plot_pca_labels(path_original_df, generated_papers_path, fold=0, specifier=""):
    original_df = pd.read_csv(path_original_df)
    generated_df = pd.read_csv(f"{generated_papers_path}/table_generated_test/table_generated_test_{fold}{specifier}.csv")

    generated_df, _ = prepare_df(original_df, generated_df, generated_df)
    ids = generated_df["id"].to_list()
    labels = generated_df["decision"].to_list()
    generated_df = generated_df.drop(columns=["id", "decision"])

    pca = PCA(n_components=2)
    pca_results = pca.fit_transform(generated_df)

    points_accept = []
    points_reject = []
    for i, label in enumerate(labels):
        if label == "accepted":
            points_accept.append(pca_results[i])
        elif label == "rejected":
            points_reject.append(pca_results[i])
    
    points_accept = np.array(points_accept)
    points_reject = np.array(points_reject)

    fig, ax = plt.subplots(figsize=(cm_to_inch(8), cm_to_inch(6)))
    ax.scatter(points_accept[:, 0], points_accept[:, 1], color=COLOR_ACCEPT, alpha=0.5, label="Accepted", marker="o")
    ax.scatter(points_reject[:, 0], points_reject[:, 1], color=COLOR_REJECT, alpha=0.5, label="Rejected", marker="X")
    ax.legend(fontsize=11, loc="upper left", bbox_to_anchor=(1.05, 1.05))
    ax.set_xticks([])
    ax.set_yticks([])

    conf_name = generated_papers_path.split("/")[1]
    test_name = generated_papers_path.split("/")[2]
    if not os.path.exists(f"plots/pca/{conf_name}/{test_name}"):
        os.makedirs(f"plots/pca/{conf_name}/{test_name}")

    plt.savefig(f"plots/pca/{conf_name}/{test_name}/pca_true_labels_fold_{fold}{specifier}.pdf", bbox_inches='tight')
    plt.savefig(f"plots/pca/{conf_name}/{test_name}/pca_true_labels_fold_{fold}{specifier}.png", bbox_inches='tight')


def plot_distrib_labels(path_original_df, generated_papers_path, fold=0, specifier=""):
    original_df = pd.read_csv(path_original_df)
    generated_df = pd.read_csv(f"{generated_papers_path}/table_generated_test/table_generated_test_{fold}{specifier}.csv")
    # generated_df = pd.read_csv(f"{generated_papers_path}/table_generated_train/table_generated_train_{fold}{specifier}.csv")

    generated_df, _ = prepare_df(original_df, generated_df, generated_df)

    means_accept = generated_df[generated_df["decision"] == "accepted"].drop(columns=["id", "decision"]).mean(axis=0)
    means_reject = generated_df[generated_df["decision"] == "rejected"].drop(columns=["id", "decision"]).mean(axis=0)

    plt.figure(figsize=(cm_to_inch(14), cm_to_inch(8)))
    x = np.arange(len(means_accept))
    plt.bar(x + 0.15, means_accept, width=0.3, color=COLOR_ACCEPT, alpha=0.7, label="Accepted Papers", hatch="o")
    plt.bar(x - 0.15, means_reject, width=0.3, color=COLOR_REJECT, alpha=0.7, label="Rejected Papers", hatch='x')
    

    plt.xlabel("Features", fontsize=11)
    plt.ylabel("Mean", fontsize=11)
    plt.legend(fontsize=11, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
    plt.tight_layout()

    feat_names = means_accept.index.tolist()
    for i in range(len(feat_names)):
        if "accepted" in feat_names[i]:
            feat_names[i] = feat_names[i].replace("_accepted", " +")
        elif "rejected" in feat_names[i]:
            feat_names[i] = feat_names[i].replace("_rejected", " -")

    plt.xticks(x, feat_names, rotation=90, fontsize=9)

    conf_name = generated_papers_path.split("/")[1]
    test_name = generated_papers_path.split("/")[2]
    if not os.path.exists(f"plots/feature_distrib/{conf_name}/{test_name}"):
        os.makedirs(f"plots/feature_distrib/{conf_name}/{test_name}")
    
    plt.savefig(f"plots/feature_distrib/{conf_name}/{test_name}/feature_distrib_true_labels_fold_{fold}{specifier}.pdf", bbox_inches='tight')
    plt.savefig(f"plots/feature_distrib/{conf_name}/{test_name}/feature_distrib_true_labels_fold_{fold}{specifier}.png", bbox_inches='tight')


def plot_distrib_labels_diff(path_original_df, generated_papers_path, fold=0, specifier=""):
    original_df = pd.read_csv(path_original_df)
    generated_df = pd.read_csv(f"{generated_papers_path}/table_generated_test/table_generated_test_{fold}{specifier}.csv")

    generated_df, _ = prepare_df(original_df, generated_df, generated_df)

    means_accept = generated_df[generated_df["decision"] == "accepted"].drop(columns=["id", "decision"]).mean(axis=0)
    means_reject = generated_df[generated_df["decision"] == "rejected"].drop(columns=["id", "decision"]).mean(axis=0)

    means_diff = means_accept - means_reject

    plt.figure(figsize=(cm_to_inch(14), cm_to_inch(8)))
    x = np.arange(len(means_diff))
    plt.bar(x, means_diff, width=0.4)
    plt.plot([x[0]-0.5, x[-1]+0.5], [0, 0], linestyle='-', color='black', alpha=0.5)

    plt.xlabel("Features", fontsize=11)
    plt.ylabel("Mean Difference", fontsize=11)
    # plt.legend(fontsize=11, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
    plt.tight_layout()

    feat_names = means_accept.index.tolist()
    for i in range(len(feat_names)):
        if "accepted" in feat_names[i]:
            feat_names[i] = feat_names[i].replace("_accepted", " +")
        elif "rejected" in feat_names[i]:
            feat_names[i] = feat_names[i].replace("_rejected", " -")

    plt.xticks(x, feat_names, rotation=90, fontsize=9)

    conf_name = generated_papers_path.split("/")[1]
    test_name = generated_papers_path.split("/")[2]
    if not os.path.exists(f"plots/feature_distrib/{conf_name}/{test_name}"):
        os.makedirs(f"plots/feature_distrib/{conf_name}/{test_name}")
    
    plt.savefig(f"plots/feature_distrib/{conf_name}/{test_name}/feature_distrib_true_labels_fold_{fold}{specifier}_diff.pdf", bbox_inches='tight')
    plt.savefig(f"plots/feature_distrib/{conf_name}/{test_name}/feature_distrib_true_labels_fold_{fold}{specifier}_diff.png", bbox_inches='tight')


def plot_acc_n_classified(path_original_df,
                          strong=False,
                          path_results="results/ICLR 2025",
                          ignore_subtests=False,
                          ):
    range_n = list(range(1, 151, 1))
    if strong:
        supp_path = "strong_"
    else:
        supp_path = ""

    conf_name = path_results.split("/")[-1]

    all_paths_to_test = {
        "2 Hyp.": f"{path_results}/{supp_path}grading_twice_both_handcraft_features/table_generated",
        "2 Hyp. (Accept)": f"{path_results}/{supp_path}grading_twice_both_handcraft_features/table_generated",
        "2 Hyp. (Reject)": f"{path_results}/{supp_path}grading_twice_both_handcraft_features/table_generated",
        "Judge": f"{path_results}/{supp_path}grading_critic_handcraft_features/table_generated",
        "Direct": f"{path_results}/{supp_path}grading_direct_handcraft_features/table_generated",
    }

    COLOR_MAPPING = {
        "All Reject": COLOR_BASELINE_REJECT,
        "2 Hyp.": COLOR_2_HYP,
        "2 Hyp. (Accept)": COLOR_ACCEPT,
        "2 Hyp. (Reject)": COLOR_REJECT,
        "Direct": COLOR_SYCOPHANCY,
        "Judge": COLOR_META_REVIEWER
    }

    if not os.path.exists(f"plots/acc_n_classified/{conf_name}/{supp_path}raw_values.json"):
        results = {}

        for test in all_paths_to_test:
            if test == "2 Hyp. (Accept)":
                file_specifier = "_accepted"
            elif test == "2 Hyp. (Reject)":
                file_specifier = "_rejected"
            elif test == "Judge":
                file_specifier = "_critic"
            else:
                file_specifier = ""

            path_generated_tables = all_paths_to_test[test]

            for n in range_n:
                if n % 25 == 0:
                    print(f"Processing test: {test}, n={n}", flush=True)

                scores = evaluate_model(
                    original_papers_path=path_original_df,
                    generated_papers_path=path_generated_tables,
                    top_n_classif=n,
                    file_specifier=file_specifier,
                    n_folds=3,
                    print_rankings=False,
                    show_feat_importance=False
                )
                mean_scores = compute_mean_results(scores)

                if "Baseline (Reject)" not in results:
                    results["Baseline (Reject)"] = {"bal acc": [], "std": []}
                    results["Baseline (Reject)"]["bal acc"] = [mean_scores["baseline_all_rejected"]["balanced_accuracy"]["mean"]] * len(range_n)
                    results["Baseline (Reject)"]["std"] = [0.0] * len(range_n)
                if "Baseline (Random)" not in results:
                    results["Baseline (Random)"] = {"bal acc": [], "std": []}
                    results["Baseline (Random)"]["bal acc"] = [mean_scores["baseline_random"]["balanced_accuracy"]["mean"]] * len(range_n)
                    results["Baseline (Random)"]["std"] = [0.0] * len(range_n)
                if "Baseline (LLM)" not in results and test == "Direct":
                    results["Baseline (LLM)"] = {"bal acc": [], "std": []}
                    results["Baseline (LLM)"]["bal acc"] = [mean_scores["baseline_llm"]["balanced_accuracy"]["mean"]] * len(range_n)
                    results["Baseline (LLM)"]["std"] = [0.0] * len(range_n)

                if test not in results:
                    results[test] = {"bal acc": [], "std": []}
                results[test]["bal acc"].append(mean_scores["top_bottom_n"]["balanced_accuracy"]["mean"])
                results[test]["std"].append(mean_scores["top_bottom_n"]["balanced_accuracy"]["std"])

        with open(f"plots/acc_n_classified/{conf_name}/{supp_path}raw_values.json", "w") as f:
            json.dump(results, f, indent=4)

    else:
        with open(f"plots/acc_n_classified/{conf_name}/{supp_path}raw_values.json", "r") as f:
            results = json.load(f)

    fig, ax = plt.subplots(figsize=(cm_to_inch(8), cm_to_inch(6)))
    # x = [n*2 for n in range_n]

    test = "Baseline (Reject)"
    x_baseline = np.arange(0, 151, 1)
    value = results[test]["bal acc"][0]
    y = [value] * len(x_baseline)
    ax.plot(x_baseline, y, linestyle="--", label="Baseline (Reject)", color=COLOR_BASELINE_REJECT)
    
    if not strong:
        test = "Baseline (Random)"
        value = results[test]["bal acc"][0]
        y = [value] * len(x_baseline)
        ax.plot(x_baseline, y, linestyle="-.", label="Baseline (Random)", color=COLOR_BASELINE_REJECT)
        test = "Baseline (LLM)"
        value = results[test]["bal acc"][0]
        y = [value] * len(x_baseline)
        ax.plot(x_baseline, y, linestyle=":", label="Baseline (LLM)", color=COLOR_BASELINE_REJECT)

    for test in results:
        if ignore_subtests and (test == "2 Hyp. (Accept)" or test == "2 Hyp. (Reject)"):
            continue
        if test.startswith("Baseline"):
            continue
        else:
            means = np.array(results[test]["bal acc"])
            stds = np.array(results[test]["std"])
            ax.plot(range_n, means, '-', label=test, color=COLOR_MAPPING[test])#, marker='D', markersize=4)
            ax.fill_between(range_n, means - stds, means + stds, alpha=0.1, color=COLOR_MAPPING[test])

    for spine in ax.spines.values():
        spine.set_visible(False)
    # for spine in ['top', 'right']:
    #     ax.spines[spine].set_visible(False)

    ax.grid(True, linestyle='--', alpha=0.5, linewidth=0.5)

    if strong:
        ax.set_ylim(0.58, 0.99)
    else:
        ax.set_ylim(0.35, 0.95)

    ax.set_xlabel("$x$", fontsize=11)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.legend(fontsize=11, loc="upper left", bbox_to_anchor=(1.05, 1.05), frameon=False)
    plt.savefig(f"plots/acc_n_classified/{conf_name}/{supp_path}acc_n_classified.pdf", bbox_inches='tight')
    plt.savefig(f"plots/acc_n_classified/{conf_name}/{supp_path}acc_n_classified.png", bbox_inches='tight')


def plot_roc_curve(path_original_df,
                   generated_papers_path,
                   n_folds=3,
                   specifier=""
                   ):
    # load data
    original_df = pd.read_csv(path_original_df)

    test_name = generated_papers_path.split("/")[2]
    conf_name = generated_papers_path.split("/")[1]
    filepath = f"plots/roc_curve/{conf_name}/{test_name}/"

    # get max size of the test set across folds
    max_size_test = 0
    for i_fold in range(n_folds):
        df_test = pd.read_csv(f"{generated_papers_path}/table_generated_test/table_generated_test_{i_fold}{specifier}.csv")
        max_size_test = max(max_size_test, len(df_test))

    if not os.path.exists(filepath):
        os.makedirs(filepath)

    if not os.path.exists(f"{filepath}/mean_values_all{specifier}.csv") or not os.path.exists(f"{filepath}/mean_values_n{specifier}.csv"):
        n_accept_range = np.arange(0, max_size_test+1, 1)
        scores_all_tpr = [[] for _ in range(len(n_accept_range))]
        scores_all_fpr = [[] for _ in range(len(n_accept_range))]
        scores_n_tpr = [[] for _ in range(len(n_accept_range))]
        scores_n_fpr = [[] for _ in range(len(n_accept_range))]

        for i_fold in range(n_folds):

            # load generated tables
            generated_df_train = pd.read_csv(f"{generated_papers_path}/table_generated_train/table_generated_train_{i_fold}{specifier}.csv")
            generated_df_test = pd.read_csv(f"{generated_papers_path}/table_generated_test/table_generated_test_{i_fold}{specifier}.csv")

            scaler = StandardScaler()
            feats_to_scale = generated_df_train.columns.difference(["id", "decision"])
            generated_df_train[feats_to_scale] = scaler.fit_transform(generated_df_train[feats_to_scale])
            generated_df_test[feats_to_scale] = scaler.transform(generated_df_test[feats_to_scale])

            train_df, _ = prepare_df(original_df, generated_df_train, generated_df_train)
            _, test_df = prepare_df(original_df, generated_df_test, generated_df_test)
            y_train = train_df["decision"]
            y_test = {}
            for _, row in test_df.iterrows():
                y_test[row["id"]] = row["decision"]
            train_df = train_df.drop(columns=["id", "decision"])
            ids_test = test_df["id"].to_list()
            test_df = test_df.drop(columns=["id", "decision"])
            test_df_probas = compute_log_regression(train_df, y_train, test_df, ids_test, show_feat_importance=False)

            # vary the threshold for roc curve
            for idx, n_accept in enumerate(n_accept_range):
                if n_accept > len(test_df_probas):
                    continue
                classified_test_all = classify_all(test_df_probas, n_accept)
                conf_matrix_all = compute_confusion_matrix(y_test, classified_test_all)
                if conf_matrix_all["TP"] + conf_matrix_all["FN"] > 0:
                    tpr_all = conf_matrix_all["TP"] / (conf_matrix_all["TP"] + conf_matrix_all["FN"])
                else:
                    tpr_all = 0
                if conf_matrix_all["FP"] + conf_matrix_all["TN"] > 0:
                    fpr_all = conf_matrix_all["FP"] / (conf_matrix_all["FP"] + conf_matrix_all["TN"])
                else:
                    fpr_all = 0
                scores_all_tpr[idx].append(tpr_all)
                scores_all_fpr[idx].append(fpr_all)
                
                if n_accept % 2 == 0:
                    classified_test_n = classify_top_bottom_n(test_df_probas, n_accept // 2)
                    conf_matrix_n = compute_confusion_matrix(y_test, classified_test_n)
                    if conf_matrix_n["TP"] + conf_matrix_n["FN"] > 0:
                        tpr_n = conf_matrix_n["TP"] / (conf_matrix_n["TP"] + conf_matrix_n["FN"])
                    else:
                        tpr_n = 0
                    if conf_matrix_n["FP"] + conf_matrix_n["TN"] > 0:
                        fpr_n = conf_matrix_n["FP"] / (conf_matrix_n["FP"] + conf_matrix_n["TN"])
                    else:
                        fpr_n = 0
                    scores_n_tpr[idx].append(tpr_n)
                    scores_n_fpr[idx].append(fpr_n)

        # compute mean scores across folds
        mean_scores_all = []
        mean_scores_n = []
        for i in range(len(n_accept_range)):
            n_accept = n_accept_range[i]

            mean_tpr_all = np.mean(scores_all_tpr[i])
            mean_fpr_all = np.mean(scores_all_fpr[i])
            mean_scores_all.append({"n_accept": n_accept, "mean_fpr": mean_fpr_all, "mean_tpr": mean_tpr_all})

            if n_accept % 2 == 0:
                mean_tpr_n = np.mean(scores_n_tpr[i])
                mean_fpr_n = np.mean(scores_n_fpr[i])
                mean_scores_n.append({"n_accept": n_accept, "mean_fpr": mean_fpr_n, "mean_tpr": mean_tpr_n})
        
        df_all = pd.DataFrame(mean_scores_all)
        df_all.to_csv(f"{filepath}/mean_values_all{specifier}.csv", index=False)

        df_n = pd.DataFrame(mean_scores_n)
        df_n.to_csv(f"{filepath}/mean_values_n{specifier}.csv", index=False)

    else:
        df_all = pd.read_csv(f"{filepath}/mean_values_all{specifier}.csv")
        df_n = pd.read_csv(f"{filepath}/mean_values_n{specifier}.csv")

    # plot ROC curve
    fig, ax = plt.subplots(figsize=(cm_to_inch(8), cm_to_inch(6)))
    ax.plot(df_all["mean_fpr"], df_all["mean_tpr"], label="All Classified", color=COLOR_ACCEPT)
    # ax.plot(df_n["mean_fpr"], df_n["mean_tpr"], label="Top-N Classified", color=COLOR_REJECT)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.75)
    ax.grid(True, linestyle='--', alpha=0.5, linewidth=0.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("FPR", fontsize=11)
    ax.set_xticks(np.arange(0, 1.1, 0.25))
    ax.set_yticks(np.arange(0, 1.1, 0.25))
    ax.set_ylabel("TPR", fontsize=11)

    plt.savefig(f"{filepath}/roc_curve{specifier}.pdf", bbox_inches='tight')
    plt.savefig(f"{filepath}/roc_curve{specifier}.png", bbox_inches='tight')
    return df_all, df_n


def plot_roc_and_acc_n_classified():
    with open("plots/acc_n_classified/ICLR 2025/strong_raw_values.json", "r") as f:
        acc_values_strong = json.load(f)
    
    df_n_twice = pd.read_csv("plots/roc_curve/ICLR 2025/strong_grading_twice_both_handcraft_features/mean_values_all.csv")
    df_n_judge = pd.read_csv("plots/roc_curve/ICLR 2025/strong_grading_critic_handcraft_features/mean_values_all_critic.csv")
    df_n_direct = pd.read_csv("plots/roc_curve/ICLR 2025/strong_grading_direct_handcraft_features/mean_values_all.csv")

    COLOR_MAPPING = {
        "All Reject": COLOR_BASELINE_REJECT,
        "2 Hyp.": COLOR_2_HYP,
        "2 Hyp. (Accept)": COLOR_ACCEPT,
        "2 Hyp. (Reject)": COLOR_REJECT,
        "Direct": COLOR_SYCOPHANCY,
        "Judge": COLOR_META_REVIEWER
    }

    # create two plots side by side for acc vs n and roc curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(cm_to_inch(20), cm_to_inch(6)))

    baseline_reject = acc_values_strong["Baseline (Reject)"]["bal acc"][0]
    x = np.linspace(1, 50, 150)
    y = [baseline_reject] * len(x)
    ax1.plot(x, y, linestyle="--", label="Baseline (Reject)", color=COLOR_BASELINE_REJECT)
    for test in acc_values_strong:
        if test.startswith("Baseline") or test == "2 Hyp. (Accept)" or test == "2 Hyp. (Reject)":
            continue
        means = np.array(acc_values_strong[test]["bal acc"])
        stds = np.array(acc_values_strong[test]["std"])

        if test == "2 Hyp.":
            linestyle = '-'
        if test == "Judge":
            linestyle = '-.'
        if test == "Direct":
            linestyle = (0, (1, 1))

        if test == "2 Hyp.":
            label = "HypOC"
        elif test == "Direct":
            label = "Naive 2-Steps"
        else:
            label = test
        
        ax1.plot(x, means, linestyle=linestyle, label=label, color=COLOR_MAPPING[test])#, marker='D', markersize=4)
        ax1.fill_between(x, means - stds, means + stds, alpha=0.1, color=COLOR_MAPPING[test])
    for spine in ax1.spines.values():
        spine.set_visible(False)
    
    ax1.grid(True, linestyle='--', alpha=0.5, linewidth=0.5)
    ax1.set_ylim(0.48, 0.99)
    ax1.set_xlabel("$x$ (%)", fontsize=11)
    ax1.set_ylabel("Bal. Accuracy", fontsize=11)

    # plot roc curves
    ax2.plot(df_n_twice["mean_fpr"], df_n_twice["mean_tpr"], label="2 Hyp.", color=COLOR_2_HYP, linestyle='-')
    ax2.plot(df_n_judge["mean_fpr"], df_n_judge["mean_tpr"], label="Judge", color=COLOR_META_REVIEWER, linestyle='-.')
    ax2.plot(df_n_direct["mean_fpr"], df_n_direct["mean_tpr"], label="Naive 2-Steps", color=COLOR_SYCOPHANCY, linestyle=(0, (1, 1)))
    ax2.plot([0, 1], [0, 1], linestyle=(0, (3, 10, 1, 10, 1, 10)), color="gray", alpha=0.75)
    ax2.grid(True, linestyle='--', alpha=0.5, linewidth=0.5)
    for spine in ax2.spines.values():
        spine.set_visible(False)
    ax2.set_xlabel("FPR", fontsize=11)
    ax2.set_xticks(np.arange(0, 1.1, 0.25))
    ax2.set_yticks(np.arange(0, 1.1, 0.25))
    ax2.set_ylabel("TPR", fontsize=11)

    # put legend ax1 for both plots, dont show ax2 legend
    ax1.legend(fontsize=11, loc="lower center", bbox_to_anchor=(1.0, 1.02), ncol=4, frameon=False)

    plt.savefig(f"plots/acc_n_and_roc_curve.pdf", bbox_inches='tight')
    plt.savefig(f"plots/acc_n_and_roc_curve.png", bbox_inches='tight')


def plot_distrib_feat_true_selected():

    results_path = "results/ICLR 2025/strong_grading_twice_both_handcraft_features/table_generated"
    ids = {
        "TP": ["tc90LV0yRL", "QWunLKbBGF"],   # good accepted
        "TN": ["ryKrRCbcCX", "Wxl0JMgDoU"],   # bad rejected
        "FP": ["zuKrRYM3Tg", "OXIIFZqiiN"],   # bad accepted
        "FN": ["U834XHJuqk", "sbG8qhMjkZ"]    # good rejected  sbG8qhMjkZ  o2Igqm95SJ
    }

    plt.figure(figsize=(8*2, 8*4))
    df_scores = pd.read_csv(f"{results_path}_test/table_generated_test_1.csv")

    import pickle
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("log_reg_model.pkl", "rb") as f:
        log_reg_model : LogisticRegression = pickle.load(f)
    coefs = log_reg_model.coef_[0]
    intercept = log_reg_model.intercept_[0]

    
    feats_to_scale = df_scores.columns.difference(["id", "decision"])
    df_scores[feats_to_scale] = scaler.transform(df_scores[feats_to_scale])

    for i, case in enumerate(ids):
        for j, id_number in enumerate(ids[case]):
            values = df_scores[df_scores["id"] == id_number].iloc[0]#.to_list()[1:]
            # print(values)
            values = values.drop(labels=["id"]).to_list()

            out = log_reg_model.predict_proba([values])
            out_decision = log_reg_model.decision_function([values])
            print(f"out: {out}, intercept_model: {intercept}")
            print(f"out_decision: {out_decision}")

            # values_accept = values[:len(values)//2]
            # values_reject = values[len(values)//2:]

            for k in range(len(values)):
                values[k] = values[k] * coefs[k]
            
            tot = sum(values) + intercept
            tot = 1 / (1 + np.exp(-tot))  # sigmoid

            print(f"case: {case}, id: {id_number}, score: {1-tot}")

            cumulative = []
            cumul_sum = 0
            for v in values:
                cumul_sum += v
                val = 1 / (1 + np.exp(-cumul_sum))  # sigmoid
                cumulative.append(val)
            cumul_sum += intercept
            cumulative.append(1 / (1 + np.exp(-cumul_sum)))  # sigmoid
            print(f"cumulative: {cumulative}")

            plt.subplot(4, 2, i*2 + j + 1)

            x = np.arange(len(cumulative))
            plt.plot(x, cumulative, marker='o')
            # plt.xticks(x, df_scores.columns[1:] + ["intercept"], rotation=90, fontsize=9)
            plt.ylim(0, 1)

            # x = np.arange(len(values_accept))
            # plt.bar(x + 0.2, values_accept, width=0.4, color=COLOR_ACCEPT, alpha=0.7, label="Hyp. Accept", hatch="o")
            # plt.bar(x - 0.2, values_reject, width=0.4, color=COLOR_REJECT, alpha=0.7, label="Hyp. Reject", hatch='x')
            # plt.xticks(x, df_scores.columns[1:len(values)//2 + 1], rotation=90, fontsize=9)
            plt.title(f"{case} - ID: {id_number}", fontsize=11)

    plt.tight_layout()
    plt.savefig(f"plots/distrib_case_study_cumulative.pdf", bbox_inches='tight')
    plt.show()

            
def plot_distrib_feat_true_selected_all_proba():

    results_path = "results/ICLR 2025/strong_grading_twice_both_handcraft_features/table_generated"
    # ids = {
    #     "TP": ["tc90LV0yRL", "QWunLKbBGF"],   # good accepted
    #     "TN": ["ryKrRCbcCX", "Wxl0JMgDoU"],   # bad rejected
    #     "FP": ["zuKrRYM3Tg", "OXIIFZqiiN"],   # bad accepted
    #     "FN": ["U834XHJuqk", "sbG8qhMjkZ"]    # good rejected  sbG8qhMjkZ  o2Igqm95SJ
    # }

    threshold = 1 - 0.5862257619839413

    df_scores = pd.read_csv(f"{results_path}_test/table_generated_test_1.csv")
    # df_scores = pd.read_csv(f"{results_path}_train/table_generated_train_1.csv")

    df_papers = pd.read_csv('iclr25_papers_strong.csv')
    df_labels, _ = prepare_df(df_papers, df_scores, df_scores)

    import pickle
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("log_reg_model.pkl", "rb") as f:
        log_reg_model : LogisticRegression = pickle.load(f)
    coefs = log_reg_model.coef_[0]
    intercept = log_reg_model.intercept_[0]

    with open("ranked_generated.pkl", "rb") as f:
        ranked_generated = pickle.load(f)
    ids = ranked_generated.keys()
    
    feats_to_scale = df_scores.columns.difference(["id", "decision"])
    df_scores[feats_to_scale] = scaler.transform(df_scores[feats_to_scale])

    n_cols = 6
    n_rows = (len(ids) + n_cols - 1) // n_cols

    n_correct = 0
    n_correct_model = 0

    plt.figure(figsize=(5*n_cols, 5*n_rows))

    for i, idp in enumerate(ids):
        values = df_scores[df_scores["id"] == idp].iloc[0].to_list()[1:]

        model_decision = log_reg_model.predict([values])

        # values = values.drop(labels=["id"]).to_list()
        decision = df_labels[df_labels["id"] == idp]["decision"].values[0]

        for k in range(len(values)):
            values[k] = values[k] * coefs[k]
        
        tot = sum(values) + intercept
        tot = 1 / (1 + np.exp(-tot))  # sigmoid
        # tot = 1 - tot

        print(f"rank: {ranked_generated[idp]}, id: {idp}, score: {tot}")

        cumulative = []
        cumul_sum = 0
        for v in values:
            cumul_sum += v
            val = 1 / (1 + np.exp(-cumul_sum))  # sigmoid
            cumulative.append(val)
        cumul_sum += intercept
        cumulative.append(1 / (1 + np.exp(-cumul_sum)))  # sigmoid

        plt.subplot(n_rows, n_cols, i + 1)

        if decision == "accepted":
            if model_decision[0] == 1:
                n_correct_model += 1
            if tot >= threshold:
                color = "green"
                n_correct += 1
            else:
                color = "red"
        else:
            if model_decision[0] == 0:
                n_correct_model += 1
            if tot < threshold:
                color = "green"
                n_correct += 1
            else:
                color = "red"

        
        
        x = np.arange(len(cumulative))
        plt.plot(x, cumulative, marker='o', color=color)
        plt.plot(x, [threshold] * len(x), linestyle='--', color='black', alpha=0.5)
        plt.ylim(0, 1)
        plt.title(f"Rank: {ranked_generated[idp]}", fontsize=16)
    plt.tight_layout()
    plt.savefig(f"plots/distrib_case_study_cumulative_all.pdf", bbox_inches='tight')

    print(f"Acc: {n_correct/len(ids)}")
    print(f"Acc model: {n_correct_model/len(ids)}")

    # plt.show()


def plot_distrib_feat_true_selected_all():

    results_path = "results/ICLR 2025/strong_grading_twice_both_handcraft_features/table_generated"

    threshold = 1 - 0.5862257619839413

    df_scores = pd.read_csv(f"{results_path}_test/table_generated_test_1.csv")
    # df_scores = pd.read_csv(f"{results_path}_train/table_generated_train_1.csv")

    df_papers = pd.read_csv('iclr25_papers_strong.csv')
    df_labels, _ = prepare_df(df_papers, df_scores, df_scores)

    import pickle
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("log_reg_model.pkl", "rb") as f:
        log_reg_model : LogisticRegression = pickle.load(f)
    coefs = log_reg_model.coef_[0]
    intercept = log_reg_model.intercept_[0]

    with open("ranked_generated.pkl", "rb") as f:
        ranked_generated = pickle.load(f)
    ids = ranked_generated.keys()
    
    feats_to_scale = df_scores.columns.difference(["id", "decision"])
    df_scores[feats_to_scale] = scaler.transform(df_scores[feats_to_scale])

    n_cols = 6
    n_rows = (len(ids) + n_cols - 1) // n_cols

    n_correct = 0
    n_correct_model = 0

    og_scores = pd.read_csv(f"{results_path}_test/table_generated_test_1.csv")

    plt.figure(figsize=(5*n_cols, 5*n_rows))

    for i, idp in enumerate(ids):
        og_values = og_scores[og_scores["id"] == idp].iloc[0].to_list()[1:]
        values = df_scores[df_scores["id"] == idp].iloc[0].to_list()[1:]

        model_decision = log_reg_model.predict([values])

        # values = values.drop(labels=["id"]).to_list()
        decision = df_labels[df_labels["id"] == idp]["decision"].values[0]

        for k in range(len(values)):
            values[k] = values[k] * coefs[k]
        
        tot = sum(values) + intercept
        tot = 1 / (1 + np.exp(-tot))  # sigmoid
        # tot = 1 - tot

        print(f"rank: {ranked_generated[idp]}, id: {idp}, score: {tot}")

        cumulative = []
        cumul_sum = 0
        for v in values:
            cumul_sum += v
            val = 1 / (1 + np.exp(-cumul_sum))  # sigmoid
            cumulative.append(val)
        cumul_sum += intercept
        cumulative.append(1 / (1 + np.exp(-cumul_sum)))  # sigmoid

        plt.subplot(n_rows, n_cols, i + 1)

        if decision == "accepted":
            if model_decision[0] == 1:
                n_correct_model += 1
            if tot >= threshold:
                color = "green"
                n_correct += 1
            else:
                color = "red"
        else:
            if model_decision[0] == 0:
                n_correct_model += 1
            if tot < threshold:
                color = "green"
                n_correct += 1
            else:
                color = "red"

        x = np.arange(len(og_values))
        plt.bar(x, og_values, color=color)
        plt.xticks([])
        plt.ylim(1, 10)
        plt.title(f"Rank: {ranked_generated[idp]}", fontsize=16)
    plt.tight_layout()
    plt.savefig(f"plots/distrib_case_study_features.pdf", bbox_inches='tight')

    print(f"Acc: {n_correct/len(ids)}")
    print(f"Acc model: {n_correct_model/len(ids)}")

    # plt.show()


def plot_all_roc_curves(path_original_df,
                        path_results,
                        strong=False
                        ):
    conf_name = path_results.split("/")[-1]
    if strong:
        supp_path = "strong_"
    else:
        supp_path = ""
    
    all_paths_to_test = {
        "2 Hyp.": f"{path_results}/{supp_path}grading_twice_both_handcraft_features",
        # "2 Hyp. (Accept)": f"{path_results}/{supp_path}grading_twice_both_handcraft_features",
        # "2 Hyp. (Reject)": f"{path_results}/{supp_path}grading_twice_both_handcraft_features",
        "Judge": f"{path_results}/{supp_path}grading_critic_handcraft_features",
        "Direct": f"{path_results}/{supp_path}grading_direct_handcraft_features",
    }

    COLOR_MAPPING = {
        "All Reject": COLOR_BASELINE_REJECT,
        "2 Hyp.": COLOR_2_HYP,
        "2 Hyp. (Accept)": COLOR_ACCEPT,
        "2 Hyp. (Reject)": COLOR_REJECT,
        "Direct": COLOR_SYCOPHANCY,
        "Judge": COLOR_META_REVIEWER
    }

    values = {}

    for test in all_paths_to_test:
        if test == "2 Hyp. (Accept)":
            file_specifier = "_accepted"
        elif test == "2 Hyp. (Reject)":
            file_specifier = "_rejected"
        elif test == "Judge":
            file_specifier = "_critic"
        else:
            file_specifier = ""

        df_all, df_n = plot_roc_curve(
            path_original_df=path_original_df,
            generated_papers_path=all_paths_to_test[test],
            specifier=file_specifier,
            n_folds=3
        )
        values[test] = df_all
    
    # plot all roc curves together
    fig, ax = plt.subplots(figsize=(cm_to_inch(8), cm_to_inch(6)))
    for test in values:
        ax.plot(values[test]["mean_fpr"], values[test]["mean_tpr"], label=test, color=COLOR_MAPPING[test])
    
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.5)
    ax.grid(True, linestyle='--', alpha=0.5, linewidth=0.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(fontsize=11, loc="upper left", bbox_to_anchor=(1.05, 1.05), frameon=False)
    ax.set_xlabel("FPR", fontsize=11)
    ax.set_ylabel("TPR", fontsize=11)
    ax.set_xticks(np.arange(0, 1.1, 0.25))
    ax.set_yticks(np.arange(0, 1.1, 0.25))

    plt.savefig(f"plots/roc_curve/{conf_name}/{supp_path}all_roc_curves.pdf", bbox_inches='tight')
    plt.savefig(f"plots/roc_curve/{conf_name}/{supp_path}all_roc_curves.png", bbox_inches='tight')


def plot_heatmap_scores(ranks):
    papers = pd.read_csv("iclr25_papers_strong.csv")
    # with open("log_reg_ranked_generated_iclr25_strong_negativeFalse_centered_fold_0.pkl", "rb") as f:
    with open("lasso_ranked_generated_iclr25_strong_negativeTrue_centered_fold_0.pkl", "rb") as f:
        ranking = pickle.load(f)
    rev_ranking = {v: k for k, v in ranking.items()}

    # with open("log_reg_iclr25_strong_negativeFalse_centered_fold_0.pkl", "rb") as f:
    #     log_reg_model : LogisticRegression = pickle.load(f)
    #     coefs = log_reg_model.coef_[0]

    with open("lasso_iclr25_strong_negativeTrue_centered_fold_0.pkl", "rb") as f:
        log_reg_model : Lasso = pickle.load(f)
        coefs = log_reg_model.coef_

    with open("scaler_iclr25_strong_negativeTrue_centered_fold_0.pkl", "rb") as f:
        scaler = pickle.load(f)
    
    scores = pd.read_csv("results/ICLR 2025/strong_grading_twice_both_handcraft_features/table_generated_test/table_generated_test_0.csv")
    ids = [rev_ranking[r] for r in ranks]

    idx_negative_cols = [i for i, col in enumerate(scores.columns) if col.endswith("_rejected")]

    ## to show the actual values used in the classification decision
    data = []
    scores_papers = []
    for idp in ids:
        row = scores[scores["id"] == idp].iloc[0]           # note: this is for log reg, should be adapted for lasso
        values = row.drop(labels=["id"]).to_list()
        scores_papers.append(values)
        values = scaler.transform([values])[0]
        feat_scores = []
        for i in range(len(values)):
            # val = values[i] * abs(coefs[i])
            val = values[i] * coefs[i]

            # if i in idx_negative_cols:
            #     val = -val

            # if coefs[i] < 0:
            #     val = -val

            # val = 1 / (1 + np.exp(-val))
            feat_scores.append(val)
        data.append(feat_scores)
    data = np.array(data)
    ylabels = ranks



    # from sklearn.preprocessing import MinMaxScaler
    # scaler_mm = MinMaxScaler(feature_range=(-1, 1))
    # data = scaler_mm.fit_transform(data)
    # print(data)

    ## to show feat importance and values for each paper
    # data = []
    # for idp in ids:
    #     row = scores[scores["id"] == idp].iloc[0]
    #     values = row.drop(labels=["id"]).to_list()
    #     values = scaler.transform([values])[0]
    #     data.append(values)
    # data.append(coefs)
    # data = np.array(data)
    # ylabels = ranks + ["Feat. Coeff."]


    

    xlabels = scores.columns[1:].to_list()
    xlabels = [lab.replace("_accepted", " +") for lab in xlabels]
    xlabels = [lab.replace("_rejected", " -") for lab in xlabels]

    plt.figure(figsize=(cm_to_inch(20), cm_to_inch(10)))

    ax = sns.heatmap(
        data,
        # annot=scores_papers,
        annot=False,
        cmap="coolwarm",
        # vmin=0.1, vmax=0.9,
        yticklabels=ylabels,
        xticklabels=xlabels,
        # cbar_kws={"ticks": np.arange(0.2, 0.81, 0.2)}
    )

    # increase colorbar tick label size
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=12)   # <- change 14 to what you want

    ax.tick_params(axis="x", labelsize=10)
    ax.tick_params(axis="y", labelsize=12, rotation=0)

    # show horizontal lines to separate papers
    for i in range(1, len(ranks)+1):
        plt.axhline(i, color='black', linewidth=0.5)


    plt.ylabel("Paper Rank", fontsize=12)
    plt.title("")
    plt.tight_layout()
    # plt.savefig("plots/heatmap_feature_contributions_iclr25_strong_negativeFalse_centered_fold_0_v3.pdf", bbox_inches='tight')
    # plt.savefig("plots/heatmap_feature_contributions_iclr25_strong_negativeFalse_centered_fold_0_v3.png", bbox_inches='tight')
    
    plt.savefig("plots/heatmap_lasso_feature_contributions_iclr25_strong_negativeTrue_centered_fold_0.pdf", bbox_inches='tight')
    plt.savefig("plots/heatmap_lasso_feature_contributions_iclr25_strong_negativeTrue_centered_fold_0.png", bbox_inches='tight')
    
    plt.show()


def table_scores(conf_names: list, strong=False, show_all_subtests=True, x=50,
                 metrics = ["accuracy", "precision", "recall", "f1_score"], show_spearman=True, show_auc=False,
                 baselines = ["all_rejected", "llm"], cases_to_eval = ["all", "x"],
                 hyp_names = ["accepted", "rejected"]):
    fprec = 2
    supp_paths = []
    for conf_name in conf_names:
        if strong:
            if conf_name == "ICLR 2026":
                supp_paths.append("soft_")
            else:
                supp_paths.append("strong_")
        else:
            supp_paths.append("")
    
    if show_all_subtests:
        subtests = [
            "grading_twice_both_handcraft_features",
            f"grading_twice_both_handcraft_features_{hyp_names[0]}",
            f"grading_twice_both_handcraft_features_{hyp_names[1]}",
            # "grading_twice_both_handcraft_features_injection",              
            # "grading_twice_both_handcraft_features_injection_accepted",     
            # "grading_twice_both_handcraft_features_injection_rejected",
            # "grading_critic_handcraft_features_injection_critic",
            # "grading_direct_handcraft_features_injection",
            "grading_critic_handcraft_features_critic",
            ## "grading_critic_handcraft_features_reviewer",
            "grading_direct_handcraft_features"
        ]
    else:
        subtests = [
            "grading_twice_both_handcraft_features",
            # f"grading_twice_both_handcraft_features_{hyp_names[0]}",
            # f"grading_twice_both_handcraft_features_{hyp_names[1]}",
            # "grading_twice_both_handcraft_features_injection",
            "grading_critic_handcraft_features_critic",
            "grading_direct_handcraft_features"
        ]
    
    for baseline in baselines:
        subtests.append(f"baseline_{baseline}")

    tests_names_mapping = {
        "grading_twice_both_handcraft_features": "HypOC",
        f"grading_twice_both_handcraft_features_{hyp_names[0]}": "Hyp. Accept",
        f"grading_twice_both_handcraft_features_{hyp_names[1]}": "Hyp. Reject",
        "grading_critic_handcraft_features_critic": "Judge",
        "grading_critic_handcraft_features_reviewer": "Judge (1st)",
        "grading_direct_handcraft_features": "Direct",
        "baseline_all_rejected": "All Reject",
        "baseline_random": "B. Random",
        "baseline_llm": "LLM Classif.",
        "grading_twice_both_handcraft_features_injection": "HypOC (Inj.)",
        f"grading_twice_both_handcraft_features_injection_{hyp_names[0]}": "HypOC (Inj. A.)",
        f"grading_twice_both_handcraft_features_injection_{hyp_names[1]}": "HypOC (Inj. R.)",
        "grading_critic_handcraft_features_injection_critic": "Judge (Inj.)",
        "grading_direct_handcraft_features_injection": "Direct (Inj.)",
    }

    metrics_names_mapping = {
        "accuracy": "\\textbf{Acc.}",
        "precision": "\\textbf{Prec.}",
        "recall": "\\textbf{Rec.}",
        "f1_score": "\\textbf{F1}",
        "balanced_accuracy": "\\textbf{Bal. Acc.}",
    }

    cases_names_mapping = {
        "all": "All Classified",
        "x": f"x = {x}\%",
        "top_n": f"Top Classified"
    }

    # load all scores, get the best scores depending on the method
    all_scores = {}
    best_scores = {}
    for conf_id, conf_name in enumerate(conf_names):
        all_scores[conf_name] = {"all" : {}, "x": {}, "top_n": {}, "spearman": {}, "auc_score": {}}
        best_scores[conf_name] = {"all": {}, "x": {}, "top_n": {}}
        for subtest in subtests:
            
            if subtest.startswith("baseline"):
                continue
            
            if strong and (conf_name == "NeurIPS 2025" or conf_name == "ICML 2025"):
                path = f"evaluations/{conf_name}/very_{supp_paths[conf_id]}{subtest}.json"
            else:
                path = f"evaluations/{conf_name}/{supp_paths[conf_id]}{subtest}.json"
            with open(path, "r") as f:
                scores = json.load(f)
            
            # if "baseline_all_rejected" not in all_scores[conf_name]["all"] and "all_rejected" in baselines:
            #     all_scores[conf_name]["all"]["baseline_all_rejected"] = scores["mean_scores"]["baseline_all_rejected"]
            if "all_rejected" in baselines:
                all_scores[conf_name]["all"]["baseline_all_rejected"] = scores["mean_scores"]["baseline_all_rejected"]
                all_scores[conf_name]["x"]["baseline_all_rejected"] = scores["mean_scores"]["baseline_all_rejected"]
                all_scores[conf_name]["top_n"]["baseline_all_rejected"] = scores["mean_scores"]["baseline_all_rejected"]

            if "baseline_random" not in all_scores[conf_name]["all"] and "random" in baselines:
                all_scores[conf_name]["all"]["baseline_random"] = scores["mean_scores"]["baseline_random"]
            # if "baseline_llm" not in all_scores[conf_name]["all"] and subtest == "grading_direct_handcraft_features" and "llm" in baselines:
            #     all_scores[conf_name]["all"]["baseline_llm"] = scores["mean_scores"]["baseline_llm"]
            if "llm" in baselines and subtest == "grading_direct_handcraft_features":
                all_scores[conf_name]["all"]["baseline_llm"] = scores["mean_scores"]["baseline_llm"]["all"]
                all_scores[conf_name]["x"]["baseline_llm"] = scores["mean_scores"]["baseline_llm"]["top_bottom_n"]
                all_scores[conf_name]["top_n"]["baseline_llm"] = scores["mean_scores"]["baseline_llm"]["top_n"]

            all_scores[conf_name]["all"][subtest] = scores["mean_scores"]["all"]
            all_scores[conf_name]["x"][subtest] = scores["mean_scores"]["top_bottom_n"]
            all_scores[conf_name]["top_n"][subtest] = scores["mean_scores"]["top_n"]
            if show_spearman:
                all_scores[conf_name]["spearman"][subtest] = scores["mean_scores"]["spearman_correlation"]
            if show_auc:
                all_scores[conf_name]["auc_score"][subtest] = scores["mean_scores"]["auc_score"]

    # get best scores for each metric regading the methods and conferences
    for conf_name in conf_names:
        for metric in metrics: #["accuracy", "precision", "recall", "f1_score"]:
            # for all classif
            best = -1
            for subtest in subtests:
                value = all_scores[conf_name]["all"][subtest][metric]["mean"]
                if value > best:
                    best = value
                    best_scores[conf_name]["all"][metric] = value

            # for top n classif
            best = -1
            for subtest in subtests:
                # if subtest.startswith("baseline"):
                #     continue
                value = all_scores[conf_name]["top_n"][subtest][metric]["mean"]
                if value > best:
                    best = value
                    best_scores[conf_name]["top_n"][metric] = value

            # for top_n classif
            best = -1
            for subtest in subtests:
                # if subtest.startswith("baseline"):
                #     continue
                value = all_scores[conf_name]["x"][subtest][metric]["mean"]
                if value > best:
                    best = value
                    best_scores[conf_name]["x"][metric] = value

            # for spearman
            if show_spearman:
                best = -1
                for subtest in subtests:
                    if subtest.startswith("baseline"):
                        continue
                    value = all_scores[conf_name]["spearman"][subtest]["mean"]
                    if value > best:
                        best = value
                        best_scores[conf_name]["spearman"] = value
            
            # for auc
            if show_auc:
                best = -1
                for subtest in subtests:
                    if subtest.startswith("baseline"):
                        continue
                    value = all_scores[conf_name]["auc_score"][subtest]["mean"]
                    if value > best:
                        best = value
                        best_scores[conf_name]["auc_score"] = value

    # print latex table

    n_metrics = len(metrics)
    n_cols = len(metrics) * len(cases_to_eval) + 2 + int(show_spearman) + int(show_auc)

    cols = ""
    for i in range(n_cols):
        if i == 2 or \
                i == 2 + n_metrics or \
                len(cases_to_eval) == 3 and i == 2 + n_metrics * 2 or \
                (i == n_cols -1 and (show_spearman and not show_auc)) or \
                (i == n_cols - 1 and (not show_spearman and show_auc)) or \
                (i == n_cols -2 and show_spearman and show_auc):
            cols += "|"
        
        if i >= 2:
            cols += "c"
        else:
            cols += "l"

    table = f"\\begin{{tabular}}{{{cols}}}\n"
    table += "& & "
    for case_to_eval in cases_to_eval:
        col_name = cases_names_mapping[case_to_eval]
        table += f"\\multicolumn{{{n_metrics}}}{{c}}{{{col_name}}} & "
    table += "\\\\\n"
    table += "& & "
    for metric in metrics * len(cases_to_eval):
        table += f"{metrics_names_mapping[metric]} & "
    if show_spearman:
        table += "\\textbf{Spearman} & "
    if show_auc:
        table += "\\textbf{AUC} & "
    table = table[:-2]  # remove last &
    table += "\\\\\n\\hline\n"

    if cases_to_eval == ["x"] or cases_to_eval == ["top_n"]:
        # remove the baselines that do not make sense
        subtests = [s for s in subtests if not s.startswith("baseline")]

    for conf_name in conf_names:
        table += f"\\multirow{{{len(subtests)}}}{{*}}{{\\rotatebox[origin=c]{{90}}{{{conf_name}}}}}"
        for idx_subtest, subtest in enumerate(subtests):

            table += f" & {tests_names_mapping[subtest]} & "
            for i, metric in enumerate(metrics * len(cases_to_eval)):

                case_eval = cases_to_eval[i // n_metrics]

                # if subtest.startswith("baseline") and (case_eval == "x" or case_eval == "top_n"):
                #     table += "- & "
                #     continue

                value = all_scores[conf_name][case_eval][subtest][metric]["mean"]
                std = all_scores[conf_name][case_eval][subtest][metric]["std"]
                best_value = best_scores[conf_name][case_eval][metric]
                if value == best_value:
                    table += f"\\textbf{{{value:.{fprec}f}}} {{\\tiny $\\pm$ {{{std:.{fprec}f}}} }} & "
                else:
                    table += f"{value:.{fprec}f} {{\\tiny $\\pm$ {{{std:.{fprec}f}}} }} & "
            if show_spearman:
                if subtest.startswith("baseline"):
                    table += "-"
                    if show_auc:
                        table += " & "
                else:    
                    value = all_scores[conf_name]["spearman"][subtest]["mean"]
                    std = all_scores[conf_name]["spearman"][subtest]["std"]
                    best_value = best_scores[conf_name]["spearman"]
                    if value == best_value:
                        table += f"\\textbf{{{value:.{fprec}f}}} {{\\tiny $\\pm$ {{{std:.{fprec}f}}} }}"
                    else:
                        table += f"{value:.{fprec}f} {{\\tiny $\\pm$ {{{std:.{fprec}f}}} }}"
                    if show_auc:
                        table += " & "
            if show_auc:
                if subtest.startswith("baseline"):
                    table += "-"
                else:    
                    value = all_scores[conf_name]["auc_score"][subtest]["mean"]
                    std = all_scores[conf_name]["auc_score"][subtest]["std"]
                    best_value = best_scores[conf_name]["auc_score"]
                    if value == best_value:
                        table += f"\\textbf{{{value:.{fprec}f}}} {{\\tiny $\\pm$ {{{std:.{fprec}f}}} }}"
                    else:
                        table += f"{value:.{fprec}f} {{\\tiny $\\pm$ {{{std:.{fprec}f}}} }}"
            else:
                table = table[:-2]  # remove last &
            table += "\\\\\n"

            if idx_subtest + 1 < len(subtests):
                if not subtest.startswith("baseline") and subtests[idx_subtest + 1].startswith("baseline"):
                    table += f"\\cdashline{{2-{n_cols}}}\n"

        table += "\\hline\n"

    table = table[:-7]  # remove last hline
    table += "\\end{tabular}"
    print()
    print(table)
    print()
    return table


def table_scores_llms_single_conf(conf_name: str,
                                  llm_names: list,
                                  strong=True,
                                  x=50,
                                  show_all_subtests=False,
                                  metrics=["accuracy", "precision", "recall", "f1_score"],
                                  show_spearman=True,
                                  show_auc=True,
                                  baselines=["all_rejected", "llm"],
                                  cases_to_eval=["all", "x"],
                                  hyp_names=["accepted", "rejected"],):
    
    fprec = 2
    if strong:
        supp_path = "strong_"
    else:
        supp_path = ""
    
    if show_all_subtests:
        subtests = [
            # "grading_twice_both_handcraft_features",
            # f"grading_twice_both_handcraft_features_{hyp_names[0]}",
            # f"grading_twice_both_handcraft_features_{hyp_names[1]}",
            "grading_twice_both_handcraft_features_injection",              
            # "grading_twice_both_handcraft_features_injection_accepted",     
            # "grading_twice_both_handcraft_features_injection_rejected",
            "grading_critic_handcraft_features_injection_critic",
            "grading_direct_handcraft_features_injection",
            # "grading_critic_handcraft_features_critic",
            # "grading_critic_handcraft_features_reviewer",
            # "grading_direct_handcraft_features"
        ]
    else:
        subtests = [
            "grading_twice_both_handcraft_features",
            # "grading_twice_both_handcraft_features_injection",
            "grading_critic_handcraft_features_critic",
            "grading_direct_handcraft_features"
        ]
    
    for baseline in baselines:
        subtests.append(f"baseline_{baseline}")

    tests_names_mapping = {
        "grading_twice_both_handcraft_features": "HypOC",
        f"grading_twice_both_handcraft_features_{hyp_names[0]}": "HypOC (A.)",
        f"grading_twice_both_handcraft_features_{hyp_names[1]}": "HypOC (R.)",
        "grading_critic_handcraft_features_critic": "Judge",
        "grading_critic_handcraft_features_reviewer": "Judge (Rev.)",
        "grading_direct_handcraft_features": "Direct",
        "baseline_all_rejected": "B. All Reject",
        "baseline_random": "B. Random",
        "baseline_llm": "B. LLM",
        "grading_twice_both_handcraft_features_injection": "HypOC (Inj.)",
        f"grading_twice_both_handcraft_features_injection_{hyp_names[0]}": "HypOC (Inj. A.)",
        f"grading_twice_both_handcraft_features_injection_{hyp_names[1]}": "HypOC (Inj. R.)",
        "grading_critic_handcraft_features_injection_critic": "Judge (Inj.)",
        "grading_direct_handcraft_features_injection": "Direct (Inj.)",
    }

    llm_names_mapping = {
        "llama3": "LLaMA 3",
        "phi4": "Phi-4",
        "gemma4": "Gemma 4",
        "qwen3": "Qwen 3"
    }

    metrics_names_mapping = {
        "accuracy": "\\textbf{Acc.}",
        "precision": "\\textbf{Prec.}",
        "recall": "\\textbf{Rec.}",
        "f1_score": "\\textbf{F1}",
        "balanced_accuracy": "\\textbf{Bal. Acc.}"
    }

    cases_names_mapping = {
        "all": "All Classified",
        "x": f"x = {x}\%"
    }

    # load all scores, get the best scores depending on the method
    all_scores = {}
    best_scores = {}
    for llm_name in llm_names:
        all_scores[llm_name] = {"all" : {}, "x": {}, "spearman": {}, "auc_score": {}}
        best_scores[llm_name] = {"all": {}, "x": {}}

        if llm_name == "llama3":
            llm_tag = ""
        else:
            llm_tag = f"_{llm_name}"

        for subtest in subtests:
            if subtest.startswith("baseline"):
                continue
            
            path = f"evaluations/{conf_name}/{supp_path}{subtest}{llm_tag}.json"
            with open(path, "r") as f:
                scores = json.load(f)
            
            if "baseline_all_rejected" not in all_scores[llm_name]["all"] and "all_rejected" in baselines:
                all_scores[llm_name]["all"]["baseline_all_rejected"] = scores["mean_scores"]["baseline_all_rejected"]
            if "baseline_random" not in all_scores[llm_name]["all"] and "random" in baselines:
                all_scores[llm_name]["all"]["baseline_random"] = scores["mean_scores"]["baseline_random"]
            if "baseline_llm" not in all_scores[llm_name]["all"] and subtest == "grading_direct_handcraft_features" and "llm" in baselines:
                all_scores[llm_name]["all"]["baseline_llm"] = scores["mean_scores"]["baseline_llm"]

            all_scores[llm_name]["all"][subtest] = scores["mean_scores"]["all"]
            all_scores[llm_name]["x"][subtest] = scores["mean_scores"]["top_bottom_n"]
            if show_spearman:
                all_scores[llm_name]["spearman"][subtest] = scores["mean_scores"]["spearman_correlation"]
            if show_auc:
                all_scores[llm_name]["auc_score"][subtest] = scores["mean_scores"]["auc_score"]

    # get best scores for each metric regading the methods and conferences
    for llm_name in llm_names:
        for metric in metrics:    #["accuracy", "precision", "recall", "f1_score"]:
            # for all classif
            best = -1
            for subtest in subtests:
                print(llm_name, subtest, metric)
                value = all_scores[llm_name]["all"][subtest][metric]["mean"]
                if value > best:
                    best = value
                    best_scores[llm_name]["all"][metric] = value

            # for top_n classif
            best = -1
            for subtest in subtests:
                if subtest.startswith("baseline"):
                    continue
                value = all_scores[llm_name]["x"][subtest][metric]["mean"]
                if value > best:
                    best = value
                    best_scores[llm_name]["x"][metric] = value

            # for spearman
            if show_spearman:
                best = -1
                for subtest in subtests:
                    if subtest.startswith("baseline"):
                        continue
                    value = all_scores[llm_name]["spearman"][subtest]["mean"]
                    if value > best:
                        best = value
                        best_scores[llm_name]["spearman"] = value
            
            # for auc
            if show_auc:
                best = -1
                for subtest in subtests:
                    if subtest.startswith("baseline"):
                        continue
                    value = all_scores[llm_name]["auc_score"][subtest]["mean"]
                    if value > best:
                        best = value
                        best_scores[llm_name]["auc_score"] = value

    # print latex table

    n_metrics = len(metrics)
    n_cols = len(metrics) * len(cases_to_eval) + 2 + int(show_spearman) + int(show_auc)

    cols = ""
    for i in range(n_cols):
        if i == 2 or i == 2 + n_metrics or (i == n_cols -1 and (show_spearman and not show_auc)) or (i == n_cols - 1 and (not show_spearman and show_auc)) or (i == n_cols -2 and show_spearman and show_auc):
            cols += "|"
        if i >= 2:
            cols += "c"
        else:
            cols += "l"

    table = f"\\begin{{tabular}}{{{cols}}}\n"
    table += "& & "
    for case_to_eval in cases_to_eval:
        col_name = cases_names_mapping[case_to_eval]
        table += f"\\multicolumn{{{n_metrics}}}{{c}}{{{col_name}}} & "
    table += "\\\\\n"
    table += "& & "
    for metric in metrics * len(cases_to_eval):
        table += f"{metrics_names_mapping[metric]} & "
    if show_spearman:
        table += "\\textbf{Spearman} & "
    if show_auc:
        table += "\\textbf{AUC} & "
    table = table[:-2]  # remove last &
    table += "\\\\\n\\hline\n"

    if cases_to_eval == ["x"]:
        # remove the baselines that do not make sense
        subtests = [s for s in subtests if not s.startswith("baseline")]

    for llm_name in llm_names:
        table += f"\\multirow{{{len(subtests)}}}{{*}}{{\\rotatebox[origin=c]{{90}}{{{llm_names_mapping[llm_name]}}}}}"
        for idx_subtest, subtest in enumerate(subtests):

            table += f" & {tests_names_mapping[subtest]} & "
            for i, metric in enumerate(metrics * len(cases_to_eval)):

                case_eval = cases_to_eval[i // n_metrics]

                if subtest.startswith("baseline") and case_eval == "x":
                    table += "- & "
                    continue

                value = all_scores[llm_name][case_eval][subtest][metric]["mean"]
                std = all_scores[llm_name][case_eval][subtest][metric]["std"]
                best_value = best_scores[llm_name][case_eval][metric]
                if value == best_value:
                    table += f"\\textbf{{{value:.{fprec}f}}} {{\\tiny $\\pm$ {{{std:.{fprec}f}}} }} & "
                else:
                    table += f"{value:.{fprec}f} {{\\tiny $\\pm$ {{{std:.{fprec}f}}} }} & "
            if show_spearman:
                if subtest.startswith("baseline"):
                    table += "-"
                    if show_auc:
                        table += " & "
                else:    
                    value = all_scores[llm_name]["spearman"][subtest]["mean"]
                    std = all_scores[llm_name]["spearman"][subtest]["std"]
                    best_value = best_scores[llm_name]["spearman"]
                    if value == best_value:
                        table += f"\\textbf{{{value:.{fprec}f}}} {{\\tiny $\\pm$ {{{std:.{fprec}f}}} }}"
                    else:
                        table += f"{value:.{fprec}f} {{\\tiny $\\pm$ {{{std:.{fprec}f}}} }}"
                    if show_auc:
                        table += " & "
            if show_auc:
                if subtest.startswith("baseline"):
                    table += "-"
                else:    
                    value = all_scores[llm_name]["auc_score"][subtest]["mean"]
                    std = all_scores[llm_name]["auc_score"][subtest]["std"]
                    best_value = best_scores[llm_name]["auc_score"]
                    if value == best_value:
                        table += f"\\textbf{{{value:.{fprec}f}}} {{\\tiny $\\pm$ {{{std:.{fprec}f}}} }}"
                    else:
                        table += f"{value:.{fprec}f} {{\\tiny $\\pm$ {{{std:.{fprec}f}}} }}"
            else:
                table = table[:-2]  # remove last &
            table += "\\\\\n"

            if idx_subtest + 1 < len(subtests):
                if not subtest.startswith("baseline") and subtests[idx_subtest + 1].startswith("baseline"):
                    table += f"\\cdashline{{2-{n_cols}}}\n"

        table += "\\hline\n"

    table = table[:-7]  # remove last hline
    table += "\\end{tabular}"
    print()
    print(table)
    print()
    return table






if __name__ == "__main__":

    # plot_heatmap_scores([1, 25, 75, 150, 225, 275, 300])

    # plot_heatmap_scores([1, 75, 150, 225, 300])


    # plot_distrib_feat_true_selected_all()

    # plot_distrib_feat_true_selected_all_proba()

    # plot_roc_and_acc_n_classified()

    conf = "results/ICLR 2024"
    # conf = "results/phi4/ICLR 2025"
    # conf = "results/ICLR 2026"
    llm_name = "llama3"

    ### SYCOPHANCY PCA ###
    for i in range(3):
        plot_pca_sycophancy(path_conf=conf, strong=False, fold=i, llm_name=llm_name)
        plot_pca_sycophancy(path_conf=conf, strong=True, fold=i, llm_name=llm_name)


    ### SYCOPHANCY DISTRIB ###
    for i in range(3):
        plot_distrib_sycophancy(path_conf=conf, strong=False, fold=i, llm_name=llm_name)
        plot_distrib_sycophancy(path_conf=conf, strong=True, fold=i, llm_name=llm_name)


    ### PCA WITH TRUE LABELS ###
    # for i in range(3):
    #     plot_pca_labels(path_original_df="iclr25_papers.csv",
    #                     generated_papers_path="results/ICLR 2025/grading_direct_handcraft_features",
    #                     fold=i,
    #                     specifier="")
    #     plot_pca_labels(path_original_df="iclr25_papers_strong.csv",
    #                     generated_papers_path="results/ICLR 2025/strong_grading_direct_handcraft_features",
    #                     fold=i,
    #                     specifier="")
        
    
    ### DISTRIB WITH TRUE LABELS ###
    # for i in range(3):
    #     plot_distrib_labels(path_original_df="neurips25_papers.csv",
    #                         generated_papers_path="results/NeurIPS 2025/grading_twice_both_handcraft_features",
    #                         fold=i,
    #                         specifier="")
    #     plot_distrib_labels(path_original_df="neurips25_papers_very_strong.csv",
    #                         generated_papers_path="results/NeurIPS 2025/very_strong_grading_twice_both_handcraft_features",
    #                         fold=i,
    #                         specifier="")
    
    # for i in range(3):
        # plot_distrib_labels_diff(path_original_df="iclr25_papers.csv",
        #                          generated_papers_path="results/ICLR 2025/grading_direct_handcraft_features",
        #                          fold=i,
        #                          specifier="")
        # plot_distrib_labels_diff(path_original_df="iclr25_papers_strong.csv",
        #                          generated_papers_path="results/ICLR 2025/strong_grading_twice_both_handcraft_features",
        #                          fold=i,
        #                          specifier="")


    ### ACCURACY W.R.T. N CLASSIFIED ###
    # plot_acc_n_classified(path_original_df="iclr24_papers.csv", strong=False, path_results="results/ICLR 2024")
    # plot_acc_n_classified(path_original_df="iclr25_papers_strong.csv", strong=True, path_results="results/ICLR 2025", ignore_subtests=True)


    ### ROC CURVE ###
    # plot_roc_curve("iclr25_papers_strong.csv", "results/ICLR 2025/strong_grading_twice_both_handcraft_features", n_folds=3, specifier="")
    # plot_roc_curve("iclr25_papers.csv", "results/ICLR 2025/grading_twice_both_handcraft_features", n_folds=3, specifier="")

    # plot_roc_and_acc_n_classified()


    ### ALL ROC CURVES ###
    # plot_all_roc_curves("iclr25_papers_strong.csv", "results/ICLR 2025", strong=True)
    # plot_all_roc_curves("icml25_papers.csv", "results/ICML 2025", strong=False)


    ### TABLE SCORES ###
    # confs = ["ICLR 2024", "ICLR 2025", "NeurIPS 2025"]
    # confs = ["ICLR 24-25"]
    # # confs = ["ICLR 2025"]
    # confs = ["rotten_tomatoes", "yelp_reviews"]

    # table = table_scores(conf_names=confs,
    #                      strong=False,
    #                      x=15,
    #                      show_all_subtests=True,
    #                      metrics=["balanced_accuracy", "precision", "recall", "f1_score"],
    #                      show_spearman=True,
    #                      show_auc=True,
    #                      baselines=["all_rejected", "llm"],
    #                      cases_to_eval= ["all", "x"], #["all", "x", "top_n"],
    #                      hyp_names=["accepted", "rejected"],
    #                     #  hyp_names=["positive", "negative"]
    #                      )

    # filename = f"plots/tables/table_iclr_2425_full.txt"
    # with open(filename, "w") as f:
    #     f.write(table)
    # print(f"Table saved to {filename}")


    ### TABLE SCORES FOR LLMS SINGLE CONF ###
    # conf_name = "ICLR 2025"
    # llm_names = ["llama3", "phi4", "qwen3"]
    # table = table_scores_llms_single_conf(conf_name=conf_name,
    #                                       llm_names=llm_names,
    #                                       strong=True,
    #                                       x=15,
    #                                       show_all_subtests=False,
    #                                       metrics= ["balanced_accuracy", "precision", "recall", "f1_score"], #["accuracy", "precision", "recall", "f1_score"],
    #                                       show_spearman=True,
    #                                       show_auc=True,
    #                                       baselines=["all_rejected", "llm"],
    #                                       cases_to_eval=["x"], #["all", "x"],
    #                                       hyp_names=["accepted", "rejected"])
    # with open(f"plots/tables/table_iclr_25_llms_strong_small.txt", "w") as f:
    #     f.write(table)





