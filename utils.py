
from prompts import PROMPTS
from pdf_reader import PaperReader

import pandas as pd
import json
import os
from sklearn.model_selection import KFold
from math import ceil, floor


def get_papers_text(papers: pd.DataFrame,
                    indicate_decision: bool = True,
                    paper_text: str = "abstract",
                    paper_folder_path: str = "iclr25_papers") -> str:
    """
    Get the text from the papers.

    Parameters
    ----------
    papers : pd.DataFrame
             The papers dataframe containing the accepted and rejected papers.
    indicate_decision : bool, default=True
                        If True, the prompt will indicate the decision of the paper (accepted or rejected).
    paper_text : str, default="abstract"
                 Whether to show only the title and abstract ('abstract') or the full paper text ('full')
    paper_folder_path : str, default="iclr25_papers"
                        The path to the folder containing the papers.

    Return
    ------
    str
        The text of the papers to be put in the prompt.
    """
    if paper_text not in ["abstract", "full"]:
        raise ValueError("paper_text must be 'abstract' or 'full'")
    start_papers = "---PAPER START---" if not indicate_decision else "---{decision} PAPER START---"
    end_papers = "---PAPER END---" if not indicate_decision else "---{decision} PAPER END---"
    papers_text = ""

    if paper_text == "abstract":
        for i, row in papers.iterrows():
            if indicate_decision:
                papers_text += f"{start_papers.format(decision=row['decision'].upper())}\nTITLE: {row['title']}\nAbstract: {row['abstract']}\n{end_papers.format(decision=row['decision'].upper())}\n\n"
            else:
                papers_text += f"{start_papers}\nTitle: {row['title']}\nABSTRACT: {row['abstract']}\n{end_papers}\n\n"
    elif paper_text == "full":
        pdf_reader = PaperReader()
        to_remove_rejected = ["Under review as a conference paper at ICLR 2025", "Anonymous authors", "Paper under double-blind review"]
        to_remove_accepted = ["Published as a conference paper at ICLR 2025"]
        to_remove = {"accepted": to_remove_accepted, "rejected": to_remove_rejected}
        for i, row in papers.iterrows():
            paper_text = pdf_reader.read_file(f"{paper_folder_path}/{row['pdf_filename']}", row['decision'], to_remove[row['decision']], row['title'])
            if indicate_decision:
                papers_text += f"{start_papers.format(decision=row['decision'].upper())}\n{paper_text}\n{end_papers.format(decision=row['decision'].upper())}\n\n"
            else:
                papers_text += f"{start_papers}\n{paper_text}\n{end_papers}\n\n"

    return papers_text

    
def parse_output_names(output: str) -> list[str]:
    """
    Parse the LLM's output to extract the generated names (features, values, ...).
    Output is supposed to be structured with one feature per line, starting with a '-'.
    
    Parameters
    ----------
    output: str
            The LLM's output to parse
    
    Return
    ------
    list[str]
            The generated names extracted from the LLM's output
    """
    output = output.strip().split("\n")
    features = []
    for line in output:
        try:
            line = line.strip().lstrip("- ")
            if line != "":
                features.append(line)
        except:
            print(f"Error parsing line: {line}", flush=True)
            continue
    return features


def parse_output_feat_values(output: str) -> dict:
    """
    Parse the LLM's output to extract the generated features and their values.
    Output is supposed to be formatted like:
    - feature_name: value1, value2, value3
    - feature_name2: value1, value2, value3
    ...

    Parameters
    ----------
    output: str
            The LLM's output to parse
    Return
    ------
    dict[str, list[str]]
        A dictionary with the feature names as keys and their values as a list of strings.
    """
    output = output.strip().split("\n")
    feats_values = {}
    for line in output:
        try:
            line = line.strip().lstrip("- ")
            if line != "":
                feat, values = line.split(":")
                feat = feat.strip()
                values = values.strip().split(",")
                values = [value.strip() for value in values]
                feats_values[feat] = values
        except:
            print(f"Error parsing line: {line}", flush=True)
            continue
    return feats_values


def create_folds(papers: pd.DataFrame, n_folds: int, save_folder: str, verbose: int = 2) -> tuple[list, list]:
    """
    Creates n_folds from the papers DataFrame and store them in folder

    Parameters
    ----------
    papers : pd.DataFrame
        DataFrame with the papers to create the folds from. Must contain a column "id"
    n_folds : int
        Number of folds to create
    save_folder : str
        Folder to save the folds. If the folder does not exist, it will be created.
    verbose : int, default=2
        Verbosity level

    Returns
    -------
    tuple(list, list)
        Tuple with two lists: train_folds and test_folds. Each list contains the DataFrames for each fold.
        If the folds already exist in the save_folder, they will be loaded
    """
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)

    loading = False
    creating = False
    train_folds = []
    test_folds = []

    for fold, (train_index, test_index) in enumerate(kfold.split(papers)):
        train_papers = papers.iloc[train_index]
        test_papers = papers.iloc[test_index]

        train_name = f"train_fold_{fold}.csv"
        test_name = f"test_fold_{fold}.csv"
        if os.path.exists(f"{save_folder}/{train_name}") and os.path.exists(f"{save_folder}/{test_name}"):
            loading = True
            if creating:
                raise ValueError(f"Trying to load fold but previous fold was created, which could lead to inconsistent folds. Either delete previous folds or launch the code with previous folds value")
            
            train_papers = pd.read_csv(f"{save_folder}/{train_name}")
            test_papers = pd.read_csv(f"{save_folder}/{test_name}")
            train_folds.append(train_papers)
            test_folds.append(test_papers)
            
            if verbose > 0:
                print(f"Fold {fold} loaded from {save_folder}/{train_name} and {save_folder}/{test_name}")
        else:
            creating = True
            if loading:
                raise ValueError(f"Trying to create fold but previous fold was loaded, which could lead to inconsistent folds. Either delete previous folds or launch the code with loading folds value")
            
            train_folds.append(train_papers)
            test_folds.append(test_papers)
            
            train_papers.to_csv(f"{save_folder}/train_fold_{fold}.csv", index=False)
            test_papers.to_csv(f"{save_folder}/test_fold_{fold}.csv", index=False)
            if verbose > 0:
                print(f"Created fold {fold}: {len(train_papers)} train papers, {len(test_papers)} test papers")
    return train_folds, test_folds


def prepare_df(papers: pd.DataFrame,
               table_values_train: pd.DataFrame,
               table_values_test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Prepares the DataFrame for classification task.
    Add column 'decision' to the table value

    Parameters
    ----------
    papers : pd.DataFrame
        DataFrame with all the papers to classify. Must contain a column "id" and "decision"
    table_values_train : pd.DataFrame
        DataFrame with the table values for the train set. Must contain a column "id"
    table_values_test : pd.DataFrame
        DataFrame with the table values for the test set. Must contain a column "id"

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Copy of table_values_train and table_values_test with the 'decision' column added.
    """
    table_train = table_values_train.copy()
    table_test = table_values_test.copy()
    decisions_train = []
    decisions_test = []

    for _, row in table_values_train.iterrows():
        id = row["id"]
        try:
            decision = papers[papers["id"] == id]["decision"].values[0]
        except:
            print(id)
            raise ValueError(f"Paper id {id} not found in papers DataFrame")
        decisions_train.append(decision)
    table_train["decision"] = decisions_train

    for _, row in table_values_test.iterrows():
        id = row["id"]
        decision = papers[papers["id"] == id]["decision"].values[0]
        decisions_test.append(decision)
    table_test["decision"] = decisions_test
    return table_train, table_test


def prepare_df_generic(original_df, df_train, df_test, column_label_name):
    table_train = df_train.copy()
    table_test = df_test.copy()
    decisions_train = []
    decisions_test = []

    for _, row in df_train.iterrows():
        id = row["id"]
        try:
            label = original_df[original_df["id"] == id][column_label_name].values[0]
        except:
            print(id)
            raise ValueError(f"Paper id {id} not found in original DataFrame")
        decisions_train.append(label)
    table_train[column_label_name] = decisions_train

    for _, row in df_test.iterrows():
        id = row["id"]
        try:
            label = original_df[original_df["id"] == id][column_label_name].values[0]
        except:
            print(id)
            raise ValueError(f"Paper id {id} not found in original DataFrame")
        decisions_test.append(label)
    table_test[column_label_name] = decisions_test

    return table_train, table_test


def json_to_df(json_data: dict) -> pd.DataFrame:
    """
    Converts a JSON object from dictionary format to a pandas DataFrame.
    Tthe JSON object is expected to have the following structure:
    {
        id: {
            feature1: {
                review: ...,
                value: ...
            },
            ...
        },
        ...
    }

    Parameters
    ----------
    json_data : dict
        JSON object to convert to DataFrame

    Returns
    -------
    pd.DataFrame
        DataFrame with the following columns: id, feature1, feature2, ...
    """
    data = []
    for id in json_data.keys():
        row = {"id": id}
        for feat in json_data[id].keys():
            row[feat] = json_data[id][feat]["value"]
        data.append(row)
    df = pd.DataFrame(data).reset_index(drop=True)
    return df


def get_llm_predictions(filename) -> pd.DataFrame:
    """
    Retrieves the LLM predictions from a JSON file.

    Parameters
    ----------
    filename : str
        Path to the JSON file with the LLM predictions; JSON file should be structured as paper_id: {..., decision: ...}
    
    Returns
    -------
    pd.DataFrame
        A dataframe with two columns: "id" and "decision"
    """
    # load json file
    with open(filename, 'r') as f:
        raw_data = json.load(f)
    data = []
    for paper_id in raw_data.keys():
        data.append({
            "id": paper_id,
            "decision": raw_data[paper_id]["decision"]
        })
    df = pd.DataFrame(data)
    return df


def get_stats_from_scores(table_scores: pd.DataFrame,
                          papers: pd.DataFrame,
                          verbose: int = 0) -> dict:
    """
    Computes the mean of the scores given by LLM for each feature.
    Mean is computed for accepted and rejected papers separately.

    Parameters
    ----------
    table_scores : pd.DataFrame
        DataFrame with the scores given by LLM for each feature. Must contain a column "id" and the features as columns.
    papers : pd.DataFrame
        DataFrame with the papers. Must contain a column "id" and "decision".
    verbose : int, default=0
        Verbosity level. If > 0, prints the mean scores for each feature.
    
    Returns
    -------
    dict
        A dictionary with with the mean scores for each feature
        {feature_name: {"accepted": mean, "rejected": mean}}
    """
    stats = {}
    accepted_ids = set(papers[papers["decision"] == "accepted"]["id"].values)
    rejected_ids = set(papers[papers["decision"] == "rejected"]["id"].values)
    acceptance_rate = len(accepted_ids) / (len(accepted_ids) + len(rejected_ids))

    mean_accepted = 0
    mean_rejected = 0
    counter_accept = 0
    counter_reject = 0

    for feat in table_scores.keys():
        if feat != "id":
            stats[feat] = {"accepted": 0, "rejected": 0}
    
    for _, row in table_scores.iterrows():
        paper_id = row["id"]
        if paper_id in accepted_ids:
            for feat in stats.keys():
                stats[feat]["accepted"] += row[feat]
                mean_accepted += row[feat]
                counter_accept += 1
        elif paper_id in rejected_ids:
            for feat in stats.keys():
                stats[feat]["rejected"] += row[feat]
                mean_rejected += row[feat]
                counter_reject += 1
        else:
            print(f"[ERROR] paper {paper_id} not found in papers DataFrame. Should not happen", flush=True)
            continue
    for feat in stats.keys():
        stats[feat]["accepted"] /= len(accepted_ids)
        stats[feat]["accepted"] = int(ceil(stats[feat]["accepted"]))
        stats[feat]["rejected"] /= len(rejected_ids)
        stats[feat]["rejected"] = int(floor(stats[feat]["rejected"]))
        if verbose > 0:
            print(f"Feature {feat}: accepted mean = {stats[feat]['accepted']}, rejected mean = {stats[feat]['rejected']}", flush=True)
    
    mean_accepted /= counter_accept
    mean_rejected /= counter_reject

    stats["mean_accepted"] = mean_accepted
    stats["mean_rejected"] = mean_rejected
    stats["acceptance_rate"] = acceptance_rate
    return stats


def convert_str_to_list(s: str):
    """
    Convert a string representation of a list to an actual list.
    E.g. "[1, 2, 3]" -> [1, 2, 3]

    Parameters
    ----------
    s : str
        String representation of a list.

    Returns
    -------
    list
        The converted list.
    """
    s = s.strip("[]")
    values = s.split(",")
    return [int(value.strip()) for value in values if value.strip().isdigit()]



