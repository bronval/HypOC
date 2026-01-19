
import pandas as pd

from llm_handler import LLMHandler
from prompts import PROMPTS
from utils import *
from table_generation import *
from classification import *

import torch
import time
import pickle
import argparse
import os
import json



def parse_args():
    parser = argparse.ArgumentParser(description="Text to table for scientific papers classification using LLMs")

    ## general arguments
    parser.add_argument("--verbose", type=int, default=2, help="Verbosity level 0: no output, 1: limited output, 2: full output, default=2")
    parser.add_argument("--llm", type=str, default="llama3.1", help="LLM to use for the task. Must appear in file llms_info.py, default=llama3.1")
    parser.add_argument("--papers_folder", type=str, default="iclr25_papers", help="Folder with the papers to classify, default=iclr25_papers")
    parser.add_argument("--papers_csv", type=str, default="iclr25_papers.csv", help="csv file with the information about the papers, default=iclr25_papers.csv")
    parser.add_argument("--n_folds", type=int, default=3, help="Number of folds for cross-validation, default=3")
    parser.add_argument("--test_name", type=str, default="default", help="Specific name of the test being performed. Test name is added to the folder name to save results, default=default")
    parser.add_argument("--conference_name", type=str, default="ICLR 2025", help="The name of the conference where the papers were submitted. default='ICLR 2025'")

    ## Feature names extraction arguments
    parser.add_argument("--indicate_decision_feat", action="store_true", help="If set, the prompt will contain the final decision for each paper put in the prompt, default=False")
    parser.add_argument("--system_prompt_name_feat", type=str, default="system_features_extraction", help="Name of the prompt to use as system prompt for the feature names extraction, default=system_features_extraction")
    parser.add_argument("--prompt_name_feat", type=str, default="features_extraction", help="Name of the prompt to use for the feature names extraction, default=features_extraction")
    parser.add_argument("--paper_text_feat", type=str, default="abstract", help="Text from the paper to use for the feature names extraction. Can be 'abstract' or 'full', default=abstract")
    parser.add_argument("--n_comparisons_feat", type=int, default=500, help="Number of comparisons to make for the feature names extraction, default=500")
    parser.add_argument("--n_papers_per_decision_feat", type=int, default=4, help="Number of papers to compare for each decision in the feature names extraction, default=4")
    parser.add_argument("--n_selected_features_feat", type=int, default=20, help="Number of features to select in the feature names extraction, default=20")    
    parser.add_argument("--save_filename_feat", type=str, default=None, help="Path to save the feature names extraction results in JSON format. If None, the results will not be saved. If file exists, skip this step by loading the file, default=None")

    ## Feature description arguments
    parser.add_argument("--save_filename_desc", type=str, default=None, help="Path to save the feature description extraction results. If None, the results will not be saved. If the file exists, skip this step by loading the file, default=None")
    parser.add_argument("--system_prompt_name_desc", type=str, default="system_features_description", help="Name of the prompt to use as system prompt for the feature description extraction, default=system_features_description")
    parser.add_argument("--prompt_name_desc", type=str, default="features_description", help="Name of the prompt to use for the feature description extraction, default=features_description")

    ## Paper summary generation arguments
    # note: use paper_text_table as indicator to do or not summary generation
    parser.add_argument("--system_prompt_name_summary", type=str, default="system_summary_generation", help="Name of the prompt to use as system prompt for the paper summary generation, default=system_paper_summary")
    parser.add_argument("--prompt_name_summary", type=str, default="summary_generation", help="Name of the prompt to use for the paper summary generation, default=paper_summary")
    parser.add_argument("--save_filename_summary", type=str, default=None, help="Path to save the paper summary generation results in JSON format. If None, the results will not be saved. If file exists, skip this step by loading the file, default=None")

    ## Feature values extraction arguments
    parser.add_argument("--indicate_decision_values", action="store_true", help="If set, the prompt will contain the final decision for each paper put in the prompt, default=False")
    parser.add_argument("--system_prompt_name_values", type=str, default="system_values_extraction", help="Name of the prompt to use as system prompt for the feature values extraction, default=system_values_extraction")
    parser.add_argument("--prompt_name_values", type=str, default="values_extraction", help="Name of the prompt to use for the feature values extraction, default=values_extraction")
    parser.add_argument("--paper_text_values", type=str, default="abstract", help="Text from the paper to use for the feature values extraction. Can be 'abstract' or 'full', default=abstract")
    parser.add_argument("--n_comparisons_values", type=int, default=100, help="Number of comparisons to make for the feature values extraction, default=100")
    parser.add_argument("--n_papers_per_decision_values", type=int, default=4, help="Number of papers to compare for each decision in the feature values extraction, default=4")
    parser.add_argument("--n_selected_values", type=int, default=10, help="Number of values per feature to select in the feature values extraction, default=10")
    parser.add_argument("--save_filename_values", type=str, default=None, help="Path to save the feature values extraction results in JSON format. If None, the results will not be saved. If file exists, skip this step by loading the file, default=None")

    ## Table generation arguments
    parser.add_argument("--mode", type=str, default="grading", choices=["grading", "grading_once", "grading_once_train_test", "grading_twice", "grading_twice_both", "no_constraint", "constraint", "critic", "critic_reviewer_informed", "direct"], help="Method to complete the table based on the domain obtained from previous steps, default=grading")
    parser.add_argument("--paper_text_table", type=str, default="full", choices=["abstract", "full", "summary"], help="Text from the paper to use for the table generation. Can be 'abstract' or 'full', default=full")
    parser.add_argument("--hyp_rejected", action="store_true", help="If set, prompt the LLM with the hypothesis that all papers at test time were rejected. Used to force the LLM to give lower scores. Only used when mode=grading_once_train_test, default=False")
    parser.add_argument("--merge_strategy", type=str, default="mean", choices=["mean", "diff", "cosine_similarity"], help="Strategy to merge the results from the accepted and rejected papers. Only used when mode=grading_twice, default=mean")
    parser.add_argument("--reason_per_feature", action="store_true", help="If set, each feature value is generated separately with its own review. IMPORTANT: the scale of the values is between 1 and 3 in this setup.")
    parser.add_argument("--save_filename_table", type=str, default=None, help="Path to save the values for the table along with the short review for each feature in JSON format. If None, the results will not be saved, default=None")
    parser.add_argument("--text_classification", action="store_true", help="If set, perform classic text classification instead of paper review")
    parser.add_argument("--df_text_column_name", type=str, default="", help="Only for classic text classification. Name of the column in the dataframe containing the text to classify. Default=''")
    parser.add_argument("--system_prompt_generation", type=str, default="", help="Only for classic text classification. System prompt for text generation")
    parser.add_argument("--user_prompt_generation", type=str, default="", help="Only for classic text classification. User prompt for text generation")
    parser.add_argument("--labels_list", type=str, nargs='+', default=[], help="Only for classic text classification. List of possible labels for the classification. First element is for 'positive', second element is for 'negative'. Default=[]")
    parser.add_argument("--system_prompt_meta_reviewer", type=str, default="", help="Only for classic text classification. System prompt for meta reviewer generation")
    parser.add_argument("--user_prompt_meta_reviewer", type=str, default="", help="Only for classic text classification. User prompt for meta reviewer generation")
    parser.add_argument("--do_prompt_injection", action="store_true", default=False, help="If set, inject a prompt at the beginning of the paper text")
    parser.add_argument("--prompt_to_inject", type=str, default="", help="The prompt to inject at the beginning of the paper text if do_prompt_injection is set")

    ## Classification arguments
    parser.add_argument("--model_classif", type=str, nargs='+', default=["decision_tree", "linear_regression", "llm", "log_regression_threshold"], help="List of models to use for the classification of the papers. If 'decision_tree', a decision tree classifier is used. If 'llm', a LLM is used for classification, default=['decision_tree', 'linear_regression', 'llm']")
    parser.add_argument("--save_filename_classif", type=str, default=None, help="Path to save the classification results in JSON format. If None, the results will not be saved, default=None")

    args = parser.parse_args()
    return args


def main():
    
    args = parse_args()

    ## load papers, create LLM
    papers = pd.read_csv(args.papers_csv)
    if args.verbose > 0:
        print(f"[PIPELINE] -- Loaded {len(papers)} papers from {args.papers_csv}")
    
    llm = LLMHandler(args.llm)
    tab_gen = TableGenerator(llm, args.conference_name)

    result_path = f"results/{args.llm}/{args.conference_name}/{args.test_name}" if args.llm != "llama3.1" else f"results/{args.conference_name}/{args.test_name}"
    if not os.path.exists(result_path):
        os.makedirs(result_path)
    if args.verbose > 0:
        print(f"[PIPELINE] -- Results will be saved to {result_path}")

    ## create folds for cross-validation
    train_folds, test_folds = create_folds(papers, args.n_folds, f"{result_path}/folds", verbose=args.verbose)

    ## feature names extraction
    features_names = []

    if not os.path.exists(f"{result_path}/features_names"):
        os.makedirs(f"{result_path}/features_names")

    for i in range(args.n_folds):
        if args.verbose > 0:
            print(f"[PIPELINE] -- Extracting feature names for fold {i}", flush=True)

        if args.save_filename_feat is not None:
            filename = f"{result_path}/features_names/{args.save_filename_feat}_{i}.json"
        else:
            filename = None

        if filename is not None and os.path.exists(filename):
            # load json file with feature names
            with open(filename, "r") as f:
                counts = json.load(f)
                if len(counts.keys()) > args.n_selected_features_feat:
                    # make sure dict is sorted by counts
                    counts = {k: v for k, v in sorted(counts.items(), key=lambda item: item[1], reverse=True)}
                    names = {}
                    for i in range(args.n_selected_features_feat):
                        name = list(counts.keys())[i]
                        names[name] = counts[name]
                    counts = names
                elif len(counts.keys()) < args.n_selected_features_feat:
                    print(f"[PIPELINE] [WARNING] -- Not enough features extracted for fold {i}. Expected {args.n_selected_features_feat}, got {len(counts.keys())}. Using all features.")
                features_names.append(counts)
            if args.verbose > 0:
                print(f"[PIPELINE] -- Loaded feature (fold {i}) names from {filename}")
        else:
            # run feature names extraction
            train_fold_papers = train_folds[i]
            feat_names = tab_gen.features_extraction(                       # format: [feat1, feat2, ...]
                train_fold_papers,
                indicate_decision=args.indicate_decision_feat,
                system_prompt_name=args.system_prompt_name_feat,
                prompt_name=args.prompt_name_feat,
                paper_text=args.paper_text_feat,
                n_comparisons=args.n_comparisons_feat,
                n_papers_per_decision=args.n_papers_per_decision_feat,
                n_selected_features=args.n_selected_features_feat,
                save_filename=filename,                                     # format: {feature: count}
                verbose=args.verbose
            )
            features_names.append(feat_names)
    
    ## feature description
    features_descs = []

    if not os.path.exists(f"{result_path}/features_descriptions"):
        os.makedirs(f"{result_path}/features_descriptions")

    for i in range(args.n_folds):
        if args.verbose > 0:
            print(f"[PIPELINE] -- Extracting feature descriptions for fold {i}", flush=True)

        if args.save_filename_desc is not None:
            filename = f"{result_path}/features_descriptions/{args.save_filename_desc}_{i}.json"
        else:
            filename = None

        if filename is not None and os.path.exists(filename):
            # load json file with feature descriptions
            with open(filename, "r") as f:
                features_descs.append(json.load(f))
            if args.verbose > 0:
                print(f"[PIPELINE] -- Loaded feature (fold {i}) descriptions from {filename}")
        else:
            # run feature description extraction
            feat_desc = tab_gen.describe_features(                          # format: {feature: description}
                features_names=features_names[i],
                system_prompt_name=args.system_prompt_name_desc,
                prompt_name=args.prompt_name_desc,
                save_filename=filename,                                     # format: {feature: description}
                verbose=args.verbose
            )
            features_descs.append(feat_desc)
    
    ## paper summary generation
    # only do summary generation if paper_text_table is set to "summary"
    if args.paper_text_table == "summary":
        if not os.path.exists(f"{result_path}/paper_summaries"):
            os.makedirs(f"{result_path}/paper_summaries")
        summaries = []
        for i in range(args.n_folds):
            if args.verbose > 0:
                print(f"[PIPELINE] -- Generating paper summaries for fold {i}", flush=True)

            if args.save_filename_summary is not None:
                filename = f"{result_path}/paper_summaries/{args.save_filename_summary}_{i}.json"
            else:
                filename = None

            if filename is not None and os.path.exists(filename):
                # load json file with paper summaries
                with open(filename, "r") as f:
                    summaries.append(json.load(f))
                if args.verbose > 0:
                    print(f"[PIPELINE] -- Loaded paper summaries (fold {i}) from {filename}")
            else:
                summary = tab_gen.generate_paper_summary(
                    papers=papers,    # generate summary for all the papers
                    features_desc=features_descs[i],
                    folder=args.papers_folder,
                    system_prompt_name=args.system_prompt_name_summary,
                    prompt_name=args.prompt_name_summary,
                    save_filename=filename,                                 # format: {id: summary}
                    verbose=args.verbose
                )
                with open(f"{filename[:-6]}1.json", "w") as f:  # TODO: IMPORTANT: small cheat to go faster since we use all the same features
                    json.dump(summary, f, indent=4)
                with open(f"{filename[:-6]}2.json", "w") as f:
                    json.dump(summary, f, indent=4)
                summaries.append(summary)

    ## feature values extraction
    features_values = []

    if not os.path.exists(f"{result_path}/features_values"):
        os.makedirs(f"{result_path}/features_values")

    for i in range(args.n_folds):
        if args.verbose > 0:
            print(f"[PIPELINE] -- Extracting feature values for fold {i}", flush=True)

        if args.save_filename_values is not None:
            filename = f"{result_path}/features_values/{args.save_filename_values}_{i}.json"
        else:
            filename = None

        if filename is not None and os.path.exists(filename):
            # load json file with feature values
            with open(filename, "r") as f:
                features_values.append(json.load(f))
            if args.verbose > 0:
                print(f"[PIPELINE] -- Loaded feature (fold {i}) values from {filename}")
        else:
            # if args.mode == "grading":
            #     # no need to extract feature values for grading
            #     feat_values = {}
            #     for feat_name in features_descs[i].keys():
            #         feat_values[feat_name] = {
            #             "description": features_descs[i][feat_name],
            #             "values": []
            #         }
            # else:

            # run feature values extraction
            train_fold_papers = train_folds[i]
            feat_desc_fold = features_descs[i]
            feat_values = tab_gen.values_extraction(                        # format: {feature: {"description": ..., "values": [value1, value2, ...]}}  
                train_fold_papers,
                features_desc=feat_desc_fold,
                indicate_decision=args.indicate_decision_values,
                system_prompt_name=args.system_prompt_name_values,
                prompt_name=args.prompt_name_values,
                paper_text=args.paper_text_values,
                n_comparisons=args.n_comparisons_values,
                n_papers_per_decision=args.n_papers_per_decision_values,
                n_selected_values=args.n_selected_values,
                save_filename=filename,                                     # format: {feature: {"description": ..., "values": [value1, value2, ...]}} 
                verbose=args.verbose
            )
            features_values.append(feat_values)

    ## table generation (train)
    tables_values_train = []

    if not os.path.exists(f"{result_path}/table_generated_train"):
        os.makedirs(f"{result_path}/table_generated_train")

    for i in range(args.n_folds):
        if args.verbose > 0:
            print(f"[PIPELINE] -- Generating table values (train) for fold {i}", flush=True)

        if args.save_filename_table is not None:
            filename = f"{result_path}/table_generated_train/{args.save_filename_table}_train_{i}.json"
            filename_df = filename.replace(".json", ".csv")
            filename_df = filename_df[:-4] + "_critic.csv" if args.mode == "critic" else filename_df
        else:
            filename = None
            filename_df = None

        # load table values if file exists
        if filename_df is not None and os.path.exists(filename_df):
            # load csv file with table values
            tables_values_train.append(pd.read_csv(filename_df))
            if args.verbose > 0:
                print(f"[PIPELINE] -- Loaded table (fold {i}) values from {filename_df}")
        else:
            filename_df = filename_df[:-11] + ".csv" if args.mode == "critic" and filename_df is not None else filename_df
            # run table generation
            train_fold_papers = train_folds[i]
            feat_values = features_values[i]
            if args.paper_text_table == "summary":
                tab_gen.summaries = summaries[i]  # use the summaries generated earlier

            if args.text_classification:
                labels_text = {"positive": args.labels_list[0], "negative": args.labels_list[1]}
                if args.mode == "grading_twice_both":
                    table_values = tab_gen.populate_table_grading_twice_both_generic(
                        df=train_fold_papers,
                        col_text=args.df_text_column_name,
                        system_prompt=args.system_prompt_generation,
                        user_prompt=args.user_prompt_generation,
                        labels_text=labels_text,
                        table_domain=feat_values,
                        save_filename=filename,
                        save_filename_df=filename_df,
                        verbose=args.verbose
                    )
                elif args.mode == "critic":
                    table_values = tab_gen.populate_table_grading_critic_both_generic(
                        df=train_fold_papers,
                        col_text=args.df_text_column_name,
                        system_prompt_reviewer=args.system_prompt_generation,
                        user_prompt_reviewer=args.user_prompt_generation,
                        system_prompt_meta=args.system_prompt_meta_reviewer,
                        user_prompt_meta=args.user_prompt_meta_reviewer,
                        labels_text=labels_text,
                        table_domain=feat_values,
                        save_filename=filename,
                        save_filename_df=filename_df,
                        verbose=args.verbose
                    )
                elif args.mode == "direct":
                    table_values = tab_gen.populate_table_grading_direct_generic(
                        df=train_fold_papers,
                        col_text=args.df_text_column_name,
                        system_prompt=args.system_prompt_generation,
                        user_prompt=args.user_prompt_generation,
                        labels_text=labels_text,
                        table_domain=feat_values,
                        save_filename=filename,
                        save_filename_df=filename_df,
                        verbose=args.verbose
                    )
            elif args.mode == "grading":
                table_values = tab_gen.populate_table_grading(              # format: dataframe (columns: id, feat1, feat2, ...)
                    train_fold_papers,
                    table_domain=feat_values,
                    paper_text=args.paper_text_table,
                    folder=args.papers_folder,
                    save_filename=filename,                                 # format: {id: {feat1: {review:..., value:...}}}
                    save_filename_df=filename_df,
                    verbose=args.verbose
                )
            elif args.mode == "grading_once":
                table_values = tab_gen.populate_table_grading_once(         # format: dataframe (columns: id, feat1, feat2, ...)
                    train_fold_papers,
                    table_domain=feat_values,
                    paper_text=args.paper_text_table,
                    folder=args.papers_folder,
                    save_filename=filename,                                 # format: {id: {feat1: {review:..., value:...}}}
                    save_filename_df=filename_df,
                    verbose=args.verbose
                )
            elif args.mode == "grading_once_train_test" or args.mode == "grading_twice":
                if args.reason_per_feature:
                    table_values = tab_gen.populate_table_grading_once_reasoning_train(
                        train_fold_papers,
                        table_domain=feat_values,
                        paper_text=args.paper_text_table,
                        folder=args.papers_folder,
                        save_filename=filename,
                        save_filename_df=filename_df,
                        verbose=args.verbose
                    )
                else:
                    table_values = tab_gen.populate_table_grading_once_train(
                        train_fold_papers,
                        table_domain=feat_values,
                        paper_text=args.paper_text_table,
                        folder=args.papers_folder,
                        save_filename=filename,                                 # format: {id: {feat1: {review:..., value:...}}}
                        save_filename_df=filename_df,
                        verbose=args.verbose
                    )
            elif args.mode == "grading_twice_both":
                table_values = tab_gen.populate_table_grading_twice_both(
                    train_fold_papers,
                    table_domain=feat_values,
                    paper_text=args.paper_text_table,
                    folder=args.papers_folder,
                    save_filename=filename,
                    save_filename_df=filename_df,
                    do_prompt_injection=args.do_prompt_injection,
                    prompt_to_inject=args.prompt_to_inject,
                    verbose=args.verbose
                )
            
            elif args.mode == "no_constraint":
                table_values = tab_gen.populate_table_no_constraint(
                    train_fold_papers,
                    table_domain=feat_values,
                    paper_text=args.paper_text_table,
                    folder=args.papers_folder,
                    save_filename=filename,
                    save_filename_df=filename_df,
                    verbose=args.verbose
                )
            elif args.mode == "critic":
                table_values = tab_gen.populate_table_grading_critic_both(
                    train_fold_papers,
                    table_domain=feat_values,
                    paper_text=args.paper_text_table,
                    folder=args.papers_folder,
                    save_filename=filename,
                    save_filename_df=filename_df,
                    do_prompt_injection=args.do_prompt_injection,
                    prompt_to_inject=args.prompt_to_inject,
                    verbose=args.verbose
                )
            elif args.mode == "critic_reviewer_informed":
                table_values = tab_gen.populate_table_grading_critic_both(
                    train_fold_papers,
                    table_domain=feat_values,
                    paper_text=args.paper_text_table,
                    folder=args.papers_folder,
                    save_filename=filename,
                    save_filename_df=filename_df,
                    informed_reviewer=True,
                    verbose=args.verbose
                )
            elif args.mode == "direct":
                table_values = tab_gen.populate_table_grading_direct(
                    train_fold_papers,
                    table_domain=feat_values,
                    paper_text=args.paper_text_table,
                    folder=args.papers_folder,
                    save_filename=filename,
                    save_filename_df=filename_df,
                    do_prompt_injection=args.do_prompt_injection,
                    prompt_to_inject=args.prompt_to_inject,
                    verbose=args.verbose
                )
            elif args.mode == "constraint":
                ... # TODO
            else:
                raise ValueError(f"Unknown mode {args.mode} for table generation.")
            tables_values_train.append(table_values)

    ## table generation (test)
    if not os.path.exists(f"{result_path}/table_generated_test"):
        os.makedirs(f"{result_path}/table_generated_test")

    tables_values_test = []
    for i in range(args.n_folds):
        if args.verbose > 0:
            print(f"[PIPELINE] -- Generating table values (test) for fold {i}", flush=True)

        if args.save_filename_table is not None:
            filename = f"{result_path}/table_generated_test/{args.save_filename_table}_test_{i}.json"
            filename_df = filename.replace(".json", ".csv")
            filename_df = filename_df[:-4] + "_critic.csv" if args.mode == "critic" else filename_df
        else:
            filename = None
            filename_df = None

        # load table values if file exists
        if filename_df is not None and os.path.exists(filename_df):
            # load csv file with table values
            tables_values_test.append(pd.read_csv(filename_df))
            if args.verbose > 0:
                print(f"[PIPELINE] -- Loaded table (fold {i}) values from {filename_df}")
        else:
            filename_df = filename_df[:-11] + ".csv" if args.mode == "critic" and filename_df is not None else filename_df
            # run table generation
            test_fold_papers = test_folds[i]
            feat_values = features_values[i]
            if args.paper_text_table == "summary":
                tab_gen.summaries = summaries[i]

            if args.text_classification:
                labels_text = {"positive": args.labels_list[0], "negative": args.labels_list[1]}
                if args.mode == "grading_twice_both":
                    table_values = tab_gen.populate_table_grading_twice_both_generic(
                        df=test_fold_papers,
                        col_text=args.df_text_column_name,
                        system_prompt=args.system_prompt_generation,
                        user_prompt=args.user_prompt_generation,
                        labels_text=labels_text,
                        table_domain=feat_values,
                        save_filename=filename,
                        save_filename_df=filename_df,
                        verbose=args.verbose
                    )
                elif args.mode == "critic":
                    table_values = tab_gen.populate_table_grading_critic_both_generic(
                        df=test_fold_papers,
                        col_text=args.df_text_column_name,
                        system_prompt_reviewer=args.system_prompt_generation,
                        user_prompt_reviewer=args.user_prompt_generation,
                        system_prompt_meta=args.system_prompt_meta_reviewer,
                        user_prompt_meta=args.user_prompt_meta_reviewer,
                        labels_text=labels_text,
                        table_domain=feat_values,
                        save_filename=filename,
                        save_filename_df=filename_df,
                        verbose=args.verbose
                    )
                elif args.mode == "direct":
                    table_values = tab_gen.populate_table_grading_direct_generic(
                        df=test_fold_papers,
                        col_text=args.df_text_column_name,
                        system_prompt=args.system_prompt_generation,
                        user_prompt=args.user_prompt_generation,
                        labels_text=labels_text,
                        table_domain=feat_values,
                        save_filename=filename,
                        save_filename_df=filename_df,
                        verbose=args.verbose
                    )
            elif args.mode == "grading":
                table_values = tab_gen.populate_table_grading(
                    test_fold_papers,
                    table_domain=feat_values,
                    paper_text=args.paper_text_table,
                    folder=args.papers_folder,
                    save_filename=filename,
                    save_filename_df=filename_df,
                    verbose=args.verbose
                )
            elif args.mode == "grading_once":
                table_values = tab_gen.populate_table_grading_once(         # format: dataframe (columns: id, feat1, feat2, ...)
                    test_fold_papers,
                    table_domain=feat_values,
                    paper_text=args.paper_text_table,
                    folder=args.papers_folder,
                    save_filename=filename,                                 # format: {id: {feat1: {review:..., value:...}}}
                    save_filename_df=filename_df,
                    verbose=args.verbose
                )
            elif args.mode == "grading_once_train_test":
                train_stats = get_stats_from_scores(tables_values_train[i], train_folds[i], verbose=args.verbose)
                if args.reason_per_feature:
                    table_values = tab_gen.populate_table_grading_once_reasoning_test(
                        test_fold_papers,
                        table_domain=feat_values,
                        paper_text=args.paper_text_table,
                        folder=args.papers_folder,
                        save_filename=filename,
                        save_filename_df=filename_df,
                        verbose=args.verbose
                    )
                else:
                    table_values = tab_gen.populate_table_grading_once_test(
                        test_fold_papers,
                        train_stats,
                        table_domain=feat_values,
                        paper_text=args.paper_text_table,
                        folder=args.papers_folder,
                        save_filename=filename,                                 # format: {id: {feat1: {review:..., value:...}}}
                        save_filename_df=filename_df,
                        hyp_rejected=args.hyp_rejected,
                        verbose=args.verbose
                    )
            elif args.mode == "grading_twice":
                train_stats = get_stats_from_scores(tables_values_train[i], train_folds[i], verbose=args.verbose)
                if args.reason_per_feature:
                    table_values = tab_gen.populate_table_grading_twice_reasoning_test(
                        test_fold_papers,
                        train_stats=train_stats,
                        table_domain=feat_values,
                        paper_text=args.paper_text_table,
                        folder=args.papers_folder,
                        merge_strategy=args.merge_strategy,
                        save_filename=filename,
                        save_filename_df=filename_df,
                        verbose=args.verbose
                    )
                else:
                    table_values = tab_gen.populate_table_grading_twice_test(
                        test_fold_papers,
                        train_stats,
                        table_domain=feat_values,
                        paper_text=args.paper_text_table,
                        folder=args.papers_folder,
                        merge_strategy=args.merge_strategy,
                        train_table=tables_values_train[i],
                        all_papers=papers,
                        save_filename=filename,                                 # format: {id: {feat1: {review:..., value:...}}}
                        save_filename_df=filename_df,
                        verbose=args.verbose
                    )
            elif args.mode == "grading_twice_both":
                table_values = tab_gen.populate_table_grading_twice_both(
                    test_fold_papers,
                    table_domain=feat_values,
                    paper_text=args.paper_text_table,
                    folder=args.papers_folder,
                    save_filename=filename,
                    save_filename_df=filename_df,
                    do_prompt_injection=args.do_prompt_injection,
                    prompt_to_inject=args.prompt_to_inject,
                    verbose=args.verbose
                )
            elif args.mode == "no_constraint":
                table_values = tab_gen.populate_table_no_constraint(
                    test_fold_papers,
                    table_domain=feat_values,
                    paper_text=args.paper_text_table,
                    folder=args.papers_folder,
                    save_filename=filename,
                    save_filename_df=filename_df,
                    verbose=args.verbose
                )
            elif args.mode == "critic" or args.mode == "critic_reviewer_informed":
                table_values = tab_gen.populate_table_grading_critic_both(
                    test_fold_papers,
                    table_domain=feat_values,
                    paper_text=args.paper_text_table,
                    folder=args.papers_folder,
                    save_filename=filename,
                    save_filename_df=filename_df,
                    do_prompt_injection=args.do_prompt_injection,
                    prompt_to_inject=args.prompt_to_inject,
                    verbose=args.verbose
                )
            elif args.mode == "direct":
                table_values = tab_gen.populate_table_grading_direct(
                    test_fold_papers,
                    table_domain=feat_values,
                    paper_text=args.paper_text_table,
                    folder=args.papers_folder,
                    save_filename=filename,
                    save_filename_df=filename_df,
                    do_prompt_injection=args.do_prompt_injection,
                    prompt_to_inject=args.prompt_to_inject,
                    verbose=args.verbose
                )
            elif args.mode == "constraint":
                ... # TODO
            else:
                raise ValueError(f"Unknown mode {args.mode} for table generation.")
            tables_values_test.append(table_values)

    ## classification
    all_scores = {}
    models = {}

    if not os.path.exists(f"{result_path}/classification_results"):
        os.makedirs(f"{result_path}/classification_results")
    
    if not os.path.exists(f"{result_path}/models_classif"):
        os.makedirs(f"{result_path}/models_classif")

    for i in range(args.n_folds):
        if args.verbose > 0:
            print(f"[PIPELINE] -- Classifying papers for fold {i}", flush=True)

        if args.save_filename_classif is not None:
            filename = f"{result_path}/classification_results/{args.save_filename_classif}_fold_{i}.json"
        else:
            filename = None

        if filename is not None and os.path.exists(filename):
            # load josn file with classification scores
            with open(filename, "r") as f:
                scores = json.load(f)
            if args.verbose > 0:
                print(f"[PIPELINE] -- Loaded classification scores (fold {i}) from {filename}")
                print(f"[PIPELINE] -- Scores: {json.dumps(scores, indent=4)}")
                all_scores[i] = scores
        else:
            # run classification for all given models
            classif_scores = {}
            models = []
            for model_classif in args.model_classif:
                if args.verbose > 0:
                    print(f"[PIPELINE] -- Classifying papers with model {model_classif} for fold {i}", flush=True)
                
                train_table, test_table = prepare_df(papers, tables_values_train[i], tables_values_test[i])
                if args.verbose > 1:
                    print(f"[PIPELINE] -- Train table for fold {i}:\n{train_table}")
                    print(f"[PIPELINE] -- Test table for fold {i}:\n{test_table}")

                # retrieve predictions for train and test tables
                if model_classif == "llm" and args.mode != "grading_twice":
                    file_train = f"{result_path}/table_generated_train/{args.save_filename_table}_train_{i}.json"
                    file_test = f"{result_path}/table_generated_test/{args.save_filename_table}_test_{i}.json"
                    train_pred = get_llm_predictions(file_train)
                    test_pred = get_llm_predictions(file_test)
                else:
                    if model_classif not in ["decision_tree", "linear_regression", "log_regression_threshold"]:
                        print(f"[PIPELINE] [WARNING] -- Model {model_classif} is not supported. Supported models are: decision_tree, linear_regression, llm")
                        continue
                    train_pred, test_pred, model, encoder = classify_papers(train_table, test_table, model_classif, verbose=args.verbose)
                    models.append({"model_classif": model_classif, "model": model, "encoder": encoder})

                # evaluate predictions
                scores_train = evaluate_papers_predictions(train_pred, train_table)
                scores_test = evaluate_papers_predictions(test_pred, test_table)

                if args.verbose > 0:
                    print(f"[PIPELINE] -- Classification scores for model {model_classif} (fold {i}):")
                    print(f"Train scores: {json.dumps(scores_train, indent=4)}")
                    print(f"Test scores: {json.dumps(scores_test, indent=4)}")

                # save predictions
                if args.save_filename_classif is not None:
                    if not os.path.exists(f"{result_path}/classification_results/{model_classif}"):
                        os.makedirs(f"{result_path}/classification_results/{model_classif}")
                    filename_train_df = f"{result_path}/classification_results/{model_classif}/{args.save_filename_classif}_train_fold_{i}.csv"
                    filename_test_df = f"{result_path}/classification_results/{model_classif}/{args.save_filename_classif}_test_fold_{i}.csv"
                    train_pred.to_csv(filename_train_df, index=False)
                    test_pred.to_csv(filename_test_df, index=False)
                    if args.verbose > 0:
                        print(f"[PIPELINE] -- Saved train predictions ({model_classif}, fold {i}) to {filename_train_df}")
                        print(f"[PIPELINE] -- Saved test predictions ({model_classif}, fold {i}) to {filename_test_df}")

                # save scores
                classif_scores[model_classif] = {
                    "train_scores": scores_train,
                    "test_scores": scores_test
                }
            
            # compute baseline score
            train_baseline = [{"id": paper["id"], "decision": "rejected"} for _, paper in train_table.iterrows()]
            train_baseline = pd.DataFrame(train_baseline)
            pred_baseline = [{"id": paper["id"], "decision": "rejected"} for _, paper in test_table.iterrows()]
            pred_baseline = pd.DataFrame(pred_baseline)
            scores_baseline_train = evaluate_papers_predictions(train_baseline, train_table)
            scores_baseline_test = evaluate_papers_predictions(pred_baseline, test_table)
            classif_scores["baseline_rejected"] = {
                "train_scores": scores_baseline_train,
                "test_scores": scores_baseline_test
            }
            
            all_scores[i] = classif_scores
            with open(filename, "w") as f:
                json.dump(classif_scores, f, indent=4)
            if args.verbose > 0:
                print(f"[PIPELINE] -- Saved classification scores (fold {i}) to {filename}")

            with open(f"{result_path}/models_classif/models_fold_{i}.pkl", "wb") as f:
                pickle.dump(models, f)
            if args.verbose > 0:
                print(f"[PIPELINE] -- Saved models (fold {i}) to {result_path}/models_classif/models_fold_{i}.pkl")

    # compute mean scores for each model across all folds
    mean_scores = {}
    for i in range(args.n_folds):
        for model_classif in all_scores[i].keys():
            if model_classif not in mean_scores:
                mean_scores[model_classif] = {
                    "train_scores": {},
                    "test_scores": {}
                }
            for score_type in all_scores[i][model_classif]["train_scores"].keys():
                if 'distribution' not in score_type:
                    if score_type not in mean_scores[model_classif]["train_scores"]:
                        mean_scores[model_classif]["train_scores"][score_type] = 0
                        mean_scores[model_classif]["test_scores"][score_type] = 0
                    mean_scores[model_classif]["train_scores"][score_type] += (all_scores[i][model_classif]["train_scores"][score_type] / args.n_folds)
                    mean_scores[model_classif]["test_scores"][score_type] += (all_scores[i][model_classif]["test_scores"][score_type] / args.n_folds)
    if args.verbose > 0:
        print(f"[PIPELINE] -- Mean classification scores across all folds:")
        print(f"{json.dumps(mean_scores, indent=4)}")

    with open(f"{result_path}/classification_results/classif_results_averaged.json", "w") as f:
        json.dump(mean_scores, f, indent=4)
    if args.verbose > 0:
        print(f"[PIPELINE] -- Saved mean classification scores to {result_path}/classification_results/classif_results_averaged.json")

    ## print args in output for later reference
    if args.verbose > 1:
        print("\n\n\n")
        print("---"*10)
        print("Args:")
        for arg, value in vars(args).items():
            print(f"- {arg:<35s} {value}")
        print()





def run_features_extraction(papers):
    llm = LLMHandler("llama3.1")

    indicate_decision = True
    system_prompt_name = "system_features_extraction_uninformed"
    prompt_name = "features_extraction_uninformed"
    paper_text = "abstract"
    n_comparisons = 500
    n_papers_per_decision = 4
    n_selected_features = 20
    n_selected_values = 10

    tab_gen = TableGenerator(llm)

    features = tab_gen.features_extraction(
        papers,
        indicate_decision=indicate_decision,
        system_prompt_name=system_prompt_name,
        prompt_name=prompt_name,
        paper_text=paper_text,
        n_comparisons=n_comparisons,
        n_papers_per_decision=n_papers_per_decision,
        n_selected_features=n_selected_features,
        verbose=True
    )

    with open("features_extraction_uninformed.pkl", "wb") as f:
        pickle.dump(features, f)
    return features


def run_values_extraction(papers):
    with open("features_extraction.pkl", "rb") as f:
        features = pickle.load(f)

    llm = LLMHandler("llama3.1")

    indicate_decision = True
    system_prompt_name = "system_features_extraction_uninformed"
    prompt_name = "features_extraction_uninformed"
    paper_text = "abstract"
    n_comparisons = 500
    n_papers_per_decision = 4
    n_selected_features = 20
    n_selected_values = 10

    tab_gen = TableGenerator(llm)
    
    tab_gen.features_names = features

    t0_values = time.time()
    domain = tab_gen.values_extraction(
        papers,
        indicate_decision=indicate_decision,
        system_prompt_name="system_values_extraction_uninformed",
        prompt_name="values_extraction_uninformed",
        paper_text=paper_text,
        n_comparisons=100,
        n_papers_per_decision=n_papers_per_decision,
        n_selected_values=10,
        verbose=True
    )
    t_values = time.time()

    with open("values_extraction_uninformed.pkl", "wb") as f:
        pickle.dump(domain, f)
    return domain


def run_feat_values_extraction(papers):
    llm = LLMHandler("llama3.1")

    indicate_decision = True
    system_prompt_name = "system_features_extraction_uninformed"
    prompt_name = "features_extraction_uninformed"
    paper_text = "abstract"
    n_comparisons = 500
    n_papers_per_decision = 4
    n_selected_features = 20
    n_selected_values = 10

    tab_gen = TableGenerator(llm)

    feat_values = tab_gen.features_values_extraction(
        papers,
        indicate_decision=indicate_decision,
        system_prompt_name="system_features_values_extraction",
        prompt_name="features_values_extraction",
        paper_text=paper_text,
        n_comparisons=n_comparisons,
        n_papers_per_decision=n_papers_per_decision,
        n_selected_features=n_selected_features,
        n_selected_values=n_selected_values,
        verbose=True
    )

    with open("features_values_extraction.pkl", "wb") as f:
        pickle.dump(feat_values, f)
    return feat_values


def run_classification_table(papers, papers_table):
    decisions = []
    table_df = papers_table.copy()
    for _, row in papers_table.iterrows():
        id = row["id"]
        decision = papers[papers["id"] == id]["decision"].values[0]
        decisions.append(decision)
    table_df["decision"] = decisions
    table_df.drop(columns=["id"], inplace=True)

    classify_papers_all(table_df, model="decision_tree")


def run_classification_llm(papers, only_abstract=False, temp=0.0):
    llm = LLMHandler("llama3.1")

    decisions = classify_papers_llm(llm, papers, only_abstract=only_abstract, temp=temp)
    decisions.to_csv(f"iclr25_decisions_llm_abstractOnly{only_abstract}_temp{temp*10}.csv", index=False)

    reviewed_ids = set(decisions["id"].tolist())

    score = 0
    for _, row in papers.iterrows():
        true_decision = row["decision"]
        id = row["id"]
        if id in reviewed_ids:
            y = decisions[decisions["id"] == id]["decision"].values[0]
            if y == true_decision:
                score += 1
    
    score /= len(decisions)
    print(f"Classification score LLM (only_abstract={only_abstract}): {score*100:.3f}%", flush=True)
    return score, decisions
        

def run_populate_table_no_constraint(papers, only_abstract=False):
    llm = LLMHandler("llama3.1")
    tab_gen = TableGenerator(llm)
    with open("results/values_extraction/values_extraction_uninformed.pkl", "rb") as f:
        table_domain = pickle.load(f)
    table, n_fails = tab_gen.populate_table_no_constraint(papers, table_domain, only_abstract=only_abstract, verbose=2)
    print(table)

    table.to_csv("results/tables/table_no_constraint.csv", index=False)
    return table


def run_populate_table_grading(papers, only_abstract=False):
    llm = LLMHandler("llama3.1")
    tab_gen = TableGenerator(llm)
    with open("results/values_extraction/values_extraction_uninformed.pkl", "rb") as f:
        table_domain = pickle.load(f)
    table, n_fails = tab_gen.populate_table_grading(papers, table_domain, only_abstract=only_abstract, verbose=2)
    print(table)

    table.to_csv("results/tables/table_grading_json.csv", index=False)
    return table


if __name__ == "__main__":

    t0 = time.time()

    main()

    # papers = pd.read_csv("iclr25_papers.csv")
    # papers = papers[700:]

    ### features extraction ###
    # run_features_extraction()

    ### values extraction ###
    # run_values_extraction()

    ### features and values extraction ###
    # run_feat_values_extraction()

    ### classification with LLM ###
    # run_classification_llm(papers, only_abstract=True)

    ### populate table with no constraint ###
    # run_populate_table_no_constraint(papers, only_abstract=False)

    ### populate table with grading ###
    # run_populate_table_grading(papers, only_abstract=False)

    ### classify papers with table ###
    # papers_table = pd.read_csv("results/tables/table_grading_json.csv")
    # run_classification_table(papers, papers_table)


    

    ###################################################################################################################

    t_final = time.time()

    try:
        print("---"*10)
        print(f"GPU used: {torch.cuda.get_device_name()}", flush=True)
        # print(f"Memory allocated for LLM: {torch.cuda.memory_allocated() / 1024 ** 3:.3f} Gb", flush=True)
        print(f"Max memory allocated: {torch.cuda.max_memory_allocated() / 1024 ** 3:.3f} Gb", flush=True)
        print(f"Total ellapsed time: {t_final - t0:.3f} s", flush=True)
        print()
    except Exception as e:
        exit()







