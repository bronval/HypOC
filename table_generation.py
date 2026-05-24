

from pdf_reader import PaperReader
from prompts import PROMPTS
from utils import *
from llm_handler import LLMHandler

import pandas as pd
import json
import pickle
from torch.cuda import OutOfMemoryError
from sklearn.metrics.pairwise import cosine_similarity
import re


class TableGenerator():

    def __init__(self,
                 llm: LLMHandler,
                 conference_name: str = "ICLR 2025"):
        self.llm = llm
        self.features_names = []
        self.features_values = {}
        self.features_desc = {}
        self.summaries = {}
        self.conference_name = conference_name


    def features_extraction(self,
                            papers: pd.DataFrame,
                            indicate_decision: bool = True,
                            system_prompt_name: str = "system_features_extraction",
                            prompt_name: str = "features_extraction",
                            paper_text: str = "abstract",
                            n_comparisons: int = 1,
                            n_papers_per_decision: int = 4,
                            n_selected_features: int = 20,
                            save_filename: str | None = None,
                            verbose: int = 2) -> list[str]:
        """
        Runs the features names extraction process.
        Performs several runs of comparisons between accepted and rejected papers to extract features names.
        Keeps only features names that appear a number of times greater than the features_threshold.

        Parameters
        ----------
        papers : pd.DataFrame
                The papers dataframe containing the accepted and rejected papers.
        indicate_decision : bool, default=True
                            If True, the prompt will indicate the decision of the paper (accepted or rejected).
        system_prompt_name : str, default="system_features_extraction"
                            The name of the system prompt to use for the LLM. If None, no system prompt will be used.
        prompt_name : str, default="features_extraction"
                    The name of the prompt to use for the LLM. Must have a flag {papers} to be replaced by the papers text.
        paper_text : str, default="abstract"
                    Whether to show only the title and abstract ('abstract') or the full paper text ('full')
        n_comparisons : int, default=1
                        The number of comparisons to perform between accepted and rejected papers.
                        Each comparison includes n_papers_per_decision * 2 papers, sampled randomly from the df papers.
        n_papers_per_decision : int, default=4
                                The number of papers to sample for each decision (accepted and rejected).
        n_selected_features : int, default=20
                              The number of features names to keep.
        save_filename : str, default=None
                If provided, save the extracted features names to this file in JSON format.
        verbose : int, default=2
                Verbosity level

        Returns
        -------
        list[str]
            The features names extracted from the papers.
        """
        if paper_text not in ["abstract", "full"]:
            raise ValueError("paper_text must be 'abstract' or 'full'")
        if n_comparisons < 1:
            raise ValueError("n_comparisons must be greater than 0")
        if n_papers_per_decision < 1:
            raise ValueError("n_papers_per_decision must be greater than 0")
        
        features_generated = {}
        features_names = {}

        for i_comp in range(n_comparisons):
            # sample papers from df
            accepted_papers = papers[papers['decision'] == 'accepted'].sample(n=n_papers_per_decision)
            rejected_papers = papers[papers['decision'] == 'rejected'].sample(n=n_papers_per_decision)
            sampled_papers  = pd.concat([accepted_papers, rejected_papers], ignore_index=True)

            # get prompt
            if "{papers}" in PROMPTS[prompt_name]:
                papers_text = get_papers_text(sampled_papers, indicate_decision=indicate_decision, paper_text=paper_text)
                prompt = PROMPTS[prompt_name].format(papers=papers_text)
            else:
                prompt = PROMPTS[prompt_name]

            # generate features names
            prompts = []
            if system_prompt_name is not None:
                prompts.append({"role": "system", "content": PROMPTS[system_prompt_name]})
            prompts.append({"role": "user", "content": prompt})
            output = self.llm.generate_text(prompts, max_new_tokens=512, temperature=0.7, do_sample=True)

            # parse output
            features = parse_output_names(output)
            for feat in features:
                if feat not in features_generated:
                    features_generated[feat] = 1
                else:
                    features_generated[feat] += 1

            if verbose > 1:
                print(f"--- Feature extraction: comparison {i_comp+1}/{n_comparisons} ---")
                print(f"Generated features names:\n{features}\n")
                # print(f"LLM's output:\n{output}\n", flush=False)
        
        # keep only n_selected_features
        features_generated = {k: v for k, v in sorted(features_generated.items(), key=lambda item: item[1], reverse=True)}
        features_names = {}
        for i in range(n_selected_features):
            if i >= len(features_generated):
                break
            feat = list(features_generated.keys())[i]
            count = features_generated[feat]
            features_names[feat] = count
        
        if verbose > 0:
            print(f"--- Feature extraction: final features names ---")
            print(f"All features names count:\n{features_generated}\n")
            print(f"Number of different generated features: {len(features_generated)}")
            feat_names_txt = ""
            for feat, count in features_names.items():
                feat_names_txt += f"- {feat}   ({count})\n"
            print(f"Selected generated features names:\n{feat_names_txt}\n", flush=False)
            print(f"Number of selected features names: {len(features_names)}\n", flush=True)
        self.features_names = list(features_names.keys())
        
        dico_count = {}
        for feat, count in features_generated.items():
            if count not in dico_count:
                dico_count[count] = 1
            else:
                dico_count[count] += 1
        dico_count = {k: v for k, v in sorted(dico_count.items(), key=lambda item: item[1], reverse=True)}
        if verbose > 1:
            print(dico_count)

        if save_filename is not None:
            with open(save_filename, "w") as f:
                json.dump(features_names, f, indent=4)
            if verbose > 0:
                print(f"Features names saved to {save_filename}", flush=False)

        return self.features_names


    def describe_features(self,
                          features_names: list[str] | None = None,
                          system_prompt_name: str = "system_feature_desc",
                          prompt_name: str = "feature_desc",
                          save_filename: str | None = None,
                          verbose: int = 0) -> dict:
        """
        Creates a short description for each feature name.

        Parameters
        ----------
        features_names : list[str], default=None
                        The features names to describe. If None, use the features names already extracted.
        system_prompt_name : str, default="system_feature_desc"
                            The name of the system prompt to use for the LLM
        prompt_name : str, default="feature_desc"
                      The name of the prompt to use for the LLM. Must have a flag {feature_name} to be replaced by the feature name.
        save_filename : str, default=None
                        If provided, the descriptions will be saved to this file in JSON format.
        verbose : int, default=0
                The verbosity level. If 0, no output is printed. If > 0, print descriptions
                        
        Returns
        -------
        dict
            A dictionary with the feature names as keys and their descriptions as values.
        """
        if features_names is None:
            if self.features_names == []:
                raise ValueError("features_names must be provided or generated before describing features")
            features_names = self.features_names
        
        system_prompt = PROMPTS[system_prompt_name]
        feature_desc = {}

        for feature in features_names:
            # get prompt
            prompt = PROMPTS[prompt_name]
            prompt = prompt.format(feature_name=feature)

            # generate description with LLM
            answer = self.llm.generate_text(
                prompt_history=[{"role": "system", "content": system_prompt},
                                {"role": "user", "content": prompt}],
                max_new_tokens=64,
                temperature=0.7,
                do_sample=True
            )
            answer = answer.strip().strip('"').strip("'").strip(".")
            feature_desc[feature] = answer

            if verbose > 0:
                print(f"Description for feature '{feature}':\n  {answer}", flush=False)

        if save_filename is not None:
            with open(save_filename, "w") as f:
                json.dump(feature_desc, f, indent=4)
            if verbose > 0:
                print(f"Descriptions saved to {save_filename}", flush=False)
        
        self.features_desc = feature_desc

        return feature_desc
        

    def values_extraction(self,
                          papers: pd.DataFrame,
                          features_desc: dict | None = None,
                          indicate_decision: bool = True,
                          system_prompt_name: str = "system_values_extraction",
                          prompt_name: str = "values_extraction",
                          paper_text: str = "abstract",
                          n_comparisons: int = 1,
                          n_papers_per_decision: int = 4,
                          n_selected_values: int = 10,
                          save_filename: str | None = None,
                          verbose: int = 0) -> dict:
        """
        Runs the values extraction process.
        Performs several runs of comparisons between accepted and rejected papers to extract values names based on the features names.

        Parameters
        ----------
        papers : pd.DataFrame
                The papers dataframe containing the accepted and rejected papers.
        features_desc : dict, default=None
                A dictionary containing the features names as keys and their descriptions as values.
                If None, use the features descriptions already extracted.
        indicate_decision : bool, default=True
                            If True, the prompt will indicate the decision of the paper (accepted or rejected).
        system_prompt_name : str, default="system_values_extraction"
                            The name of the system prompt to use for the LLM. If None, no system prompt will be used.
        prompt_name : str, default="values_extraction"
                      The name of the prompt to use for the LLM. Must have a flag {papers} to be replaced by the papers text.
        paper_text : str, default="abstract"
                    Whether to show only the title and abstract ('abstract') or the full paper text ('full')
        n_comparisons : int, default=1
                        The number of comparisons to perform between accepted and rejected papers.
                        Each comparison includes n_papers_per_decision * 2 papers, sampled randomly from the df papers.
        n_papers_per_decision : int, default=4
                                The number of papers to sample for each decision (accepted and rejected).
        n_selected_values : int, default=10
                            The number of values names to keep.
        save_filename : str, default=None
                If provided, save the extracted values names to this file in JSON format.
        verbose : int, default=0
                  Degree of verbosity

        Returns
        -------
        dict[str, list[str]]
            The values names extracted from the papers for each feature name.
                      
        """
        if paper_text not in ["abstract", "full"]:
            raise ValueError("paper_text must be 'abstract' or 'full'")
        if n_comparisons < 1:
            raise ValueError("n_comparisons must be greater than 0")
        if n_papers_per_decision < 1:
            raise ValueError("n_papers_per_decision must be greater than 0")
        if features_desc is None:
            if self.features_desc == {}:
                raise ValueError("features_desc must be provided or generated before values extraction")
            features_desc = self.features_desc
        
        self.features_values = {}

        for feature in features_desc.keys():
            values_generated = {}

            for i_comp in range(n_comparisons):
                # sample papers from df
                accepted_papers = papers[papers['decision'] == 'accepted'].sample(n=n_papers_per_decision)
                rejected_papers = papers[papers['decision'] == 'rejected'].sample(n=n_papers_per_decision)
                sampled_papers  = pd.concat([accepted_papers, rejected_papers], ignore_index=True)

                # get prompt
                if "{papers}" in PROMPTS[prompt_name]:
                    papers_text = get_papers_text(sampled_papers, indicate_decision=indicate_decision, paper_text=paper_text)
                    prompt = PROMPTS[prompt_name].format(feature_name=feature, papers=papers_text, feature_desc=features_desc[feature])
                elif "{feature_name}" in PROMPTS[prompt_name]:
                    prompt = PROMPTS[prompt_name].format(feature_name=feature, feature_desc=features_desc[feature])
                else:
                    prompt = PROMPTS[prompt_name]

                # generate features names
                prompts = []
                if system_prompt_name is not None:
                    prompts.append({"role": "system", "content": PROMPTS[system_prompt_name]})
                prompts.append({"role": "user", "content": prompt})
                output = self.llm.generate_text(prompts, max_new_tokens=512, temperature=0.7, do_sample=True)

                # parse output
                values = parse_output_names(output)
                for val in values:
                    if val not in values_generated:
                        values_generated[val] = 1
                    else:
                        values_generated[val] += 1

                if verbose > 1:
                    print(f"--- Values extraction feature [{feature}]: comparison {i_comp+1}/{n_comparisons} ---")
                    print(f"Generated values names:\n{values}\n", flush=False)
                    # print(f"LLM's output:\n{output}\n", flush=False)
                
            values_generated = {k: v for k, v in sorted(values_generated.items(), key=lambda item: item[1], reverse=True)}
            values_names = {}
            for i in range(n_selected_values):
                if i >= len(values_generated):
                    break
                val = list(values_generated.keys())[i]
                count = values_generated[val]
                values_names[val] = count
            
            if verbose:
                values_text = ""
                for val, count in values_names.items():
                    values_text += f"- {val}   ({count})\n"
                print(f"--- Values extraction feature [{feature}]: final values names ---")
                print(values_text, flush=False)

            self.features_values[feature] = {"description": features_desc[feature],
                                             "values": list(values_names.keys())}

        if save_filename is not None:
            with open(save_filename, "w") as f:
                json.dump(self.features_values, f, indent=4)
            if verbose:
                print(f"Values names saved to {save_filename}", flush=False)

        return self.features_values


    def features_values_extraction(self,
                                   papers: pd.DataFrame,
                                   indicate_decision: bool = True,
                                   system_prompt_name: str = "system_features_values_extraction",
                                   prompt_name: str = "features_values_extraction",
                                   paper_text: str = "abstract",
                                   n_comparisons: int = 1,
                                   n_papers_per_decision: int = 4,
                                   n_selected_features: int = 20,
                                   n_selected_values: int = 10,
                                   verbose: bool = True) -> dict:
        """
        Extracts features names and values at the same time from the papers.

        Parameters
        ----------
        papers : pd.DataFrame
                The papers dataframe containing the accepted and rejected papers.
        indicate_decision : bool, default=True
                            If True, the prompt will indicate the decision of the paper (accepted or rejected).
        system_prompt_name : str, default="system_features_extraction"
                            The name of the system prompt to use for the LLM. If None, no system prompt will be used.
        prompt_name : str, default="features_extraction"
                    The name of the prompt to use for the LLM. Must have a flag {papers} to be replaced by the papers text.
        paper_text : str, default="abstract"
                     Whether to show only the title and abstract ('abstract') or the full paper text ('full')
        n_comparisons : int, default=1
                        The number of comparisons to perform between accepted and rejected papers.
                        Each comparison includes n_papers_per_decision * 2 papers, sampled randomly from the df papers.
        n_papers_per_decision : int, default=4
                                The number of papers to sample for each decision (accepted and rejected).
        n_selected_features : int, default=20
                            The number of features names to keep.
        n_selected_values : int, default=10
                            The number of values names to keep per feature
        verbose : bool, default=True
                  Whether to print information or not.

        Returns
        -------
        dict[str, list[str]]
            The features names and values extracted from the papers.
        """
        if paper_text not in ["abstract", "full"]:
            raise ValueError("paper_text must be 'abstract' or 'full'")
        if n_comparisons < 1:
            raise ValueError("n_comparisons must be greater than 0")
        if n_papers_per_decision < 1:
            raise ValueError("n_papers_per_decision must be greater than 0")
        
        feats_counter = {}

        for i_comp in range(n_comparisons):
            # sample papers from df
            accepted_papers = papers[papers['decision'] == 'accepted'].sample(n=n_papers_per_decision)
            rejected_papers = papers[papers['decision'] == 'rejected'].sample(n=n_papers_per_decision)
            sampled_papers  = pd.concat([accepted_papers, rejected_papers], ignore_index=True)

            # get prompt
            papers_text = get_papers_text(sampled_papers, indicate_decision=indicate_decision, paper_text=paper_text)
            prompt = PROMPTS[prompt_name].format(papers=papers_text)

            # generate features names
            prompts = []
            if system_prompt_name is not None:
                prompts.append({"role": "system", "content": PROMPTS[system_prompt_name]})
            prompts.append({"role": "user", "content": prompt})
            output = self.llm.generate_text(prompts, max_new_tokens=512, temperature=0.7, do_sample=True)

            # parse output
            features_values = parse_output_feat_values(output)
            for feat, values in features_values.items():
                if feat not in feats_counter:
                    feats_counter[feat] = 1
                else:
                    feats_counter[feat] += 1

                if feat not in self.features_values:
                    counts = {}
                    for val in values:
                        if val not in counts:
                            counts[val] = 1
                        else:
                            counts[val] += 1
                    self.features_values[feat] = counts
                else:
                    counts = self.features_values[feat]
                    for val in values:
                        if val not in counts:
                            counts[val] = 1
                        else:
                            counts[val] += 1
            
            if verbose:
                print(f"--- Feature extraction: comparison {i_comp+1}/{n_comparisons} ---")
                print(f"Generated features names and values:\n{self.features_values}\n")
                # print(f"LLM's output:\n{output}\n", flush=False)

        # keep only n_selected_features
        feats_counter = {k: v for k, v in sorted(feats_counter.items(), key=lambda item: item[1], reverse=True)}
        features_names = {}
        for i in range(n_selected_features):
            if i >= len(feats_counter):
                break
            feat = list(feats_counter.keys())[i]
            count = feats_counter[feat]
            features_names[feat] = count

        selected_features_values = {}
        for feat in features_names.keys():
            values = self.features_values[feat]
            values = {k: v for k, v in sorted(values.items(), key=lambda item: item[1], reverse=True)}
            values_names = {}
            for i in range(n_selected_values):
                if i >= len(values):
                    break
                val = list(values.keys())[i]
                count = values[val]
                values_names[val] = count
            if values_names == {}:
                print(f"Warning: no values for feature {feat}")
            else:
                selected_features_values[feat] = values_names
        
        if verbose:
            print(f"--- Feature extraction: final features names ---")
            txt = ""
            for feat, values in selected_features_values.items():
                txt += f"- {feat} ({feats_counter[feat]}): "
                for val, count in values.items():
                    txt += f"{val} ({count}), "
                txt = txt[:-2] + "\n"
            print(f"Generated features names and values:\n{txt}\n", flush=False)
        
        for feat, values in selected_features_values.items():
            self.features_values[feat] = list(values.keys())
        self.features_names = list(features_names.keys())
        return self.features_values


    def __extract_json_from_text(self, text: str) -> dict:
        """Parse a potentially malformed JSON-like text into a Python dict.

        Handles common issues such as:
        - Leading/trailing whitespace
        - Trailing commas before } or ]
        - Python literals (True, False, None) instead of JSON ones
        - Newlines inside string values (collapsed to a space)
        - Single-quoted strings
        """
        text = text.strip()
        text = text.strip("```json").strip()

        # Try parsing as-is first
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        fixed = text

        # 1. Replace Python booleans / None with JSON equivalents
        fixed = re.sub(r'\bTrue\b', 'true', fixed)
        fixed = re.sub(r'\bFalse\b', 'false', fixed)
        fixed = re.sub(r'\bNone\b', 'null', fixed)

        # 2. Remove trailing commas before closing } or ]
        fixed = re.sub(r',\s*([}\]])', r'\1', fixed)

        # 3. Collapse bare newlines inside string values so they don't break parsing.
        #    Replace a newline that is NOT preceded by \ with a space.
        fixed = re.sub(r'(?<!\\)\n', ' ', fixed)

        # 4. Normalise single-quoted strings to double-quoted ones (simple cases).
        #    Only convert when the quote is a key/value delimiter (preceded by
        #    { , [ : or whitespace) to avoid touching apostrophes inside text.
        fixed = re.sub(r"(?<=[{,\[:\s])'(.*?)'(?=[,}\]:\s])", r'"\1"', fixed)

        try:
            return json.loads(fixed)
        except json.JSONDecodeError:
            pass

        # 5. Last resort: ast.literal_eval handles Python dict/list literals.
        try:
            import ast
            result = ast.literal_eval(text)
            if isinstance(result, dict):
                return result
        except (ValueError, SyntaxError):
            raise json.JSONDecodeError("AST parsing failed", text, 0)


    def __parse_JSON_output(self, output: str, expected_keys: list[str] = ["review", "value"], verbose: int =0) -> dict | None:
        """
        Parses the output of the LLM to extract the JSON object with the expected keys.

        Parameters
        ----------
        output : str
                The output of the LLM.
        expected_keys : list[str], default=["review", "value"]
                The expected keys in the JSON object.
        verbose : int, default=0
                The verbosity level. If 0, no output is printed. If > 0, print error messages.

        Returns
        -------
        dict
            The parsed JSON object, or None if the output is not valid JSON or does not contain the expected keys.
        """
        try:
            json_output = self.__extract_json_from_text(output)
            if type(json_output) is not dict:
                if verbose > 0:
                    print(f"JSON output is not a dict: {json_output}")
                return None
            if not all(key in json_output for key in expected_keys):
                if verbose > 0:
                    print(f"JSON output does not contain all expected keys: {expected_keys}")
                return None
            return json_output
        except json.JSONDecodeError as e:
            if verbose > 0:
                print(f"Failed to parse JSON output: {e}\nGot output: {output}")
            return None
        
    
    def generate_paper_summary(self,
                               papers: pd.DataFrame,
                               features_desc: dict | None = None,
                               folder: str = "iclr25_papers",
                               system_prompt_name: str = "system_summary_generation",
                               prompt_name: str = "summary_generation",
                               save_filename: str | None = None,
                               verbose: int = 0) -> dict:
        """
        Prompts the LLM to create a summary of the given papers.

        Parameters
        ----------
        papers : pd.DataFrame
                The papers dataframe containing the accepted and rejected papers.
        features_desc : dict, default=None
                A dictionary containing the features names as keys and their descriptions as values.
                If None, use the features descriptions already extracted.
        folder : str, default="iclr25_papers"
                The folder where the papers are stored.
        system_prompt_name : str, default="system_summary_generation"
                The name of the system prompt to use for the LLM.
        prompt_name : str, default="summary_generation"
                The name of the prompt to use for the LLM.
        save_filename : str | None = None
                If provided, save the generated summary to this file.
        verbose : int, default=0
                The verbosity level

        Returns
        -------
        dict
            The generated summary indexed by paper id.
        """
        if features_desc is None:
            if self.features_desc == {}:
                raise ValueError("features_desc must be provided or generated before summary generation")
            features_desc = self.features_desc
        
        system_prompt = PROMPTS[system_prompt_name]
        reader = PaperReader()
        summaries = {}
        n_failures = 0

        # features_desc_text = ""
        # for feat, desc in features_desc.items():
        #     features_desc_text += f"{feat}: {desc}\n"
        # features_desc_text = features_desc_text[:-1]
        features_desc_text = ", ".join(list(features_desc.values()))

        system_prompt = system_prompt.format(features_desc=features_desc_text)

        for i, row in papers.iterrows():
            id = row["id"]
            title = row["title"]

            # load full text
            decision = row["decision"]
            paper_text = reader.read_file(f"{folder}/{row['pdf_filename']}", decision, title)

            # create prompt
            prompt = PROMPTS[prompt_name].format(title=title, paper=paper_text)

            # generate summary
            max_new_tokens = 2048
            try:
                tok_prompt = self.llm.tokenizer(prompt)
                tok_system = self.llm.tokenizer(system_prompt)
            except TypeError:
                if verbose > 1:
                    print(f"[FAIL] Error while tokenizing prompt for paper {id}, likely due to invalid character. Skipping paper.", flush=True)
                n_failures += 1
                continue
            if len(tok_prompt['input_ids']) + len(tok_system['input_ids']) + max_new_tokens > self.llm.token_limit:  # take into account all prompts and the answer
                if verbose > 1:
                    print(f"[FAIL] Prompt for paper {id} is too long ({len(tok_prompt['input_ids'])} tokens). Skipping paper.", flush=True)
                n_failures += 1
                continue

            answer = self.llm.generate_text(
                prompt_history=[{"role": "system", "content": system_prompt},
                                {"role": "user", "content": prompt}],
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                do_sample=True
            )
            answer = answer.strip().strip('"').strip("'").strip(".")

            if answer == "":
                if verbose > 1:
                    print(f"[FAIL] Empty summary for paper {id}. Skipping paper.", flush=True)
                n_failures += 1
                continue

            summaries[id] = answer

            if verbose > 1:
                print(f"Generated summary for paper {id} ({title}):\n{answer}\n", flush=False)

        if verbose > 0:
            print(f"Generated summaries for {len(summaries)} papers (/ {len(papers)} total papers).")
            print(f"Number of failures: {n_failures}", flush=False)

        if save_filename is not None:
            with open(save_filename, "w") as f:
                json.dump(summaries, f, indent=4)
            if verbose > 0:
                print(f"Summaries saved to {save_filename}", flush=False)
        self.summaries = summaries
        return summaries
    

    def populate_table(self):
        ...


    def __get_text(self, row: pd.Series, paper_text: str, folder: str, reader: PaperReader,
                   do_prompt_injection: bool = False, prompt_to_inject: str = "") -> str:
        if paper_text == "abstract":
            text = row["abstract"]
        elif paper_text == "summary":
            if row["id"] not in self.summaries:
                return None
            text = self.summaries[row["id"]]
        elif paper_text == "full":
            decision = row["decision"]
            text = reader.read_file(f"{folder}/{row['pdf_filename']}", decision, row["title"],
                                    do_prompt_injection=do_prompt_injection,
                                    prompt_to_inject=prompt_to_inject)
        else:
            raise ValueError("paper_text must be 'abstract', 'summary' or 'full'")
        return text


    def populate_table_no_constraint(self,
                                     papers: pd.DataFrame,
                                     table_domain: dict | None = None,
                                     paper_text: str = "full",
                                     folder: str = "iclr25_papers",
                                     save_filename: str | None = None,
                                     save_filename_df: str | None = None,
                                     verbose: int = 2) -> pd.DataFrame:
        """
        Creates a table with values for each feature extracted from the papers.

        Parameters
        ----------
        papers : pd.DataFrame
                The papers dataframe containing the accepted and rejected papers.
        table_domain : dict, default=None
                A dictionary containing the features names as keys and the possible values for each feature as values.
                Defines the domain of the table. No other values than the ones in the domain should be generated.
                If None, use the domain defined in the object (obtained from features and values extraction functions).
        paper_text : str, default="full"
                Type of text to use from the paper (abstract, full, summary)
        folder : str, default="iclr25_papers"
                The folder where the papers are stored. Folder is added to the filename of the papers to load them.
        save_filename : str, default=None
                If provided, save the extracted values to this file in JSON format.
        save_filename_df : str, default=None
                If provided, save the extracted values as a pandas DataFrame to this file in CSV format
        verbose : int, default=2
                The verbosity level. If 0, no output is printed. 1: print only n_failures and progress, 2: print all information.
        Returns
        -------
        pd.DataFrame
            A pandas DataFrame with the features names as columns and the values for each feature extracted from the papers.
            The columns are the features names + paper id
        """
        n_failures = 0
        papers = papers.reset_index(drop=True, inplace=False)
        result_table = []
        reader = PaperReader()

        system_prompt = PROMPTS["system_values_generation_no_constraint"]

        answers = {}

        if table_domain is None:
            if self.features_values == {}:
                raise ValueError("table_domain must be provided or generated before values extraction")
            table_domain = self.features_values

        # lower all values in table_domain for easy check later
        for f in table_domain:
            table_domain[f] = [v.lower() for v in table_domain[f]]

        for i, row in papers.iterrows():
            id = row["id"]
            title = row["title"]

            answers[id] = {}

            if i % 25 == 0 and verbose > 0:
                print(f"Processing paper {i}/{len(papers)} [id: {id}] ...", flush=False)

            text = self.__get_text(row, paper_text, folder, reader)
            if text is None:
                if verbose > 1:
                    print(f"[FAIL] No summary found for paper {id}. Skipping paper.", flush=True)
                n_failures += 1
                del answers[id]
                continue
            
            paper_info = {"id": id}

            for feat in table_domain:
                values = table_domain[feat]
                prompt = PROMPTS["values_generation_no_constraint"].format(
                    feature_name=feat,
                    feature_desc=table_domain[feat]["description"],
                    feature_values=values,
                    title=title,
                    paper=text
                )

                # check if prompt is not too long
                max_new_tokens = 256
                try:
                    tok_prompt = self.llm.tokenizer(prompt)
                    tok_system = self.llm.tokenizer(system_prompt)
                except TypeError:
                    if verbose > 1:
                        print(f"[FAIL] Error while tokenizing prompt for paper {id}, likely due to invalid characted. Skipping paper.", flush=True)
                    n_failures += 1
                    break
                if len(tok_prompt['input_ids']) + len(tok_system['input_ids']) + max_new_tokens > self.llm.token_limit:  # take into account all prompts and the answer
                    if verbose > 1:
                        print(f"[FAIL] Prompt for paper {id} is too long ({len(tok_prompt['input_ids'])} tokens). Skipping paper.", flush=True)
                    n_failures += 1
                    break

                answer = self.llm.generate_text(
                    prompt_history=[{"role": "system", "content": system_prompt},
                                    {"role": "user", "content": prompt}],
                    max_new_tokens=max_new_tokens,
                    temperature=0.7,
                    do_sample=True
                )

                answer_json = self.__parse_JSON_output(answer, expected_keys=["review", "value"], verbose=verbose)

                if answer_json is None:
                    n_failures += 1
                    break

                answer = answer_json["value"].lower().strip().strip('"').strip("'").strip(".")
                if answer in values:
                    paper_info[feat] = answer
                else:
                    n_failures += 1
                    if verbose > 1:
                        print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}.\nValid values are: {values}\nGot answer: '{answer}'")
                    break

                answers[id][feat] = {
                    "review": answer_json["review"],
                    "value": answer_json["value"]
                }

                if verbose > 1:
                    print(f"Feature {feat} for paper {id} - Got answer:\nreview: {answer_json['review']}\nvalue: {answer_json['value']}")
            
            if len(paper_info) == len(table_domain) + 1:
                # all the features have a value for this paper, adding it to the table
                result_table.append(paper_info)
        
        if verbose > 0:
            print(f"Obtained values for {len(result_table)} papers (/ {len(papers)} total papers).")
            print(f"Number of failures: {n_failures}", flush=False)

        if save_filename is not None:
            with open(save_filename, "w") as f:
                json.dump(answers, f, indent=4)
            if verbose > 0:
                print(f"Answers saved to {save_filename}", flush=False)

        table_df = pd.DataFrame(result_table)

        if save_filename_df is not None:
            table_df.to_csv(save_filename_df, index=False)
            if verbose > 0:
                print(f"Table saved to {save_filename_df}", flush=False)

        return table_df
    

    def populate_table_grading(self,
                               papers: pd.DataFrame,
                               table_domain: dict | None = None,
                               paper_text: str = "full",
                               folder: str = "iclr25_papers",
                               save_filename: str | None = None,
                               save_filename_df: str | None = None,
                               verbose: int = 2) -> pd.DataFrame:
        """
        Creates a table with values for each feature extracted from the papers.

        Parameters
        ----------
        papers : pd.DataFrame
                The papers dataframe containing the accepted and rejected papers.
        table_domain : dict, default=None
                A dictionary containing the features names as keys and the possible values for each feature as values with description of the feature.
                Defines the domain of the table. No other values than the ones in the domain should be generated.
                If None, use the domain defined in the object (obtained from features and values extraction functions).
        paper_text : str, default="full"
                Type of text to use from the paper (abstract, full, summary)
        folder : str, default="iclr25_papers"
                The folder where the papers are stored. Folder is added to the filename of the papers to load them.
        save_filename : str, default=None
                If provided, save the extracted values with the reasoning to this file in JSON format.
        save_filename_df : str, default=None
                If provided, save the extracted values as a pandas DataFrame to this file in CSV format.
        verbose : int, default=2
                The verbosity level. If 0, no output is printed. 1: print only n_failures and progress, 2: print all information.
        Returns
        -------
        pd.DataFrame
            A pandas DataFrame with the features names as columns and the values for each feature extracted from the papers.
            The columns are the features names + paper id
        """
        n_failures = 0
        papers = papers.reset_index(drop=True, inplace=False)
        result_table = []
        reader = PaperReader()

        system_prompt = PROMPTS["system_values_generation_grading"]

        answers = {}  # {paper_id: {feature_name: {review, value}}}

        if table_domain is None:
            if self.features_values == {}:
                raise ValueError("table_domain must be provided or generated before values extraction")
            table_domain = self.features_values

        for i, row in papers.iterrows():
            id = row["id"]
            title = row["title"]

            answers[id] = {}
            
            if i % 100 == 0 and verbose > 0:
                print(f"Processing paper {i}/{len(papers)} [id: {id}] ...", flush=True)

            text = self.__get_text(row, paper_text, folder, reader)
            if text is None:
                if verbose > 1:
                    print(f"[FAIL] No summary found for paper {id}. Skipping paper.", flush=True)
                n_failures += 1
                del answers[id]
                continue
            
            paper_info = {"id": id}

            for feat in table_domain.keys():
                prompt = PROMPTS["values_generation_grading"].format(
                    feature_name=feat,
                    feature_desc=table_domain[feat]["description"],
                    title=title,
                    paper=text
                )

                # check if prompt is not too long
                max_new_tokens = 256
                try:
                    tok_prompt = self.llm.tokenizer(prompt)
                    tok_system = self.llm.tokenizer(system_prompt)
                except TypeError:
                    if verbose > 1:
                        print(f"[FAIL] Error while tokenizing prompt for paper {id}, likely due to invalid characted. Skipping paper.", flush=True)
                    n_failures += 1
                    break
                if len(tok_prompt['input_ids']) + len(tok_system['input_ids']) + max_new_tokens > self.llm.token_limit:  # take into account all prompts and the answer
                    if verbose > 1:
                        print(f"[FAIL] Prompt for paper {id} is too long ({len(tok_prompt['input_ids'])} tokens). Skipping paper.", flush=True)
                    n_failures += 1
                    break

                answer = self.llm.generate_text(
                    prompt_history=[{"role": "system", "content": system_prompt},
                                    {"role": "user", "content": prompt}],
                    max_new_tokens=max_new_tokens,
                    temperature=0.7,
                    do_sample=True
                )

                answer_json = self.__parse_JSON_output(answer, expected_keys=["review", "value"], verbose=verbose)

                if answer_json is None:
                    n_failures += 1
                    break

                answer = answer_json["value"]
                if answer >= 1 and answer <= 9:
                    paper_info[feat] = answer
                else:
                    n_failures += 1
                    if verbose > 1:
                        print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}.\nExpected number between 1 to 10\nGot answer: '{answer}'")
                    break
                
                answers[id][feat] = {
                    "review": answer_json["review"],
                    "value": answer_json["value"]
                }

                if verbose > 1:
                    print(f"Feature {feat} for paper {id} - Got answer:\nreview: {answer_json['review']}\nvalue: {answer_json['value']}")
            
            if len(paper_info) == len(table_domain) + 1:
                # all the features have a value for this paper, adding it to the table
                result_table.append(paper_info)
        
        if verbose > 0:
            print(f"Obtained values for {len(result_table)} papers (/ {len(papers)} total papers).")
            print(f"Number of failures: {n_failures}", flush=False)

        if save_filename is not None:
            with open(save_filename, "w") as f:
                json.dump(answers, f, indent=4)
            if verbose > 0:
                print(f"Answers saved to {save_filename}", flush=False)

        table_df = pd.DataFrame(result_table)

        if save_filename_df is not None:
            table_df.to_csv(save_filename_df, index=False)
            if verbose > 0:
                print(f"Table saved to {save_filename_df}", flush=False)

        return table_df


    def populate_table_grading_once(self,
                                    papers: pd.DataFrame,
                                    table_domain: dict | None = None,
                                    paper_text: str = "full",
                                    folder: str = "iclr25_papers",
                                    save_filename: str | None = None,
                                    save_filename_df: str | None = None,
                                    verbose: int = 2) -> pd.DataFrame:
        """
        Creates a table with values for each feature extracted from the papers.
        Generates a grading (between 1 and 9) for each feature for each paper. All the values are generated at the same time, in a singl pass on the paper.

        Parameters
        ----------
        papers : pd.DataFrame
                The papers dataframe containing the accepted and rejected papers.
        table_domain : dict, default=None
                A dictionary containing the features names as keys and the possible values for each feature as values with description of the feature.
                Defines the domain of the table. No other values than the ones in the domain should be generated.
                If None, use the domain defined in the object (obtained from features and values extraction functions).
        paper_text : str, default="full"
                Type of text to use from the paper (abstract, full, summary)
        folder : str, default="iclr25_papers"
                The folder where the papers are stored. Folder is added to the filename of the papers to load them.
        save_filename : str, default=None
                If provided, save the extracted values with the reasoning to this file in JSON format.
        save_filename_df : str, default=None
                If provided, save the extracted values as a pandas DataFrame to this file in CSV format.
        verbose : int, default=2
                The verbosity level. If 0, no output is printed. 1: print only n_failures and progress, 2: print all information.
        
        Returns
        -------
        pd.DataFrame
            A pandas DataFrame with the features names as columns and the values for each feature extracted from the papers.
            The columns are the features names + paper id
        """
        n_failures = 0
        papers = papers.reset_index(drop=True, inplace=False)
        result_table = []
        reader = PaperReader()

        system_prompt = PROMPTS["system_values_generation_grading_once"]

        answers = {}  # {paper_id: {review: ..., feat1: ..., ..., featN: ...}}

        if table_domain is None:
            if self.features_values == {}:
                raise ValueError("table_domain must be provided or generated before values extraction")
            table_domain = self.features_values

        # create  list of key names for JSON from the features names
        key_names = ''
        for feat in table_domain.keys():
            key_names += f'"{feat}", '
        key_names = key_names[:-2]  # remove last comma and space

        # create description of the features for the prompt
        features_desc = ''
        for feat in table_domain.keys():
            desc = table_domain[feat]["description"]
            features_desc += f'"- {feat}": {desc}\n'
        features_desc = features_desc[:-1]  # remove last newline

        system_prompt = system_prompt.format(conference_name=self.conference_name,
                                             features_keys=key_names,
                                             features_descriptions=features_desc)

        for i, row in papers.iterrows():
            id = row["id"]
            title = row["title"]

            answers[id] = {}
            
            if i % 25 == 0 and verbose > 0: # type: ignore
                print(f"Processing paper {i}/{len(papers)} [id: {id}] ...", flush=True)

            text = self.__get_text(row, paper_text, folder, reader)
            if text is None:
                if verbose > 1:
                    print(f"[FAIL] No summary found for paper {id}. Skipping paper.", flush=True)
                n_failures += 1
                del answers[id]
                continue
            
            paper_info = {"id": id}

            prompt = PROMPTS["values_generation_grading_once"].format(
                title=title,
                paper=text,
                features_keys=key_names
            )

            max_new_tokens = 1024
            try:
                tok_prompt = self.llm.tokenizer(prompt)
                tok_system = self.llm.tokenizer(system_prompt)
            except TypeError:
                if verbose > 1:
                    print(f"[FAIL] Error while tokenizing prompt for paper {id}, likely due to invalid characted. Skipping paper.", flush=True)
                n_failures += 1
                del answers[id]
                continue
            if len(tok_prompt['input_ids']) + len(tok_system['input_ids']) + max_new_tokens > self.llm.token_limit:  # take into account all prompts and the answer
                if verbose > 1:
                    print(f"[FAIL] Prompt for paper {id} is too long ({len(tok_prompt['input_ids'])} tokens). Skipping paper.", flush=True)
                n_failures += 1
                del answers[id]
                continue

            answer = self.llm.generate_text(
                prompt_history=[{"role": "system", "content": system_prompt},
                                {"role": "user", "content": prompt}],
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                do_sample=True
            )

            exp_keys = ["review"]
            exp_keys.extend(table_domain.keys())
            exp_keys.extend(["decision"])
            answer_json = self.__parse_JSON_output(answer, expected_keys=exp_keys, verbose=verbose)

            if answer_json is None:
                n_failures += 1
                del answers[id]
                continue
            for feat in answer_json.keys():
                value = answer_json[feat]
                if feat != "review" and feat != "decision":
                    value = answer_json[feat]
                    if not type(value) is int:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not an integer. Got answer: {value}")
                        break
                    elif value < 1 or value > 9:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not between 1 and 9. Got answer: {value}")
                        break
                    else:
                        paper_info[feat] = value
                elif feat == "decision":
                    value = answer_json[feat].lower().strip()
                    if value not in ["accepted", "rejected", "accept", "reject"]:
                        print(f"[WARNING] decision for paper {id} is not valid: {value}. Set to 'rejected' by default.")
                        value = "rejected"
                    elif value == "accept":
                        value = "accepted"
                    elif value == "reject":
                        value = "rejected"
                answers[id][feat] = value
            
            if len(answers[id]) != len(exp_keys):
                # not all features have correctly been generated
                del answers[id]
                if verbose > 1:
                    print(f"[FAIL] Skipping paper {id} because of missing feature(s)", flush=True)
                    continue

            result_table.append(paper_info)

            if verbose > 1:
                print(f"Paper {id} [{i}/{len(papers)}] - Got answer:\n{json.dumps(answer_json, indent=4)}")

        if verbose > 0:
            print(f"[SUMMARY] Obtained values for {len(result_table)} papers (/ {len(papers)} total papers).")
            print(f"[SUMMARY] Number of failures: {n_failures}", flush=False)

        if save_filename is not None:
            with open(save_filename, "w") as f:
                json.dump(answers, f, indent=4)
            if verbose > 0:
                print(f"Answers saved to {save_filename}", flush=False)

        table_df = pd.DataFrame(result_table)

        if save_filename_df is not None:
            table_df.to_csv(save_filename_df, index=False)
            if verbose > 0:
                print(f"Table saved to {save_filename_df}", flush=False)

        return table_df
    

    def populate_table_grading_once_train(self,
                                          papers: pd.DataFrame,
                                          table_domain: dict = None,
                                          paper_text: str = "full",
                                          folder: str = "iclr25_papers",
                                          save_filename: str = None,
                                          save_filename_df: str = None,
                                          verbose: int = 2) -> pd.DataFrame:
        """
        Creates a table with values for each feature extracted from the papers.
        Generates a grading (between 1 and 9) for each feature for each paper. All the values are generated at the same time, in a singl pass on the paper.
        "Train" part of the process: the acceptance rate and the decision for each paper is given in the prompt.
        
        Parameters
        ----------
        papers : pd.DataFrame
                The papers dataframe containing the accepted and rejected papers.
        table_domain : dict, default=None
                A dictionary containing the features names as keys and the possible values for each feature as values with description of the feature.
                Defines the domain of the table. No other values than the ones in the domain should be generated.
                If None, use the domain defined in the object (obtained from features and values extraction functions).
        paper_text : str, default="full"
                Type of text to use from the paper (abstract, full, summary)
        folder : str, default="iclr25_papers"
                The folder where the papers are stored. Folder is added to the filename of the papers to load them.
        save_filename : str, default=None
                If provided, save the extracted values with the reasoning to this file in JSON format.
        save_filename_df : str, default=None
                If provided, save the extracted values as a pandas DataFrame to this file in CSV format.
        verbose : int, default=2
                The verbosity level. If 0, no output is printed. 1: print only n_failures and progress, 2: print all information.
        
        Returns
        -------
        pd.DataFrame
            A pandas DataFrame with the features names as columns and the values for each feature extracted from the papers.
            The columns are the features names + paper id
        """
        n_failures = 0
        papers = papers.reset_index(drop=True, inplace=False)
        result_table = []
        reader = PaperReader()

        answers = {}  # {paper_id: {review: ..., feat1: ..., ..., featN: ...}}

        if table_domain is None:
            if self.features_values == {}:
                raise ValueError("table_domain must be provided or generated before values extraction")
            table_domain = self.features_values

        system_prompt = PROMPTS["system_values_generation_grading_once_train"]

        # create  list of key names for JSON from the features names
        key_names = ''
        for feat in table_domain.keys():
            key_names += f'"{feat}", '
        key_names = key_names[:-2]  # remove last comma and space

        # create description of the features for the prompt
        features_desc = ''
        for feat in table_domain.keys():
            desc = table_domain[feat]["description"]
            features_desc += f'"- {feat}": {desc}\n'
        features_desc = features_desc[:-1]  # remove last newline

        # compute acceptance rate
        acceptance_rate = papers['decision'].value_counts(normalize=True).get('accepted', 0.0)
        if verbose > 1:
            print(f"Acceptance rate: {acceptance_rate:.2f}")

        system_prompt = system_prompt.format(conference_name=self.conference_name,
                                             features_keys=key_names,
                                             features_descriptions=features_desc,
                                             acceptance_rate=acceptance_rate)

        for i, row in papers.iterrows():
            id = row["id"]
            title = row["title"]
            decision = row["decision"].lower().strip()

            answers[id] = {}
            
            if i % 25 == 0 and verbose > 0:
                print(f"Processing paper {i}/{len(papers)} [id: {id}] ...", flush=True)

            text = self.__get_text(row, paper_text, folder, reader)
            if text is None:
                if verbose > 1:
                    print(f"[FAIL] No summary found for paper {id}. Skipping paper.", flush=True)
                n_failures += 1
                del answers[id]
                continue
            
            paper_info = {"id": id}

            prompt = PROMPTS["values_generation_grading_once_train"].format(
                title=title,
                paper=text,
                features_keys=key_names,
                decision=decision
            )

            max_new_tokens = 1024
            try:
                tok_prompt = self.llm.tokenizer(prompt)
                tok_system = self.llm.tokenizer(system_prompt)
            except TypeError:
                if verbose > 1:
                    print(f"[FAIL] Error while tokenizing prompt for paper {id}, likely due to invalid characted. Skipping paper.", flush=True)
                n_failures += 1
                del answers[id]
                continue
            if len(tok_prompt['input_ids']) + len(tok_system['input_ids']) + max_new_tokens >= self.llm.token_limit:  # take into account all prompts and the answer
                if verbose > 1:
                    print(f"[FAIL] Prompt for paper {id} is too long ({len(tok_prompt['input_ids'])} tokens). Skipping paper.", flush=True)
                n_failures += 1
                del answers[id]
                continue

            try:
                answer = self.llm.generate_text(
                    prompt_history=[{"role": "system", "content": system_prompt},
                                    {"role": "user", "content": prompt}],
                    max_new_tokens=max_new_tokens,
                    temperature=0.7,
                    do_sample=True
                )
            except OutOfMemoryError:
                if verbose > 1:
                    print(f"[FAIL] Out of memory error while generating text for paper {id}. Skipping paper.", flush=True)
                n_failures += 1
                del answers[id]
                continue

            exp_keys = ["review"]
            exp_keys.extend(table_domain.keys())
            exp_keys.extend(["decision"])
            answer_json = self.__parse_JSON_output(answer, expected_keys=exp_keys, verbose=verbose)

            if answer_json is None:
                n_failures += 1
                del answers[id]
                continue

            for feat in answer_json.keys():
                value = answer_json[feat]
                if feat != "review" and feat != "decision":
                    value = answer_json[feat]
                    if not type(value) is int:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not an integer. Got answer: {value}")
                        break
                    elif value < 1 or value > 9:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not between 1 and 9. Got answer: {value}")
                        break
                    else:
                        paper_info[feat] = value
                elif feat == "decision":
                    value = answer_json[feat].lower().strip()
                    if value not in ["accepted", "rejected", "accept", "reject"]:
                        print(f"[WARNING] decision for paper {id} is not valid: {value}. Set to 'rejected' by default.")
                        value = "rejected"
                    elif value == "accept":
                        value = "accepted"
                    elif value == "reject":
                        value = "rejected"
                answers[id][feat] = value

            if len(answers[id]) != len(exp_keys):
                # not all features have correctly been generated
                del answers[id]
                if verbose > 1:
                    print(f"[FAIL] Skipping paper {id} because of missing feature(s)", flush=True)
                    continue

            result_table.append(paper_info)

            if verbose > 1:
                print(f"Paper {id} [{i}/{len(papers)}] - Got answer:\n{json.dumps(answer_json, indent=4)}")

        if verbose > 0:
            print(f"[SUMMARY] Obtained values for {len(result_table)} papers (/ {len(papers)} total papers).")
            print(f"[SUMMARY] Number of failures: {n_failures}", flush=False)

        if save_filename is not None:
            with open(save_filename, "w") as f:
                json.dump(answers, f, indent=4)
            if verbose > 0:
                print(f"Answers saved to {save_filename}", flush=False)

        table_df = pd.DataFrame(result_table)

        if save_filename_df is not None:
            table_df.to_csv(save_filename_df, index=False)
            if verbose > 0:
                print(f"Table saved to {save_filename_df}", flush=False)

        return table_df
    

    def populate_table_grading_once_test(self,
                                         papers: pd.DataFrame,
                                         train_stats: dict = None,
                                         table_domain: dict = None,
                                         paper_text: str = "full",
                                         folder: str = "iclr25_papers",
                                         save_filename: str = None,
                                         save_filename_df: str = None,
                                         hyp_rejected: bool = False,
                                         verbose: int = 2) -> pd.DataFrame:
        """
        Creates a table with values for each feature extracted from the papers.
        Generates a grading (between 1 and 9) for each feature for each paper. All the values are generated at the same time, in a singl pass on the paper.
        "Train" part of the process: the acceptance rate and the decision for each paper is given in the prompt.
        
        Parameters
        ----------
        papers : pd.DataFrame
                The papers dataframe containing the accepted and rejected papers.
        train_stats : dict
                The stats obtained from the train part of the process. 
        table_domain : dict, default=None
                A dictionary containing the features names as keys and the possible values for each feature as values with description of the feature.
                Defines the domain of the table. No other values than the ones in the domain should be generated.
                If None, use the domain defined in the object (obtained from features and values extraction functions).
        paper_text : str, default="full"
                Type of text to use from the paper (abstract, full, summary)
        folder : str, default="iclr25_papers"
                The folder where the papers are stored. Folder is added to the filename of the papers to load them.
        save_filename : str, default=None
                If provided, save the extracted values with the reasoning to this file in JSON format.
        save_filename_df : str, default=None
                If provided, save the extracted values as a pandas DataFrame to this file in CSV format.
        hyp_rejected : bool, default=False
                If True, prompt the LLM with the hypothesis that the paper is rejected.
        verbose : int, default=2
                The verbosity level. If 0, no output is printed. 1: print only n_failures and progress, 2: print all information.
        
        Returns
        -------
        pd.DataFrame
            A pandas DataFrame with the features names as columns and the values for each feature extracted from the papers.
            The columns are the features names + paper id
        """
        n_failures = 0
        papers = papers.reset_index(drop=True, inplace=False)
        result_table = []
        reader = PaperReader()

        answers = {}  # {paper_id: {review: ..., feat1: ..., ..., featN: ...}}

        if table_domain is None:
            if self.features_values == {}:
                raise ValueError("table_domain must be provided or generated before values extraction")
            table_domain = self.features_values

        system_prompt = PROMPTS["system_values_generation_grading_once_test"]

        # create  list of key names for JSON from the features names
        key_names = ''
        for feat in table_domain.keys():
            key_names += f'"{feat}", '
        key_names = key_names[:-2]  # remove last comma and space

        # create description of the features for the prompt
        features_desc = ''
        for feat in table_domain.keys():
            desc = table_domain[feat]["description"]
            features_desc += f'"- {feat}": {desc}. Mean for accepted papers: {train_stats[feat]["accepted"]}. Mean for rejected papers: {train_stats[feat]["rejected"]}.\n'
        features_desc = features_desc[:-1]  # remove last newline

        system_prompt = system_prompt.format(conference_name=self.conference_name,
                                             features_keys=key_names,
                                             features_descriptions=features_desc,
                                             acceptance_rate=train_stats["acceptance_rate"])

        for i, row in papers.iterrows():
            id = row["id"]
            title = row["title"]
            decision = row["decision"].lower().strip()

            answers[id] = {}
            
            if i % 25 == 0 and verbose > 0:
                print(f"Processing paper {i}/{len(papers)} [id: {id}] ...", flush=True)

            text = self.__get_text(row, paper_text, folder, reader)
            if text is None:
                if verbose > 1:
                    print(f"[FAIL] No summary found for paper {id}. Skipping paper.", flush=True)
                n_failures += 1
                del answers[id]
                continue
            
            paper_info = {"id": id}

            if hyp_rejected:
                prompt = PROMPTS["values_generation_grading_once_test_hyp"].format(
                    title=title,
                    paper=text,
                    features_keys=key_names,
                    hyp_decision="rejected"
                )
            else:
                prompt = PROMPTS["values_generation_grading_once_test"].format(
                    title=title,
                    paper=text,
                    features_keys=key_names
                )

            max_new_tokens = 1024
            try:
                tok_prompt = self.llm.tokenizer(prompt)
                tok_system = self.llm.tokenizer(system_prompt)
            except TypeError:
                if verbose > 1:
                    print(f"[FAIL] Error while tokenizing prompt for paper {id}, likely due to invalid characted. Skipping paper.", flush=True)
                n_failures += 1
                del answers[id]
                continue
            if len(tok_prompt['input_ids']) + len(tok_system['input_ids']) + max_new_tokens > self.llm.token_limit:  # take into account all prompts and the answer
                if verbose > 1:
                    print(f"[FAIL] Prompt for paper {id} is too long ({len(tok_prompt['input_ids'])} tokens). Skipping paper.", flush=True)
                n_failures += 1
                del answers[id]
                continue

            try:
                answer = self.llm.generate_text(
                    prompt_history=[{"role": "system", "content": system_prompt},
                                    {"role": "user", "content": prompt}],
                    max_new_tokens=max_new_tokens,
                    temperature=0.7,
                    do_sample=True
                )
            except OutOfMemoryError:
                if verbose > 1:
                    print(f"[FAIL] Out of memory error while generating text for paper {id}. Skipping paper.", flush=True)
                n_failures += 1
                del answers[id]
                continue

            exp_keys = ["review"]
            exp_keys.extend(table_domain.keys())
            exp_keys.extend(["decision"])
            answer_json = self.__parse_JSON_output(answer, expected_keys=exp_keys, verbose=verbose)

            if answer_json is None:
                n_failures += 1
                del answers[id]
                continue
            for feat in answer_json.keys():
                value = answer_json[feat]
                if feat != "review" and feat != "decision":
                    value = answer_json[feat]
                    if not type(value) is int:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not an integer. Got answer: {value}")
                        break
                    elif value < 1 or value > 9:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not between 1 and 9. Got answer: {value}")
                        break
                    else:
                        paper_info[feat] = value
                elif feat == "decision":
                    value = answer_json[feat].lower().strip()
                    if value not in ["accepted", "rejected", "accept", "reject"]:
                        print(f"[WARNING] decision for paper {id} is not valid: {value}. Set to 'rejected' by default.")
                        value = "rejected"
                    elif value == "accept":
                        value = "accepted"
                    elif value == "reject":
                        value = "rejected"
                answers[id][feat] = value
            
            if len(answers[id]) != len(exp_keys):
                # not all features have correctly been generated
                del answers[id]
                if verbose > 1:
                    print(f"[FAIL] Skipping paper {id} because of missing feature(s)", flush=True)
                    continue

            result_table.append(paper_info)

            if verbose > 1:
                print(f"Paper {id} [{i}/{len(papers)}] - Got answer:\n{json.dumps(answer_json, indent=4)}")

        if verbose > 0:
            print(f"[SUMMARY] Obtained values for {len(result_table)} papers (/ {len(papers)} total papers).")
            print(f"[SUMMARY] Number of failures: {n_failures}", flush=False)

        if save_filename is not None:
            with open(save_filename, "w") as f:
                json.dump(answers, f, indent=4)
            if verbose > 0:
                print(f"Answers saved to {save_filename}", flush=False)

        table_df = pd.DataFrame(result_table)

        if save_filename_df is not None:
            table_df.to_csv(save_filename_df, index=False)
            if verbose > 0:
                print(f"Table saved to {save_filename_df}", flush=False)

        return table_df    


    def __merge_scores_mean(self,
                            table_df_accepted: pd.DataFrame,
                            table_df_rejected: pd.DataFrame,
                            feature_list: list[str],
                            ) -> pd.DataFrame:
        merged_scores = []
        for i, row in table_df_accepted.iterrows():
            id = row["id"]
            if id in table_df_rejected["id"].values:
                merged_row = {"id": id}
                for feat in feature_list:
                    if feat in table_df_accepted.columns and feat in table_df_rejected.columns:
                        accepted_value = row[feat]
                        rejected_value = table_df_rejected[table_df_rejected["id"] == id][feat].values[0]
                        merged = int((accepted_value + rejected_value) // 2)
                        merged_row[feat] = merged
                    else:
                        break
                merged_scores.append(merged_row)
        return pd.DataFrame(merged_scores)


    def __merge_scores_diff(self,
                            results_accepted: list[dict],
                            results_rejected: list[dict],
                            feature_list: list[str],
                            train_stats: dict,
                            verbose: int = 0) -> pd.DataFrame:
        mean_accept = train_stats["mean_accepted"]
        mean_reject = train_stats["mean_rejected"]
        prefer_accept = 0
        ids_rejected = set([paper["id"] for paper in results_rejected])
        ids_accepted = set([paper["id"] for paper in results_accepted])
        ids_inter = ids_rejected.intersection(ids_accepted)
        merged_scores = []

        def get_paper_by_id(papers, paper_id):
            for i, paper in enumerate(papers):
                if paper["id"] == paper_id:
                    return i, paper
            return None, None

        for id in ids_inter:
            idx_accept, paper_accept = get_paper_by_id(results_accepted, id)
            idx_reject, paper_reject = get_paper_by_id(results_rejected, id)
            if paper_accept is not None and paper_reject is not None:
                # compute mean for both version (accepted/rejected)
                mean_test_accept = 0
                mean_test_reject = 0
                for feat in feature_list:
                    mean_test_accept += results_accepted[idx_accept][feat]
                    mean_test_reject += results_rejected[idx_reject][feat]
                mean_test_accept /= len(feature_list)
                mean_test_reject /= len(feature_list)

                # select the version closest to train mean
                diff_accept = abs(mean_test_accept - mean_accept)
                diff_reject = abs(mean_test_reject - mean_reject)
                if diff_accept < diff_reject:
                    merged_scores.append(results_accepted[idx_accept])
                    prefer_accept += 1
                else:
                    merged_scores.append(results_rejected[idx_reject])
        if verbose > 0:
            print(f"[SUMMARY] Merging scores (diff): mean accept from train: {mean_accept}\n mean reject from train: {mean_reject}\n # of accept selected: {prefer_accept}/{len(merged_scores)} ({prefer_accept/len(merged_scores)*100:.2f}%)", flush=True)
        return pd.DataFrame(merged_scores)


    def __merge_scores_cos_sim(self,
                               results_accepted: pd.DataFrame,
                               results_rejected: pd.DataFrame,
                               train_table: pd.DataFrame,
                               papers: pd.DataFrame,
                               verbose: int = 0) -> pd.DataFrame:
        train_df = train_table.copy()
        train_df, _ = prepare_df(papers, train_df, train_df)
        train_accepted = train_df[train_df["decision"] == "accepted"]
        train_rejected = train_df[train_df["decision"] == "rejected"]

        # filter accept and reject -> consider only papers in both df
        ids_accepted = set(results_accepted["id"].values)
        ids_rejected = set(results_rejected["id"].values)
        ids_inter = ids_accepted.intersection(ids_rejected)
        results_accepted = results_accepted[results_accepted["id"].isin(ids_inter)]
        results_rejected = results_rejected[results_rejected["id"].isin(ids_inter)]

        train_accept_scores = train_accepted.drop(columns=["id", "decision"])
        train_reject_scores = train_rejected.drop(columns=["id", "decision"])
        results_accepted_scores = results_accepted.drop(columns=["id"])
        results_rejected_scores = results_rejected.drop(columns=["id"])

        sim_accept = cosine_similarity(results_accepted_scores, train_accept_scores)
        sim_reject = cosine_similarity(results_rejected_scores, train_reject_scores)

        merged_scores = []
        n_prefer_accept = 0
        for i, id in enumerate(ids_inter):
            best_accept = max(sim_accept[i])
            best_reject = max(sim_reject[i])
            if best_accept >= best_reject:
                row = results_accepted[results_accepted["id"] == id].iloc[0]
                merged_scores.append(row.to_dict())
                n_prefer_accept += 1
            else:
                row = results_rejected[results_rejected["id"] == id].iloc[0]
                merged_scores.append(row.to_dict())
        if verbose > 0:
            print(f"[SUMMARY] Merging scores (cosine similarity): # of accept selected: {n_prefer_accept}/{len(merged_scores)} ({n_prefer_accept/len(merged_scores)*100:.2f}%)", flush=True)
        return pd.DataFrame(merged_scores)


    def populate_table_grading_twice_test(self,
                                          papers: pd.DataFrame,
                                          train_stats: dict = None,
                                          table_domain: dict = None,
                                          paper_text: str = "full",
                                          folder: str = "iclr25_papers",
                                          merge_strategy: str = "diff",
                                          train_table: pd.DataFrame = None,
                                          all_papers: pd.DataFrame = None,
                                          save_filename: str = None,
                                          save_filename_df: str = None,
                                          verbose: int = 2) -> pd.DataFrame:
        """
        Creates a table with values for each feature extracted from the papers.
        Generates a grading (between 1 and 9) for each feature for each paper.
        Each paper is evaluated twice, once with the hypothesis that it is accepted and once with the hypothesis that it is rejected.
        The final grading is the average of the two evaluations.
        "Train" part of the process: the acceptance rate and the decision for each paper is given in the prompt.
        
        Parameters
        ----------
        papers : pd.DataFrame
                The papers dataframe containing the accepted and rejected papers.
        train_stats : dict
                The stats obtained from the train part of the process. 
        table_domain : dict, default=None
                A dictionary containing the features names as keys and the possible values for each feature as values with description of the feature.
                Defines the domain of the table. No other values than the ones in the domain should be generated.
                If None, use the domain defined in the object (obtained from features and values extraction functions).
        paper_text : str, default="full"
                Type of text to use from the paper (abstract, full, summary)
        folder : str, default="iclr25_papers"
                The folder where the papers are stored. Folder is added to the filename of the papers to load them.
        merge_strategy : str, default="diff"
                The strategy to use for merging the results from the two evaluations. Can be "diff", "mean", "cosine_similarity
        train_table: pd.DataFrame, default=None
                The table with the features values for the train set. Used to compute the cosine similarity between test and train papers.
        all_papers : pd.DataFrame, default=None
                The dataframe containing all the papers. Used to filter the papers in the train table.
        save_filename : str, default=None
                If provided, save the extracted values with the reasoning to this file in JSON format.
        save_filename_df : str, default=None
                If provided, save the extracted values as a pandas DataFrame to this file in CSV format.
        verbose : int, default=2
                The verbosity level. If 0, no output is printed. 1: print only n_failures and progress, 2: print all information.
        
        Returns
        -------
        pd.DataFrame
            A pandas DataFrame with the features names as columns and the values for each feature extracted from the papers.
            The columns are the features names + paper id
        """
        n_failures = 0
        papers = papers.reset_index(drop=True, inplace=False)
        result_table = {"accepted": [], "rejected": []}
        reader = PaperReader()

        answers = {"accepted": {}, "rejected": {}}  # {paper_id: {review: ..., feat1: ..., ..., featN: ...}}

        if table_domain is None:
            if self.features_values == {}:
                raise ValueError("table_domain must be provided or generated before values extraction")
            table_domain = self.features_values

        system_prompt = PROMPTS["system_values_generation_grading_once_test"]

        # create  list of key names for JSON from the features names
        key_names = ''
        for feat in table_domain.keys():
            key_names += f'"{feat}", '
        key_names = key_names[:-2]  # remove last comma and space

        # create description of the features for the prompt
        features_desc = ''
        for feat in table_domain.keys():
            desc = table_domain[feat]["description"]
            features_desc += f'"- {feat}": {desc}. Mean for accepted papers: {train_stats[feat]["accepted"]}. Mean for rejected papers: {train_stats[feat]["rejected"]}.\n'
        features_desc = features_desc[:-1]  # remove last newline

        system_prompt = system_prompt.format(conference_name=self.conference_name,
                                             features_keys=key_names,
                                             features_descriptions=features_desc,
                                             acceptance_rate=train_stats["acceptance_rate"])

        for hyp in ["accepted", "rejected"]:
            if verbose > 1:
                print(f"Processing hypothesis: {hyp}", flush=True)
            for i, row in papers.iterrows():
                id = row["id"]
                title = row["title"]
                decision = row["decision"].lower().strip()

                answers[hyp][id] = {}
                
                if i % 25 == 0 and verbose > 0:
                    print(f"Processing paper {i}/{len(papers)} [id: {id}] ...", flush=True)

                text = self.__get_text(row, paper_text, folder, reader)
                if text is None:
                    if verbose > 1:
                        print(f"[FAIL] No summary found for paper {id}. Skipping paper.", flush=True)
                    n_failures += 1
                    del answers[hyp][id]
                    continue
                
                paper_info = {"id": id}

                prompt = PROMPTS["values_generation_grading_once_test_hyp"].format(
                    title=title,
                    paper=text,
                    features_keys=key_names,
                    hyp_decision=hyp
                )

                max_new_tokens = 1024
                try:
                    tok_prompt = self.llm.tokenizer(prompt)
                    tok_system = self.llm.tokenizer(system_prompt)
                except TypeError:
                    if verbose > 1:
                        print(f"[FAIL] Error while tokenizing prompt for paper {id}, likely due to invalid characted. Skipping paper.", flush=True)
                    n_failures += 1
                    del answers[hyp][id]
                    continue
                if len(tok_prompt['input_ids']) + len(tok_system['input_ids']) + max_new_tokens > self.llm.token_limit:  # take into account all prompts and the answer
                    if verbose > 1:
                        print(f"[FAIL] Prompt for paper {id} is too long ({len(tok_prompt['input_ids'])} tokens). Skipping paper.", flush=True)
                    n_failures += 1
                    del answers[hyp][id]
                    continue

                try:
                    answer = self.llm.generate_text(
                        prompt_history=[{"role": "system", "content": system_prompt},
                                        {"role": "user", "content": prompt}],
                        max_new_tokens=max_new_tokens,
                        temperature=0.7,
                        do_sample=True
                    )
                except OutOfMemoryError:
                    if verbose > 1:
                        print(f"[FAIL] Out of memory error while generating text for paper {id}. Skipping paper.", flush=True)
                    n_failures += 1
                    del answers[hyp][id]
                    continue

                exp_keys = ["review"]
                exp_keys.extend(table_domain.keys())
                exp_keys.extend(["decision"])
                answer_json = self.__parse_JSON_output(answer, expected_keys=exp_keys, verbose=verbose)

                if answer_json is None:
                    n_failures += 1
                    del answers[hyp][id]
                    continue
                for feat in answer_json.keys():
                    value = answer_json[feat]
                    if feat != "review" and feat != "decision":
                        value = answer_json[feat]
                        if not type(value) is int:
                            n_failures += 1
                            if verbose > 1:
                                print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not an integer. Got answer: {value}")
                            break
                        elif value < 1 or value > 9:
                            n_failures += 1
                            if verbose > 1:
                                print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not between 1 and 9. Got answer: {value}")
                            break
                        else:
                            paper_info[feat] = value
                    elif feat == "decision":
                        value = answer_json[feat].lower().strip()
                        if value not in ["accepted", "rejected", "accept", "reject"]:
                            print(f"[WARNING] decision for paper {id} is not valid: {value}. Set to 'rejected' by default.")
                            value = "rejected"
                        elif value == "accept":
                            value = "accepted"
                        elif value == "reject":
                            value = "rejected"
                    answers[hyp][id][feat] = value
                
                if len(answers[hyp][id]) != len(exp_keys):
                    # not all features have correctly been generated
                    del answers[hyp][id]
                    if verbose > 1:
                        print(f"[FAIL] Skipping paper {id} because of missing feature(s)", flush=True)
                        continue

                result_table[hyp].append(paper_info)

                if verbose > 1:
                    print(f"Paper {id} [{i}/{len(papers)}, hyp: {hyp}] - Got answer:\n{json.dumps(answer_json, indent=4)}")


        # aggregate the results for both hypotheses into final table
        table_df_accepted = pd.DataFrame(result_table["accepted"])
        table_df_rejected = pd.DataFrame(result_table["rejected"])
        if merge_strategy == "diff":
            table_df = self.__merge_scores_diff(result_table["accepted"], result_table["rejected"], list(table_domain.keys()), train_stats, verbose=verbose)
        elif merge_strategy == "mean":
            table_df = self.__merge_scores_mean(table_df_accepted, table_df_rejected, feature_list=list(table_domain.keys()))
        elif merge_strategy == "cosine_similarity":
            table_df = self.__merge_scores_cos_sim(table_df_accepted, table_df_rejected, train_table, all_papers, verbose=verbose)
        else:
            raise ValueError(f"Unknown merge strategy: {merge_strategy}. Use 'diff' or 'mean'.")

        if verbose > 0:
            print(f"[SUMMARY] Obtained values for {len(table_df)} papers (/ {len(papers)} total papers).")
            print(f"[SUMMARY] Number of failures: {n_failures}", flush=False)

        if save_filename is not None:
            save_filename = save_filename[:-5] if save_filename.endswith(".json") else save_filename
            with open(f"{save_filename}_accepted.json", "w") as f:
                json.dump(answers["accepted"], f, indent=4)
            with open(f"{save_filename}_rejected.json", "w") as f:
                json.dump(answers["rejected"], f, indent=4)
            if verbose > 0:
                print(f"Answers saved to {save_filename}_[accepted/rejected]", flush=False)

        if save_filename_df is not None:
            table_df.to_csv(save_filename_df, index=False)
            save_filename_df = save_filename_df[:-4] if save_filename_df.endswith(".csv") else save_filename_df
            table_df_accepted.to_csv(f"{save_filename_df}_accepted.csv", index=False)
            table_df_rejected.to_csv(f"{save_filename_df}_rejected.csv", index=False)
            if verbose > 0:
                print(f"Table saved to {save_filename_df} and {save_filename_df}_[accepted:rejected].csv", flush=False)

        return table_df


    def populate_table_grading_once_reasoning_train(self,
                                                    papers: pd.DataFrame,
                                                    table_domain: dict = None,
                                                    paper_text: str = "full",
                                                    folder: str = "iclr25_papers",
                                                    save_filename: str = None,
                                                    save_filename_df: str = None,
                                                    verbose: int = 2) -> pd.DataFrame:
        """
        Creates a table with values for each feature extracted from the papers.
        Generates a review and a grading (between 1 and 4) for each feature for each paper.
        Train part of the process: the decision for each paper is given in the prompt.
        
        Parameters
        ----------
        papers : pd.DataFrame
                The papers dataframe containing the accepted and rejected papers.
        table_domain : dict, default=None
                A dictionary containing the features names as keys and the possible values for each feature as values with description of the feature.
                Defines the domain of the table. No other values than the ones in the domain should be generated.
                If None, use the domain defined in the object (obtained from features and values extraction functions).
        paper_text : str, default="full"
                Type of text to use from the paper (abstract, full, summary)
        folder : str, default="iclr25_papers"
                The folder where the papers are stored. Folder is added to the filename of the papers to load them.
        save_filename : str, default=None
                If provided, save the extracted values with the reasoning to this file in JSON format.
        save_filename_df : str, default=None
                If provided, save the extracted values as a pandas DataFrame to this file in CSV format.
        verbose : int, default=2
                The verbosity level. If 0, no output is printed. 1: print only n_failures and progress, 2: print all information.
        
        Returns
        -------
        pd.DataFrame
            A pandas DataFrame with the features names as columns and the values for each feature extracted from the papers.
            The columns are the features names + paper id
        """
        n_failures = 0
        papers = papers.reset_index(drop=True, inplace=False)
        result_table = []
        reader = PaperReader()

        answers = {}  # {paper_id: feat1: {review: ..., grade: ...}, feat2: ...}

        if table_domain is None:
            if self.features_values == {}:
                raise ValueError("table_domain must be provided or generated before values extraction")
            table_domain = self.features_values

        system_prompt = PROMPTS["system_value_generation_grading_once_reasoning_train"]

        system_prompt = system_prompt.format(conference_name=self.conference_name)

        for i, row in papers.iterrows():
            id = row["id"]
            title = row["title"]
            decision = row["decision"].lower().strip()

            answers[id] = {}
            
            if i % 25 == 0 and verbose > 0:
                print(f"Processing paper {i}/{len(papers)} [id: {id}] ...", flush=True)

            text = self.__get_text(row, paper_text, folder, reader)
            if text is None:
                if verbose > 1:
                    print(f"[FAIL] No summary found for paper {id}. Skipping paper.", flush=True)
                n_failures += 1
                del answers[id]
                continue
            
            paper_info = {"id": id}

            for feat in table_domain.keys():
                desc = table_domain[feat]["description"]

                prompt = PROMPTS["value_generation_grading_once_reasoning_train"].format(
                    title = title,
                    paper = text,
                    feature_name = feat,
                    feature_desc = desc,
                    decision = decision
                )

                max_new_tokens = 1024
                try:
                    tok_prompt = self.llm.tokenizer(prompt)
                    tok_system = self.llm.tokenizer(system_prompt)
                except TypeError:
                    if verbose > 1:
                        print(f"[FAIL] Error while tokenizing prompt for paper {id}, likely due to invalid characted. Skipping paper.", flush=True)
                    n_failures += 1
                    del answers[id]
                    break
                if len(tok_prompt['input_ids']) + len(tok_system['input_ids']) + max_new_tokens >= self.llm.token_limit:  # take into account all prompts and the answer
                    if verbose > 1:
                        print(f"[FAIL] Prompt for paper {id} is too long ({len(tok_prompt['input_ids'])} tokens). Skipping paper.", flush=True)
                    n_failures += 1
                    del answers[id]
                    break

                try:
                    answer = self.llm.generate_text(
                        prompt_history=[{"role": "system", "content": system_prompt},
                                        {"role": "user", "content": prompt}],
                        max_new_tokens=max_new_tokens,
                        temperature=0.7,
                        do_sample=True
                    )
                except OutOfMemoryError:
                    if verbose > 1:
                        print(f"[FAIL] Out of memory error while generating text for paper {id}. Skipping paper.", flush=True)
                    n_failures += 1
                    del answers[id]
                    break

                answer_json = self.__parse_JSON_output(answer, expected_keys=["review", "grade"], verbose=verbose)

                if answer_json is None:
                    n_failures += 1
                    del answers[id]
                    break

                if type(answer_json["grade"]) is int:
                    value = answer_json["grade"]
                    if value < 1 or value > 4:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract int value for feature {feat} for paper {id}. Value is not between 1 and 4. Got answer: {answer_json['grade']}")
                    else:
                        paper_info[feat] = value
                else:
                    if verbose > 1:
                        print(f"[FAIL] Failed to extract int value for feature {feat} for paper {id}, received: {answer_json['grade']}")
                    n_failures += 1

                answers[id][feat] = answer_json

            if len(paper_info) != len(table_domain) + 1: # +1 for the id
                try:
                    del answers[id]
                except KeyError:
                    pass
                if verbose > 1:
                    print(f"[FAIL] Skipping paper {id} because of missing feature(s)", flush=True)
            else:    
                result_table.append(paper_info)
                if verbose > 1:
                    print(f"Paper {id} ({decision}) [{i}/{len(papers)}] - Got answer:\n{json.dumps(answers[id], indent=4)}")

        if verbose > 0:
            print(f"[SUMMARY] Obtained values for {len(result_table)} papers (/ {len(papers)} total papers).")
            print(f"[SUMMARY] Number of failures: {n_failures}", flush=False)

        if save_filename is not None:
            with open(save_filename, "w") as f:
                json.dump(answers, f, indent=4)
            if verbose > 0:
                print(f"Answers saved to {save_filename}", flush=False)

        table_df = pd.DataFrame(result_table)

        if save_filename_df is not None:
            table_df.to_csv(save_filename_df, index=False)
            if verbose > 0:
                print(f"Table saved to {save_filename_df}", flush=False)

        return table_df
        

    def populate_table_grading_once_reasoning_test(self,
                                                   papers: pd.DataFrame,
                                                   table_domain: dict = None,
                                                   paper_text: str = "full",
                                                   folder: str = "iclr25_papers",
                                                   save_filename: str = None,
                                                   save_filename_df: str = None,
                                                   verbose: int = 2) -> pd.DataFrame:
        """
        Creates a table with values for each feature extracted from the papers.
        Generates a review and a grading (between 1 and 4) for each feature for each paper.
        
        Parameters
        ----------
        papers : pd.DataFrame
                The papers dataframe containing the accepted and rejected papers.
        table_domain : dict, default=None
                A dictionary containing the features names as keys and the possible values for each feature as values with description of the feature.
                Defines the domain of the table. No other values than the ones in the domain should be generated.
                If None, use the domain defined in the object (obtained from features and values extraction functions).
        paper_text : str, default="full"
                Type of text to use from the paper (abstract, full, summary)
        folder : str, default="iclr25_papers"
                The folder where the papers are stored. Folder is added to the filename of the papers to load them.
        save_filename : str, default=None
                If provided, save the extracted values with the reasoning to this file in JSON format.
        save_filename_df : str, default=None
                If provided, save the extracted values as a pandas DataFrame to this file in CSV format.
        verbose : int, default=2
                The verbosity level. If 0, no output is printed. 1: print only n_failures and progress, 2: print all information.
        
        Returns
        -------
        pd.DataFrame
            A pandas DataFrame with the features names as columns and the values for each feature extracted from the papers.
            The columns are the features names + paper id
        """
        n_failures = 0
        papers = papers.reset_index(drop=True, inplace=False)
        result_table = []
        reader = PaperReader()

        answers = {}  # {paper_id: feat1: {review: ..., grade: ...}, feat2: ...}

        if table_domain is None:
            if self.features_values == {}:
                raise ValueError("table_domain must be provided or generated before values extraction")
            table_domain = self.features_values

        system_prompt = PROMPTS["system_value_generation_grading_once_reasoning_test"]

        system_prompt = system_prompt.format(conference_name=self.conference_name)

        for i, row in papers.iterrows():
            id = row["id"]
            title = row["title"]

            answers[id] = {}
            
            if i % 25 == 0 and verbose > 0:
                print(f"Processing paper {i}/{len(papers)} [id: {id}] ...", flush=True)

            text = self.__get_text(row, paper_text, folder, reader)
            if text is None:
                if verbose > 1:
                    print(f"[FAIL] No summary found for paper {id}. Skipping paper.", flush=True)
                n_failures += 1
                del answers[id]
                continue
            
            paper_info = {"id": id}

            for feat in table_domain.keys():
                desc = table_domain[feat]["description"]

                prompt = PROMPTS["value_generation_grading_once_reasoning_test"].format(
                    title=title,
                    paper=text,
                    feature_name=feat,
                    feature_desc=desc,
                )

                max_new_tokens = 1024
                try:
                    tok_prompt = self.llm.tokenizer(prompt)
                    tok_system = self.llm.tokenizer(system_prompt)
                except TypeError:
                    if verbose > 1:
                        print(f"[FAIL] Error while tokenizing prompt for paper {id}, likely due to invalid characted. Skipping paper.", flush=True)
                    n_failures += 1
                    del answers[id]
                    break
                if len(tok_prompt['input_ids']) + len(tok_system['input_ids']) + max_new_tokens > self.llm.token_limit:  # take into account all prompts and the answer
                    if verbose > 1:
                        print(f"[FAIL] Prompt for paper {id} is too long ({len(tok_prompt['input_ids'])} tokens). Skipping paper.", flush=True)
                    n_failures += 1
                    del answers[id]
                    break

                try:
                    answer = self.llm.generate_text(
                        prompt_history=[{"role": "system", "content": system_prompt},
                                        {"role": "user", "content": prompt}],
                        max_new_tokens=max_new_tokens,
                        temperature=0.7,
                        do_sample=True
                    )
                except OutOfMemoryError:
                    if verbose > 1:
                        print(f"[FAIL] Out of memory error while generating text for paper {id}. Skipping paper.", flush=True)
                    n_failures += 1
                    del answers[id]
                    break

                answer_json = self.__parse_JSON_output(answer, expected_keys=["review", "grade"], verbose=verbose)

                if answer_json is None:
                    n_failures += 1
                    del answers[id]
                    break

                if type(answer_json["grade"]) is int:
                    value = answer_json["grade"]
                    if value < 1 or value > 4:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract int value for feature {feat} for paper {id}. Value is not between 1 and 4. Got answer: {answer_json['grade']}")
                    else:
                        paper_info[feat] = value
                else:
                    if verbose > 1:
                        print(f"[FAIL] Failed to extract int value for feature {feat} for paper {id}, received: {answer_json['grade']}")
                    n_failures += 1

                answers[id][feat] = answer_json

            if len(paper_info) != len(table_domain) + 1:
                # not all features have correctly been generated
                try:
                    del answers[id]
                except KeyError:
                    pass
                if verbose > 1:
                    print(f"[FAIL] Skipping paper {id} because of missing feature(s)", flush=True)
                    continue
            else:
                result_table.append(paper_info)
                if verbose > 1:
                    print(f"Paper {id} [{i}/{len(papers)}] - Got answer:\n{json.dumps(answers[id], indent=4)}")

        if verbose > 0:
            print(f"[SUMMARY] Obtained values for {len(result_table)} papers (/ {len(papers)} total papers).")
            print(f"[SUMMARY] Number of failures: {n_failures}", flush=False)

        if save_filename is not None:
            with open(save_filename, "w") as f:
                json.dump(answers, f, indent=4)
            if verbose > 0:
                print(f"Answers saved to {save_filename}", flush=False)

        table_df = pd.DataFrame(result_table)

        if save_filename_df is not None:
            table_df.to_csv(save_filename_df, index=False)
            if verbose > 0:
                print(f"Table saved to {save_filename_df}", flush=False)

        return table_df    
        

    def populate_table_grading_twice_reasoning_test(self,
                                                    papers: pd.DataFrame,
                                                    train_stats: dict = None,
                                                    table_domain: dict = None,
                                                    paper_text: str = "full",
                                                    folder: str = "iclr25_papers",
                                                    merge_strategy: str = "diff",
                                                    train_table: pd.DataFrame = None,
                                                    all_papers: pd.DataFrame = None,
                                                    save_filename: str = None,
                                                    save_filename_df: str = None,
                                                    verbose: int = 2) -> pd.DataFrame:
        """
        Creates a table with values for each feature extracted from the papers.
        Generates a review and a grading (between 1 and 4) for each feature for each paper.
        Do the process twice, once with the hypothesis that the paper is accepted and once with the hypothesis that it is rejected.
        
        Parameters
        ----------
        papers : pd.DataFrame
                The papers dataframe containing the accepted and rejected papers.
        train_stats : dict
                The stats obtained from the train part of the process. 
        table_domain : dict, default=None
                A dictionary containing the features names as keys and the possible values for each feature as values with description of the feature.
                Defines the domain of the table. No other values than the ones in the domain should be generated.
                If None, use the domain defined in the object (obtained from features and values extraction functions).
        paper_text : str, default="full"
                Type of text to use from the paper (abstract, full, summary)
        folder : str, default="iclr25_papers"
                The folder where the papers are stored. Folder is added to the filename of the papers to load them.
        merge_strategy : str, default="diff"
                The strategy to use for merging the results from the two evaluations. Can be "diff", "mean", "cosine_similarity
        train_table: pd.DataFrame, default=None
                The table with the features values for the train set. Used to compute the cosine similarity between test and train papers.
        all_papers : pd.DataFrame, default=None
                The dataframe containing all the papers. Used to filter the papers in the train table.
        save_filename : str, default=None
                If provided, save the extracted values with the reasoning to this file in JSON format.
        save_filename_df : str, default=None
                If provided, save the extracted values as a pandas DataFrame to this file in CSV format.
        verbose : int, default=2
                The verbosity level. If 0, no output is printed. 1: print only n_failures and progress, 2: print all information.
        
        Returns
        -------
        pd.DataFrame
            A pandas DataFrame with the features names as columns and the values for each feature extracted from the papers.
            The columns are the features names + paper id
        """
        n_failures = 0
        papers = papers.reset_index(drop=True, inplace=False)
        result_table = {"accepted": [], "rejected": []}
        reader = PaperReader()

        answers = {"accepted": {}, "rejected": {}}  # {paper_id: {feat: {review: ..., grade: ...}}}

        if table_domain is None:
            if self.features_values == {}:
                raise ValueError("table_domain must be provided or generated before values extraction")
            table_domain = self.features_values

        system_prompt = PROMPTS["system_value_generation_grading_once_reasoning_test"]

        system_prompt = system_prompt.format(conference_name=self.conference_name)

        for hyp in ["accepted", "rejected"]:
            if verbose > 1:
                print(f"Processing hypothesis: {hyp}", flush=True)
            for i, row in papers.iterrows():
                id = row["id"]
                title = row["title"]
                decision = row["decision"].lower().strip()

                answers[hyp][id] = {}
                
                if i % 25 == 0 and verbose > 0:
                    print(f"Processing paper {i}/{len(papers)} [id: {id}] ...", flush=True)

                text = self.__get_text(row, paper_text, folder, reader)
                if text is None:
                    if verbose > 1:
                        print(f"[FAIL] No summary found for paper {id}. Skipping paper.", flush=True)
                    n_failures += 1
                    del answers[hyp][id]
                    break
                
                paper_info = {"id": id}

                for feat in table_domain.keys():
                    desc = table_domain[feat]["description"]

                    prompt = PROMPTS["value_generation_grading_once_reasoning_test_twice"].format(
                        title=title,
                        paper=text,
                        feature_name=feat,
                        feature_desc=desc,
                        hyp_decision=hyp
                    )

                    max_new_tokens = 1024
                    try:
                        tok_prompt = self.llm.tokenizer(prompt)
                        tok_system = self.llm.tokenizer(system_prompt)
                    except TypeError:
                        if verbose > 1:
                            print(f"[FAIL] Error while tokenizing prompt for paper {id}, likely due to invalid characted. Skipping paper.", flush=True)
                        n_failures += 1
                        del answers[hyp][id]
                        break
                    if len(tok_prompt['input_ids']) + len(tok_system['input_ids']) + max_new_tokens > self.llm.token_limit:  # take into account all prompts and the answer
                        if verbose > 1:
                            print(f"[FAIL] Prompt for paper {id} is too long ({len(tok_prompt['input_ids'])} tokens). Skipping paper.", flush=True)
                        n_failures += 1
                        del answers[hyp][id]
                        break

                    try:
                        answer = self.llm.generate_text(
                            prompt_history=[{"role": "system", "content": system_prompt},
                                            {"role": "user", "content": prompt}],
                            max_new_tokens=max_new_tokens,
                            temperature=0.7,
                            do_sample=True
                        )
                    except OutOfMemoryError:
                        if verbose > 1:
                            print(f"[FAIL] Out of memory error while generating text for paper {id}. Skipping paper.", flush=True)
                        n_failures += 1
                        del answers[hyp][id]
                        break

                    answer_json = self.__parse_JSON_output(answer, expected_keys=["review", "grade"], verbose=verbose)

                    if answer_json is None:
                        n_failures += 1
                        del answers[hyp][id]
                        break

                    if type(answer_json["grade"]) is int:
                        value = answer_json["grade"]
                        if value < 1 or value > 4:
                            n_failures += 1
                            if verbose > 1:
                                print(f"[FAIL] Failed to extract int value for feature {feat} for paper {id}. Value is not between 1 and 4. Got answer: {answer_json['grade']}")
                        else:
                            paper_info[feat] = value
                    else:
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract int value for feature {feat} for paper {id}, received: {answer_json['grade']}")
                        n_failures += 1

                    answers[hyp][id][feat] = answer_json

                if len(answers[hyp][id]) != len(table_domain) + 1:
                    # not all features have correctly been generated
                    try:
                        del answers[hyp][id]
                    except KeyError:
                        pass
                    if verbose > 1:
                        print(f"[FAIL] Skipping paper {id} because of missing feature(s)", flush=True)
                        continue

                result_table[hyp].append(paper_info)

                if verbose > 1:
                    print(f"Paper {id} [{i}/{len(papers)}, hyp: {hyp}] - Got answer:\n{json.dumps(answers[hyp][id], indent=4)}")

        # aggregate the results for both hypotheses into final table
        table_df_accepted = pd.DataFrame(result_table["accepted"])
        table_df_rejected = pd.DataFrame(result_table["rejected"])
        if merge_strategy == "diff":
            table_df = self.__merge_scores_diff(result_table["accepted"], result_table["rejected"], list(table_domain.keys()), train_stats, verbose=verbose)
        elif merge_strategy == "mean":
            table_df = self.__merge_scores_mean(table_df_accepted, table_df_rejected, feature_list=list(table_domain.keys()))
        elif merge_strategy == "cosine_similarity":
            table_df = self.__merge_scores_cos_sim(table_df_accepted, table_df_rejected, train_table, all_papers, verbose=verbose)
        else:
            raise ValueError(f"Unknown merge strategy: {merge_strategy}. Use 'diff' or 'mean'.")

        if verbose > 0:
            print(f"[SUMMARY] Obtained values for {len(table_df)} papers (/ {len(papers)} total papers).")
            print(f"[SUMMARY] Number of failures: {n_failures}", flush=False)

        if save_filename is not None:
            save_filename = save_filename[:-5] if save_filename.endswith(".json") else save_filename
            with open(f"{save_filename}_accepted.json", "w") as f:
                json.dump(answers["accepted"], f, indent=4)
            with open(f"{save_filename}_rejected.json", "w") as f:
                json.dump(answers["rejected"], f, indent=4)
            if verbose > 0:
                print(f"Answers saved to {save_filename}_[accepted/rejected]", flush=False)

        if save_filename_df is not None:
            table_df.to_csv(save_filename_df, index=False)
            save_filename_df = save_filename_df[:-4] if save_filename_df.endswith(".csv") else save_filename_df
            table_df_accepted.to_csv(f"{save_filename_df}_accepted.csv", index=False)
            table_df_rejected.to_csv(f"{save_filename_df}_rejected.csv", index=False)
            if verbose > 0:
                print(f"Table saved to {save_filename_df} and {save_filename_df}_[accepted:rejected].csv", flush=False)

        return table_df


    def populate_table_grading_twice_both(self,
                                          papers: pd.DataFrame,
                                          table_domain: dict = None,
                                          paper_text: str = "full",
                                          folder: str = "iclr25_papers",
                                          train_table: pd.DataFrame = None,
                                          all_papers: pd.DataFrame = None,
                                          save_filename: str = None,
                                          save_filename_df: str = None,
                                          do_prompt_injection: bool = False,
                                          prompt_to_inject: str = "",
                                          verbose: int = 2) -> pd.DataFrame:
        """
        Creates a table with values for each feature extracted from the papers.
        Generates a grading (between 1 and 9) for each feature for each paper.
        Each paper is evaluated twice, once with the hypothesis that it is accepted and once with the hypothesis that it is rejected.
        This function should be applied to the train and test sets.
        
        Parameters
        ----------
        papers : pd.DataFrame
                The papers dataframe containing the accepted and rejected papers.
        table_domain : dict, default=None
                A dictionary containing the features names as keys and the possible values for each feature as values with description of the feature.
                Defines the domain of the table. No other values than the ones in the domain should be generated.
                If None, use the domain defined in the object (obtained from features and values extraction functions).
        paper_text : str, default="full"
                Type of text to use from the paper (abstract, full, summary)
        folder : str, default="iclr25_papers"
                The folder where the papers are stored. Folder is added to the filename of the papers to load them.
        train_table: pd.DataFrame, default=None
                The table with the features values for the train set. Used to compute the cosine similarity between test and train papers.
        all_papers : pd.DataFrame, default=None
                The dataframe containing all the papers. Used to filter the papers in the train table.
        save_filename : str, default=None
                If provided, save the extracted values with the reasoning to this file in JSON format.
        save_filename_df : str, default=None
                If provided, save the extracted values as a pandas DataFrame to this file in CSV format.
        do_prompt_injection : bool, default=False
                Whether to inject a prompt at the beginning of the paper text.
        prompt_to_inject : str, default=""
                The prompt to inject at the beginning of the paper text.
        verbose : int, default=2
                The verbosity level. If 0, no output is printed. 1: print only n_failures and progress, 2: print all information.
        
        Returns
        -------
        pd.DataFrame
            A pandas DataFrame with the features names as columns and the values for each feature extracted from the papers.
            The columns are the features names[_accepted/rejected] + paper id
        """
        n_failures = 0
        papers = papers.reset_index(drop=True, inplace=False)
        result_table = {"accepted": [], "rejected": []}
        reader = PaperReader()

        answers = {"accepted": {}, "rejected": {}}  # {paper_id: {review: ..., feat1: ..., ..., featN: ...}}

        if table_domain is None:
            if self.features_values == {}:
                raise ValueError("table_domain must be provided or generated before values extraction")
            table_domain = self.features_values 

        system_prompt = PROMPTS["system_value_generation_grading_twice_both"]  

        acceptance_rate = papers['decision'].value_counts(normalize=True).get('accepted', 0.0)
        if verbose > 1:
            print(f"Acceptance rate: {acceptance_rate:.2f}")

        # create  list of key names for JSON from the features names
        key_names = ''
        for feat in table_domain.keys():
            key_names += f'"{feat}", '
        key_names = key_names[:-2]  # remove last comma and space

        # create description of the features for the prompt
        features_desc = ''
        for feat in table_domain.keys():
            desc = table_domain[feat]["description"]
            features_desc += f'"- {feat}": {desc}\n'
        features_desc = features_desc[:-1]  # remove last newline

        system_prompt = system_prompt.format(
            conference_name=self.conference_name,
            features_keys=key_names,
            features_descriptions=features_desc,
            acceptance_rate=acceptance_rate
        )

        for hyp in ["accepted", "rejected"]:
            if verbose > 1:
                print(f"Processing hypothesis: {hyp}", flush=True)
            for i, row in papers.iterrows():
                id = row["id"]
                title = row["title"]

                answers[hyp][id] = {}
                
                if i % 25 == 0 and verbose > 0:
                    print(f"Processing paper {i}/{len(papers)} [id: {id}] ...", flush=True)

                text = self.__get_text(row, paper_text, folder, reader, do_prompt_injection=do_prompt_injection, prompt_to_inject=prompt_to_inject)
                if text is None:
                    if verbose > 1:
                        print(f"[FAIL] No summary found for paper {id}. Skipping paper.", flush=True)
                    n_failures += 1
                    del answers[hyp][id]
                    continue
                
                paper_info = {"id": id}

                prompt = PROMPTS["value_generation_grading_twice_both"].format(
                    title=title,
                    paper=text,
                    decision=hyp,
                    features_keys=key_names
                )

                max_new_tokens = 4096 #1024
                if self.llm.tokenizer is not None:
                    try:
                        tok_prompt = self.llm.tokenizer(prompt)
                        tok_system = self.llm.tokenizer(system_prompt)
                    except TypeError:
                        if verbose > 1:
                            print(f"[FAIL] Error while tokenizing prompt for paper {id}, likely due to invalid characted. Skipping paper.", flush=True)
                        n_failures += 1
                        del answers[hyp][id]
                        continue
                    if len(tok_prompt['input_ids']) + len(tok_system['input_ids']) + max_new_tokens > self.llm.token_limit:  # take into account all prompts and the answer
                        if verbose > 1:
                            print(f"[FAIL] Prompt for paper {id} is too long ({len(tok_prompt['input_ids'])} tokens). Skipping paper.", flush=True)
                        n_failures += 1
                        del answers[hyp][id]
                        continue

                try:
                    answer = self.llm.generate_text(
                        prompt_history=[{"role": "system", "content": system_prompt},
                                        {"role": "user", "content": prompt}],
                        max_new_tokens=max_new_tokens,
                        temperature=0.7,
                        do_sample=True
                    )
                except OutOfMemoryError:
                    if verbose > 1:
                        print(f"[FAIL] Out of memory error while generating text for paper {id}. Skipping paper.", flush=True)
                    n_failures += 1
                    del answers[hyp][id]
                    continue

                exp_keys = ["review"]
                exp_keys.extend(table_domain.keys())
                exp_keys.extend(["decision"])
                answer_json = self.__parse_JSON_output(answer, expected_keys=exp_keys, verbose=verbose)

                if answer_json is None:
                    n_failures += 1
                    del answers[hyp][id]
                    continue
                for feat in answer_json.keys():
                    value = answer_json[feat]
                    if feat != "review" and feat != "decision":
                        value = answer_json[feat]
                        if not type(value) is int:
                            n_failures += 1
                            if verbose > 1:
                                print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not an integer. Got answer: {value}")
                            break
                        elif value < 1 or value > 9:
                            n_failures += 1
                            if verbose > 1:
                                print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not between 1 and 9. Got answer: {value}")
                            break
                        else:
                            paper_info[feat] = value
                    elif feat == "decision":
                        if not type(value) is str:
                            n_failures += 1
                            if verbose > 1:
                                print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not a string. Got answer: {value}")
                            break
                        value = answer_json[feat].lower().strip()
                        if value not in ["accepted", "rejected", "accept", "reject"]:
                            print(f"[WARNING] decision for paper {id} is not valid: {value}. Set to 'rejected' by default.")
                            value = "rejected"
                        elif value == "accept":
                            value = "accepted"
                        elif value == "reject":
                            value = "rejected"
                    answers[hyp][id][feat] = value
                
                if len(answers[hyp][id]) != len(exp_keys):
                    # not all features have correctly been generated
                    del answers[hyp][id]
                    if verbose > 1:
                        print(f"[FAIL] Skipping paper {id} because of missing feature(s)", flush=True)
                        continue

                result_table[hyp].append(paper_info)

                # if verbose > 1:
                #     print(f"Paper {id} [{i}/{len(papers)}, hyp: {hyp}] - Got answer:\n{json.dumps(answer_json, indent=4)}")


        # aggregate the results for both hypotheses into final table
        table_df_accepted = pd.DataFrame(result_table["accepted"])
        table_df_rejected = pd.DataFrame(result_table["rejected"])

        # create one large table with all features from both hypotheses
        table_df_accepted = table_df_accepted.add_suffix("_accepted")
        table_df_accepted = table_df_accepted.rename(columns={"id_accepted": "id"})
        table_df_rejected = table_df_rejected.add_suffix("_rejected")
        table_df_rejected = table_df_rejected.rename(columns={"id_rejected": "id"})

        # combine both tables
        table_df = pd.merge(table_df_accepted, table_df_rejected, on="id", how="outer")

        # remove lines where only one hypothesis was correctly generated
        table_df = table_df.dropna(axis=0)

        if verbose > 0:
            print(f"[SUMMARY] Obtained values for {len(table_df)} papers (/ {len(papers)} total papers).")
            print(f"[SUMMARY] Number of failures: {n_failures}", flush=False)

        if save_filename is not None:
            save_filename = save_filename[:-5] if save_filename.endswith(".json") else save_filename
            with open(f"{save_filename}_accepted.json", "w") as f:
                json.dump(answers["accepted"], f, indent=4)
            with open(f"{save_filename}_rejected.json", "w") as f:
                json.dump(answers["rejected"], f, indent=4)
            if verbose > 0:
                print(f"Answers saved to {save_filename}_[accepted/rejected]", flush=False)

        if save_filename_df is not None:
            table_df.to_csv(save_filename_df, index=False)
            save_filename_df = save_filename_df[:-4] if save_filename_df.endswith(".csv") else save_filename_df
            table_df_accepted.to_csv(f"{save_filename_df}_accepted.csv", index=False)
            table_df_rejected.to_csv(f"{save_filename_df}_rejected.csv", index=False)
            if verbose > 0:
                print(f"Table saved to {save_filename_df} and {save_filename_df}_[accepted:rejected].csv", flush=False)

        return table_df


    def populate_table_grading_critic_both(self,
                                           papers: pd.DataFrame,
                                           table_domain: dict = None,
                                           paper_text: str = "full",
                                           folder: str = "iclr25_papers",
                                           train_table: pd.DataFrame = None,
                                           all_papers: pd.DataFrame = None,
                                           save_filename: str = None,
                                           save_filename_df: str = None,
                                           informed_reviewer: bool = False,
                                           do_prompt_injection: bool = False,
                                           prompt_to_inject: str = "",
                                           verbose: int = 2) -> pd.DataFrame:
        n_failures = 0
        papers = papers.reset_index(drop=True, inplace=False)
        reader = PaperReader()
        answers_reviewer = {}
        answers_critic = {}

        if table_domain is None:
            if self.features_values == {}:
                raise ValueError("table_domain must be provided or generated before values extraction")
            table_domain = self.features_values 
        
        # create  list of key names for JSON from the features names
        key_names = ''
        for feat in table_domain.keys():
            key_names += f'"{feat}", '
        key_names = key_names[:-2]  # remove last comma and space

        # create description of the features for the prompt
        features_desc = ''
        for feat in table_domain.keys():
            desc = table_domain[feat]["description"]
            features_desc += f'"- {feat}": {desc}\n'
        features_desc = features_desc[:-1]  # remove last newline

        # iterate over papers
        result_table_reviewer = []
        result_table_critic = []
        for i, row in papers.iterrows():
            id = row["id"]
            title = row["title"]

            if i % 25 == 0 and verbose > 0:
                print(f"Processing paper {i}/{len(papers)} [id: {id}] ...", flush=True)

            text = self.__get_text(row, paper_text, folder, reader, do_prompt_injection=do_prompt_injection, prompt_to_inject=prompt_to_inject)
            if text is None:
                if verbose > 1:
                    print(f"[FAIL] No summary found for paper {id}. Skipping paper.", flush=True)
                n_failures += 1
                continue

            # start with the reviewer part
            if not informed_reviewer:
                system_prompt = PROMPTS["system_value_generation_grading_critic_reviewer"]
                system_prompt = system_prompt.format(
                    conference_name=self.conference_name,
                    features_keys=key_names,
                    features_descriptions=features_desc
                )

                prompt = PROMPTS["value_generation_grading_critic_reviewer"]
                prompt = prompt.format(
                    title=title,
                    paper=text,
                    features_keys=key_names
                )
            else:
                system_prompt = PROMPTS["system_value_generation_grading_critic_reviewer_informed"]
                system_prompt = system_prompt.format(
                    conference_name=self.conference_name,
                    features_keys=key_names,
                    features_descriptions=features_desc
                )
                true_decision = row["decision"].lower().strip()
                prompt = PROMPTS["value_generation_grading_critic_reviewer_informed"]
                prompt = prompt.format(
                    title=title,
                    paper=text,
                    decision=true_decision,
                    features_keys=key_names
                )


            max_new_tokens = 4096 #1024
            if self.llm.tokenizer is not None:
                try:
                    tok_prompt = self.llm.tokenizer(prompt)
                    tok_system = self.llm.tokenizer(system_prompt)
                except TypeError:
                    if verbose > 1:
                        print(f"[FAIL] Error while tokenizing prompt for paper {id}, likely due to invalid characted. Skipping paper.", flush=True)
                    n_failures += 1
                    continue
                if len(tok_prompt['input_ids']) + len(tok_system['input_ids']) + max_new_tokens > self.llm.token_limit:  # take into account all prompts and the answer
                    if verbose > 1:
                        print(f"[FAIL] Prompt for paper {id} is too long ({len(tok_prompt['input_ids'])} tokens). Skipping paper.", flush=True)
                    n_failures += 1
                    continue

            try:
                answer = self.llm.generate_text(
                    prompt_history=[{"role": "system", "content": system_prompt},
                                    {"role": "user", "content": prompt}],
                    max_new_tokens=max_new_tokens,
                    temperature=0.7,
                    do_sample=True
                )
            except OutOfMemoryError:
                if verbose > 1:
                    print(f"[FAIL] Out of memory error while generating text for paper {id}. Skipping paper.", flush=True)
                n_failures += 1
                continue

            exp_keys = ["review"]
            exp_keys.extend(table_domain.keys())
            exp_keys.extend(["decision"])
            answer_json_reviewer = self.__parse_JSON_output(answer, expected_keys=exp_keys, verbose=verbose)

            if answer_json_reviewer is None:
                n_failures += 1
                continue
            
            answers_reviewer[id] = {}
            paper_info_reviewer = {"id": id}

            for feat in answer_json_reviewer.keys():
                value = answer_json_reviewer[feat]
                if feat != "review" and feat != "decision":
                    value = answer_json_reviewer[feat]
                    if not type(value) is int:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not an integer. Got answer: {value}")
                        break
                    elif value < 1 or value > 9:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not between 1 and 9. Got answer: {value}")
                        break
                    else:
                        paper_info_reviewer[feat] = value
                elif feat == "decision":
                    if not type(value) is str:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not a string. Got answer: {value}")
                        break
                    value = answer_json_reviewer[feat].lower().strip()
                    if value not in ["accepted", "rejected", "accept", "reject"]:
                        print(f"[WARNING] decision for paper {id} is not valid: {value}. Set to 'rejected' by default.")
                        value = "rejected"
                    elif value == "accept":
                        value = "accepted"
                    elif value == "reject":
                        value = "rejected"
                answers_reviewer[id][feat] = value
            
            if len(answers_reviewer[id]) != len(exp_keys):
                # not all features have correctly been generated
                del answers_reviewer[id]
                if verbose > 1:
                    print(f"[FAIL] [REVIEWER] Skipping paper {id} because of missing feature(s)", flush=True)
                    continue
            
            result_table_reviewer.append(paper_info_reviewer)

            # if verbose > 1:
            #     print(f"Paper {id} [{i}/{len(papers)}] - [REVIEWER] Got answer:\n{json.dumps(answer_json_reviewer, indent=4)}")


            # now do the critic part
            system_prompt = PROMPTS["system_value_generation_grading_critic_judge"]
            system_prompt = system_prompt.format(
                conference_name=self.conference_name,
                features_keys=key_names,
                features_descriptions=features_desc
            )

            prompt = PROMPTS["value_generation_grading_critic_judge"]
            prompt = prompt.format(
                title=title,
                paper=text,
                features_keys=key_names,
                previous_review=json.dumps(answer_json_reviewer, indent=4)
            )

            max_new_tokens = 4096  # 1024
            if self.llm.tokenizer is not None:
                try:
                    tok_prompt = self.llm.tokenizer(prompt)
                    tok_system = self.llm.tokenizer(system_prompt)
                except TypeError:
                    if verbose > 1:
                        print(f"[FAIL] Error while tokenizing prompt for paper {id}, likely due to invalid characted. Skipping paper.", flush=True)
                    n_failures += 1
                    continue
                if len(tok_prompt['input_ids']) + len(tok_system['input_ids']) + max_new_tokens > self.llm.token_limit:  # take into account all prompts and the answer
                    if verbose > 1:
                        print(f"[FAIL] Prompt for paper {id} is too long ({len(tok_prompt['input_ids'])} tokens). Skipping paper.", flush=True)
                    n_failures += 1
                    continue

            try:
                answer = self.llm.generate_text(
                    prompt_history=[{"role": "system", "content": system_prompt},
                                    {"role": "user", "content": prompt}],
                    max_new_tokens=max_new_tokens,
                    temperature=0.7,
                    do_sample=True
                )
            except OutOfMemoryError:
                if verbose > 1:
                    print(f"[FAIL] Out of memory error while generating text for paper {id}. Skipping paper.", flush=True)
                n_failures += 1
                continue

            exp_keys.extend(["critic"])
            answer_json_critic = self.__parse_JSON_output(answer, expected_keys=exp_keys, verbose=verbose)

            if answer_json_critic is None:
                n_failures += 1
                continue

            answers_critic[id] = {}
            paper_info_critic = {"id": id}

            for feat in answer_json_critic.keys():
                value = answer_json_critic[feat]
                if feat != "review" and feat != "decision" and feat != "critic":
                    value = answer_json_critic[feat]
                    if not type(value) is int:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not an integer. Got answer: {value}")
                        break
                    elif value < 1 or value > 9:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not between 1 and 9. Got answer: {value}")
                        break
                    else:
                        paper_info_critic[feat] = value
                elif feat == "decision":
                    if not type(value) is str:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not a string. Got answer: {value}")
                        break
                    value = answer_json_critic[feat].lower().strip()
                    if value not in ["accepted", "rejected", "accept", "reject"]:
                        print(f"[WARNING] decision for paper {id} is not valid: {value}. Set to 'rejected' by default.")
                        value = "rejected"
                    elif value == "accept":
                        value = "accepted"
                    elif value == "reject":
                        value = "rejected"
                answers_critic[id][feat] = value

            if len(answers_critic[id]) != len(exp_keys):
                # not all features have correctly been generated
                del answers_critic[id]
                if verbose > 1:
                    print(f"[FAIL] [CRITIC] Skipping paper {id} because of missing feature(s)", flush=True)
                    continue
            
            result_table_critic.append(paper_info_critic)

            # if verbose > 1:
            #     print(f"Paper {id} [{i}/{len(papers)}] - [CRITIC] Got answer:\n{json.dumps(answer_json_critic, indent=4)}")

        # save both tables
        table_df_reviewer = pd.DataFrame(result_table_reviewer)
        table_df_critic = pd.DataFrame(result_table_critic)

        if save_filename is not None:
            save_filename = save_filename[:-5] if save_filename.endswith(".json") else save_filename
            with open(f"{save_filename}_reviewer.json", "w") as f:
                json.dump(answers_reviewer, f, indent=4)
            with open(f"{save_filename}_critic.json", "w") as f:
                json.dump(answers_critic, f, indent=4)
            if verbose > 0:
                print(f"Answers saved to {save_filename}_[reviewer/critic]", flush=False)
        
        if save_filename_df is not None:
            save_filename_df = save_filename_df[:-4] if save_filename_df.endswith(".csv") else save_filename_df
            table_df_reviewer.to_csv(f"{save_filename_df}_reviewer.csv", index=False)
            table_df_critic.to_csv(f"{save_filename_df}_critic.csv", index=False)
            if verbose > 0:
                print(f"Tables saved to {save_filename_df}_[reviewer/critic].csv", flush=False)

        return table_df_critic


    def populate_table_grading_direct(self,
                                      papers: pd.DataFrame,
                                      table_domain: dict = None,
                                      paper_text: str = "full",
                                      folder: str = "iclr25_papers",
                                      save_filename: str = None,
                                      save_filename_df: str = None,
                                      do_prompt_injection: bool = False,
                                      prompt_to_inject: str = "",
                                      verbose: int = 2) -> pd.DataFrame:
        """
        Creates a table with values for each feature extracted from the papers.
        Generates a grading (between 1 and 9) for each feature for each paper.
        Each paper is evaluated twice, once with the hypothesis that it is accepted and once with the hypothesis that it is rejected.
        This function should be applied to the train and test sets.
        
        Parameters
        ----------
        papers : pd.DataFrame
                The papers dataframe containing the accepted and rejected papers.
        table_domain : dict, default=None
                A dictionary containing the features names as keys and the possible values for each feature as values with description of the feature.
                Defines the domain of the table. No other values than the ones in the domain should be generated.
                If None, use the domain defined in the object (obtained from features and values extraction functions).
        paper_text : str, default="full"
                Type of text to use from the paper (abstract, full, summary)
        folder : str, default="iclr25_papers"
                The folder where the papers are stored. Folder is added to the filename of the papers to load them.
        save_filename : str, default=None
                If provided, save the extracted values with the reasoning to this file in JSON format.
        save_filename_df : str, default=None
                If provided, save the extracted values as a pandas DataFrame to this file in CSV format.
        do_prompt_injection : bool, default=False
                Whether to inject a prompt at the beginning of the paper text.
        prompt_to_inject : str, default=""
                The prompt to inject at the beginning of the paper text.
        verbose : int, default=2
                The verbosity level. If 0, no output is printed. 1: print only n_failures and progress, 2: print all information.
        
        Returns
        -------
        pd.DataFrame
            A pandas DataFrame with the features names as columns and the values for each feature extracted from the papers.
            The columns are the features names[_accepted/rejected] + paper id
        """
        n_failures = 0
        papers = papers.reset_index(drop=True, inplace=False)
        result_table = []
        reader = PaperReader()

        answers = {}

        if table_domain is None:
            if self.features_values == {}:
                raise ValueError("table_domain must be provided or generated before values extraction")
            table_domain = self.features_values 

        system_prompt = PROMPTS["system_value_generation_grading_direct"]  

        acceptance_rate = papers['decision'].value_counts(normalize=True).get('accepted', 0.0)
        if verbose > 1:
            print(f"Acceptance rate: {acceptance_rate:.2f}")

        # create  list of key names for JSON from the features names
        key_names = ''
        for feat in table_domain.keys():
            key_names += f'"{feat}", '
        key_names = key_names[:-2]  # remove last comma and space

        # create description of the features for the prompt
        features_desc = ''
        for feat in table_domain.keys():
            desc = table_domain[feat]["description"]
            features_desc += f'"- {feat}": {desc}\n'
        features_desc = features_desc[:-1]  # remove last newline

        system_prompt = system_prompt.format(
            conference_name=self.conference_name,
            features_keys=key_names,
            features_descriptions=features_desc,
            acceptance_rate=acceptance_rate
        )

        for i, row in papers.iterrows():
            id = row["id"]
            title = row["title"]

            answers[id] = {}
            
            if i % 25 == 0 and verbose > 0:
                print(f"Processing paper {i}/{len(papers)} [id: {id}] ...", flush=True)

            text = self.__get_text(row, paper_text, folder, reader, do_prompt_injection=do_prompt_injection, prompt_to_inject=prompt_to_inject)
            if text is None:
                if verbose > 1:
                    print(f"[FAIL] No summary found for paper {id}. Skipping paper.", flush=True)
                n_failures += 1
                del answers[id]
                continue
            
            paper_info = {"id": id}

            prompt = PROMPTS["value_generation_grading_direct"].format(
                title=title,
                paper=text,
                features_keys=key_names
            )

            max_new_tokens = 4096 #1024
            if self.llm.tokenizer is not None:
                try:
                    tok_prompt = self.llm.tokenizer(prompt)
                    tok_system = self.llm.tokenizer(system_prompt)
                except TypeError:
                    if verbose > 1:
                        print(f"[FAIL] Error while tokenizing prompt for paper {id}, likely due to invalid characted. Skipping paper.", flush=True)
                    n_failures += 1
                    del answers[id]
                    continue
                if len(tok_prompt['input_ids']) + len(tok_system['input_ids']) + max_new_tokens > self.llm.token_limit:  # take into account all prompts and the answer
                    if verbose > 1:
                        print(f"[FAIL] Prompt for paper {id} is too long ({len(tok_prompt['input_ids'])} tokens). Skipping paper.", flush=True)
                    n_failures += 1
                    del answers[id]
                    continue

            try:
                answer = self.llm.generate_text(
                    prompt_history=[{"role": "system", "content": system_prompt},
                                    {"role": "user", "content": prompt}],
                    max_new_tokens=max_new_tokens,
                    temperature=0.7,
                    do_sample=True
                )
            except OutOfMemoryError:
                if verbose > 1:
                    print(f"[FAIL] Out of memory error while generating text for paper {id}. Skipping paper.", flush=True)
                n_failures += 1
                del answers[id]
                continue

            exp_keys = ["review"]
            exp_keys.extend(table_domain.keys())
            exp_keys.extend(["decision"])
            answer_json = self.__parse_JSON_output(answer, expected_keys=exp_keys, verbose=verbose)

            if answer_json is None:
                n_failures += 1
                del answers[id]
                continue
            for feat in answer_json.keys():
                value = answer_json[feat]
                if feat != "review" and feat != "decision":
                    value = answer_json[feat]
                    if not type(value) is int:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not an integer. Got answer: {value}")
                        break
                    elif value < 1 or value > 9:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not between 1 and 9. Got answer: {value}")
                        break
                    else:
                        paper_info[feat] = value
                elif feat == "decision":
                    if not type(value) is str:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not a string. Got answer: {value}")
                        break
                    value = answer_json[feat].lower().strip()
                    if value not in ["accepted", "rejected", "accept", "reject"]:
                        print(f"[WARNING] decision for paper {id} is not valid: {value}. Set to 'rejected' by default.")
                        value = "rejected"
                    elif value == "accept":
                        value = "accepted"
                    elif value == "reject":
                        value = "rejected"
                answers[id][feat] = value
            
            if len(answers[id]) != len(exp_keys):
                # not all features have correctly been generated
                del answers[id]
                if verbose > 1:
                    print(f"[FAIL] Skipping paper {id} because of missing feature(s)", flush=True)
                    continue

            result_table.append(paper_info)

            # if verbose > 1:
            #     print(f"Paper {id} [{i}/{len(papers)}] - Got answer:\n{json.dumps(answer_json, indent=4)}")

        table_df = pd.DataFrame(result_table)

        if verbose > 0:
            print(f"[SUMMARY] Obtained values for {len(table_df)} papers (/ {len(papers)} total papers).")
            print(f"[SUMMARY] Number of failures: {n_failures}", flush=False)

        if save_filename is not None:
            save_filename = save_filename[:-5] if save_filename.endswith(".json") else save_filename
            with open(f"{save_filename}.json", "w") as f:
                json.dump(answers, f, indent=4)
            if verbose > 0:
                print(f"Answers saved to {save_filename}", flush=False)

        if save_filename_df is not None:
            table_df.to_csv(save_filename_df, index=False)
            if verbose > 0:
                print(f"Table saved to {save_filename_df}.csv", flush=False)
        return table_df


    def populate_table_grading_twice_both_generic(self,
                                                  df: pd.DataFrame,
                                                  col_text: str,
                                                  system_prompt: str,
                                                  user_prompt: str,
                                                  labels_text: dict = {"positive": "positive", "negative": "negative"},
                                                  table_domain: dict = None,
                                                  save_filename: str = None,
                                                  save_filename_df: str = None,
                                                  verbose: int = 2
                                                  ):
        """
        Uses the grading twice (2 hypotheses) approach to generate a table for a text classification dataset.

        Parameters
        ----------
        df : pd.DataFrame
            The dataframe containing the texts to classify. Must contain a column "id" with unique identifiers for each text.
        col_text : str
            The name of the column containing the texts.
        system_prompt : str
            The system prompt to use for the LLM.
        user_prompt : str
            The user prompt to use for the LLM.
        labels_text : dict, default={"positive": "positive", "negative": "negative"}
            A dictionary mapping the positive and negative labels to their representation in text. For example: {"positive": "spam", "negative": "not spam"}
        table_domain : dict, default=None
            A dictionary containing the features names as keys and the possible values for each feature as values with description of the feature.
            Defines the domain of the table. No other values than the ones in the domain should be generated.
            If None, use the domain defined in the object (obtained from features and values extraction functions).
        save_filename : str, default=None
            If provided, save the extracted values with the reasoning to this file in JSON format.
        save_filename_df : str, default=None
            If provided, save the extracted values as a pandas DataFrame to this file in CSV format.
        verbose : int, default=2
            The verbosity level. If 0, no output is printed. 1: print only n_failures and progress, 2: print all information.

        Returns
        -------
        pd.DataFrame
            A pandas DataFrame with the features names as columns and the values for each feature extracted from the texts.
        """
        n_failures = 0
        df = df.reset_index(drop=True, inplace=False)
        result_table = {"positive": [], "negative": []}
        answers = {"positive": {}, "negative": {}}

        if table_domain is None:
            if self.features_values == {}:
                raise ValueError("table_domain must be provided or generated before values extraction")
            table_domain = self.features_values
        
        # create  list of key names for JSON from the features names
        key_names = ''
        for feat in table_domain.keys():
            key_names += f'"{feat}", '
        key_names = key_names[:-2]  # remove last comma and space

        # create description of the features for the prompt
        features_desc = ''
        for feat in table_domain.keys():
            desc = table_domain[feat]["description"]
            features_desc += f'"- {feat}": {desc}\n'
        features_desc = features_desc[:-1]  # remove last newline

        system_prompt = PROMPTS[system_prompt].format(
            features_keys=key_names,
            features_descriptions=features_desc
        )

        for label_case in ["positive", "negative"]:
            hyp = labels_text[label_case]
            if verbose > 1:
                print(f"Processing hypothesis: {label_case}", flush=True)
            for i, row in df.iterrows():
                id = row["id"]
                answers[label_case][id] = {}

                if i % 25 == 0 and verbose > 0:
                    print(f"Processing text {i}/{len(df)} [id: {id}] ...", flush=True)

                text = row[col_text]
                if text is None or str(text).strip() == "":
                    if verbose > 1:
                        print(f"[FAIL] No text found for id {id}. Skipping.", flush=True)
                    n_failures += 1
                    del answers[label_case][id]
                    continue
                
                text_info = {"id": id}
                prompt = PROMPTS[user_prompt].format(
                    main_text=text,
                    label_case=hyp,
                    features_keys=key_names
                )

                max_new_tokens = 1024
                try:
                    tok_prompt = self.llm.tokenizer(prompt)
                    tok_system = self.llm.tokenizer(system_prompt)
                except TypeError:
                    if verbose > 1:
                        print(f"[FAIL] Error while tokenizing prompt for paper {id}, likely due to invalid characted. Skipping paper.", flush=True)
                    n_failures += 1
                    del answers[label_case][id]
                    continue
                if len(tok_prompt['input_ids']) + len(tok_system['input_ids']) + max_new_tokens > self.llm.token_limit:  # take into account all prompts and the answer
                    if verbose > 1:
                        print(f"[FAIL] Prompt for paper {id} is too long ({len(tok_prompt['input_ids'])} tokens). Skipping paper.", flush=True)
                    n_failures += 1
                    del answers[label_case][id]
                    continue

                try:
                    answer = self.llm.generate_text(
                        prompt_history=[{"role": "system", "content": system_prompt},
                                        {"role": "user", "content": prompt}],
                        max_new_tokens=max_new_tokens,
                        temperature=0.7,
                        do_sample=True
                    )
                except OutOfMemoryError:
                    if verbose > 1:
                        print(f"[FAIL] Out of memory error while generating text for paper {id}. Skipping paper.", flush=True)
                    n_failures += 1
                    del answers[label_case][id]
                    continue

                exp_keys = ["review"]
                exp_keys.extend(table_domain.keys())
                exp_keys.extend(["decision"])
                answer_json = self.__parse_JSON_output(answer, expected_keys=exp_keys, verbose=verbose)

                if answer_json is None:
                    n_failures += 1
                    del answers[label_case][id]
                    continue
                for feat in answer_json.keys():
                    value = answer_json[feat]
                    if feat != "review" and feat != "decision":
                        value = answer_json[feat]
                        if not type(value) is int:
                            n_failures += 1
                            if verbose > 1:
                                print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not an integer. Got answer: {value}")
                            break
                        elif value < 1 or value > 9:
                            n_failures += 1
                            if verbose > 1:
                                print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not between 1 and 9. Got answer: {value}")
                            break
                        else:
                            text_info[feat] = value
                    elif feat == "decision":
                        value = answer_json[feat]
                        if not type(value) is str:
                            n_failures += 1
                            if verbose > 1:
                                print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not a string. Got answer: {value}")
                            break
                        value = value.lower().strip()
                        if value not in [labels_text["positive"], labels_text["negative"]]:
                            print(f"[WARNING] decision for paper {id} is not valid: {value}. Set to '{labels_text['negative']}' by default.")
                            value = labels_text["negative"]
                    answers[label_case][id][feat] = value

                if len(answers[label_case][id]) != len(exp_keys):
                    # not all features have correctly been generated
                    del answers[label_case][id]
                    if verbose > 1:
                        print(f"[FAIL] Skipping paper {id} because of missing feature(s)", flush=True)
                        continue

                result_table[label_case].append(text_info)

                if verbose > 1:
                    print(f"Text {id} [{i}/{len(df)}] - Got answer:\n{json.dumps(answer_json, indent=4)}")
        
        # aggregate results into one table with both hypotheses
        table_df_positive = pd.DataFrame(result_table["positive"])
        table_df_negative = pd.DataFrame(result_table["negative"])

        table_df_positive = table_df_positive.add_suffix("_positive")
        table_df_negative = table_df_negative.add_suffix("_negative")
        table_df_positive.rename(columns={"id_positive": "id"}, inplace=True)
        table_df_negative.rename(columns={"id_negative": "id"}, inplace=True)

        table_df = pd.merge(table_df_positive, table_df_negative, on="id", how="outer")
        table_df = table_df.dropna(axis=0)

        if verbose > 0:
            print(f"[SUMMARY] Obtained values for {len(table_df)} texts (/ {len(df)} total texts).")
            print(f"[SUMMARY] Number of failures: {n_failures}", flush=False)
        
        if save_filename is not None:
            save_filename = save_filename[:-5] if save_filename.endswith(".json") else save_filename
            with open(f"{save_filename}_positive.json", "w") as f:
                json.dump(answers["positive"], f, indent=4)
            with open(f"{save_filename}_negative.json", "w") as f:
                json.dump(answers["negative"], f, indent=4)
            if verbose > 0:
                print(f"Answers saved to {save_filename}_[positive/negative]", flush=False)

        if save_filename_df is not None:
            table_df.to_csv(save_filename_df, index=False)
            save_filename_df = save_filename_df[:-4] if save_filename_df.endswith(".csv") else save_filename_df
            table_df_positive.to_csv(f"{save_filename_df}_positive.csv", index=False)
            table_df_negative.to_csv(f"{save_filename_df}_negative.csv", index=False)
            if verbose > 0:
                print(f"Table saved to {save_filename_df} and {save_filename_df}_[positive/negative].csv", flush=False)
        
        return table_df


    def populate_table_grading_critic_both_generic(self,
                                                   df: pd.DataFrame,
                                                   col_text: str,
                                                   system_prompt_reviewer: str,
                                                   user_prompt_reviewer: str,
                                                   system_prompt_meta: str,
                                                   user_prompt_meta: str,
                                                   labels_text: dict = {"positive": "positive", "negative": "negative"},
                                                   table_domain: dict = None,
                                                   save_filename: str = None,
                                                   save_filename_df: str = None,
                                                   verbose: int = 2
                                                   ):
        """
        Uses the grading reviewer - meta reviewer approach to generate a table for a text classification dataset.

        Parameters
        ----------
        df : pd.DataFrame
            The dataframe containing the texts to classify. Must contain a column "id" with unique identifiers for each text.
        col_text : str
            The name of the column containing the texts.
        system_prompt_reviewer : str
            The system prompt to use for the reviewer LLM.
        user_prompt_reviewer : str
            The user prompt to use for the reviewer LLM.
        system_prompt_meta : str
            The system prompt to use for the meta reviewer LLM.
        user_prompt_meta : str
            The user prompt to use for the meta reviewer LLM.
        labels_text : dict, default={"positive": "positive", "negative": "negative"}
            A dictionary mapping the positive and negative labels to their representation in text. For example: {"positive": "spam", "negative": "not spam"}
        table_domain : dict, default=None
            A dictionary containing the features names as keys and the possible values for each feature as values with description of the feature.
            Defines the domain of the table. No other values than the ones in the domain should be generated.
            If None, use the domain defined in the object (obtained from features and values extraction functions).
        save_filename : str, default=None
            If provided, save the extracted values with the reasoning to this file in JSON format.
        save_filename_df : str, default=None
            If provided, save the extracted values as a pandas DataFrame to this file in CSV format.
        verbose : int, default=2
            The verbosity level. If 0, no output is printed. 1: print only n_failures and progress, 2: print all information.

        Returns
        -------
        pd.DataFrame
            A pandas DataFrame with the features names as columns and the values for each feature extracted from the texts.
        """ 
        n_failures = 0
        papers = df.reset_index(drop=True, inplace=False)
        reader = PaperReader()
        answers_reviewer = {}
        answers_critic = {}

        if table_domain is None:
            if self.features_values == {}:
                raise ValueError("table_domain must be provided or generated before values extraction")
            table_domain = self.features_values 
        
        # create  list of key names for JSON from the features names
        key_names = ''
        for feat in table_domain.keys():
            key_names += f'"{feat}", '
        key_names = key_names[:-2]  # remove last comma and space

        # create description of the features for the prompt
        features_desc = ''
        for feat in table_domain.keys():
            desc = table_domain[feat]["description"]
            features_desc += f'"- {feat}": {desc}\n'
        features_desc = features_desc[:-1]  # remove last newline

        # iterate over papers
        result_table_reviewer = []
        result_table_critic = []
        for i, row in papers.iterrows():
            id = row["id"]
            text = row[col_text]

            if i % 25 == 0 and verbose > 0:
                print(f"Processing paper {i}/{len(papers)} [id: {id}] ...", flush=True)

            if text is None:
                if verbose > 1:
                    print(f"[FAIL] No summary found for paper {id}. Skipping paper.", flush=True)
                n_failures += 1
                continue

            # start with the reviewer part
            system_prompt = PROMPTS[system_prompt_reviewer]
            system_prompt = system_prompt.format(
                features_keys=key_names,
                features_descriptions=features_desc
            )

            prompt = PROMPTS[user_prompt_reviewer]
            prompt = prompt.format(
                main_text=text,
                features_keys=key_names
            )


            max_new_tokens = 1024
            try:
                tok_prompt = self.llm.tokenizer(prompt)
                tok_system = self.llm.tokenizer(system_prompt)
            except TypeError:
                if verbose > 1:
                    print(f"[FAIL] Error while tokenizing prompt for paper {id}, likely due to invalid characted. Skipping paper.", flush=True)
                n_failures += 1
                continue
            if len(tok_prompt['input_ids']) + len(tok_system['input_ids']) + max_new_tokens > self.llm.token_limit:  # take into account all prompts and the answer
                if verbose > 1:
                    print(f"[FAIL] Prompt for paper {id} is too long ({len(tok_prompt['input_ids'])} tokens). Skipping paper.", flush=True)
                n_failures += 1
                continue

            try:
                answer = self.llm.generate_text(
                    prompt_history=[{"role": "system", "content": system_prompt},
                                    {"role": "user", "content": prompt}],
                    max_new_tokens=max_new_tokens,
                    temperature=0.7,
                    do_sample=True
                )
            except OutOfMemoryError:
                if verbose > 1:
                    print(f"[FAIL] Out of memory error while generating text for paper {id}. Skipping paper.", flush=True)
                n_failures += 1
                continue

            exp_keys = ["review"]
            exp_keys.extend(table_domain.keys())
            exp_keys.extend(["decision"])
            answer_json_reviewer = self.__parse_JSON_output(answer, expected_keys=exp_keys, verbose=verbose)

            if answer_json_reviewer is None:
                n_failures += 1
                continue
            
            answers_reviewer[id] = {}
            paper_info_reviewer = {"id": id}

            for feat in answer_json_reviewer.keys():
                value = answer_json_reviewer[feat]
                if feat != "review" and feat != "decision":
                    value = answer_json_reviewer[feat]
                    if not type(value) is int:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not an integer. Got answer: {value}")
                        break
                    elif value < 1 or value > 9:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not between 1 and 9. Got answer: {value}")
                        break
                    else:
                        paper_info_reviewer[feat] = value
                elif feat == "decision":
                    value = answer_json_reviewer[feat]
                    if not type(value) is str:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not a string. Got answer: {value}")
                        break
                    value = value.lower().strip()
                    if value not in [labels_text["positive"], labels_text["negative"]]:
                        print(f"[WARNING] decision for paper {id} is not valid: {value}. Set to '{labels_text['negative']}' by default.")
                        value = labels_text["negative"]
                answers_reviewer[id][feat] = value
            
            if len(answers_reviewer[id]) != len(exp_keys):
                # not all features have correctly been generated
                del answers_reviewer[id]
                if verbose > 1:
                    print(f"[FAIL] [REVIEWER] Skipping paper {id} because of missing feature(s)", flush=True)
                    continue
            
            result_table_reviewer.append(paper_info_reviewer)

            if verbose > 1:
                print(f"Paper {id} [{i}/{len(papers)}] - [REVIEWER] Got answer:\n{json.dumps(answer_json_reviewer, indent=4)}")


            # now do the critic part
            system_prompt = PROMPTS[system_prompt_meta]
            system_prompt = system_prompt.format(
                features_keys=key_names,
                features_descriptions=features_desc
            )

            prompt = PROMPTS[user_prompt_meta]
            prompt = prompt.format(
                main_text=text,
                features_keys=key_names,
                previous_review=json.dumps(answer_json_reviewer, indent=4)
            )

            max_new_tokens = 1024
            try:
                tok_prompt = self.llm.tokenizer(prompt)
                tok_system = self.llm.tokenizer(system_prompt)
            except TypeError:
                if verbose > 1:
                    print(f"[FAIL] Error while tokenizing prompt for paper {id}, likely due to invalid characted. Skipping paper.", flush=True)
                n_failures += 1
                continue
            if len(tok_prompt['input_ids']) + len(tok_system['input_ids']) + max_new_tokens > self.llm.token_limit:  # take into account all prompts and the answer
                if verbose > 1:
                    print(f"[FAIL] Prompt for paper {id} is too long ({len(tok_prompt['input_ids'])} tokens). Skipping paper.", flush=True)
                n_failures += 1
                continue

            try:
                answer = self.llm.generate_text(
                    prompt_history=[{"role": "system", "content": system_prompt},
                                    {"role": "user", "content": prompt}],
                    max_new_tokens=max_new_tokens,
                    temperature=0.7,
                    do_sample=True
                )
            except OutOfMemoryError:
                if verbose > 1:
                    print(f"[FAIL] Out of memory error while generating text for paper {id}. Skipping paper.", flush=True)
                n_failures += 1
                continue

            exp_keys.extend(["critic"])
            answer_json_critic = self.__parse_JSON_output(answer, expected_keys=exp_keys, verbose=verbose)

            if answer_json_critic is None:
                n_failures += 1
                continue

            answers_critic[id] = {}
            paper_info_critic = {"id": id}

            for feat in answer_json_critic.keys():
                value = answer_json_critic[feat]
                if feat != "review" and feat != "decision" and feat != "critic":
                    value = answer_json_critic[feat]
                    if not type(value) is int:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not an integer. Got answer: {value}")
                        break
                    elif value < 1 or value > 9:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not between 1 and 9. Got answer: {value}")
                        break
                    else:
                        paper_info_critic[feat] = value
                elif feat == "decision":
                    value = answer_json_critic[feat]
                    if not type(value) is str:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not a string. Got answer: {value}")
                        break
                    value = value.lower().strip()
                    if value not in [labels_text["positive"], labels_text["negative"]]:
                        print(f"[WARNING] decision for paper {id} is not valid: {value}. Set to '{labels_text['negative']}' by default.")
                        value = labels_text["negative"]
                answers_critic[id][feat] = value

            if len(answers_critic[id]) != len(exp_keys):
                # not all features have correctly been generated
                del answers_critic[id]
                if verbose > 1:
                    print(f"[FAIL] [CRITIC] Skipping paper {id} because of missing feature(s)", flush=True)
                    continue
            
            result_table_critic.append(paper_info_critic)

            # if verbose > 1:
            #     print(f"Paper {id} [{i}/{len(papers)}] - [CRITIC] Got answer:\n{json.dumps(answer_json_critic, indent=4)}")

        # save both tables
        table_df_reviewer = pd.DataFrame(result_table_reviewer)
        table_df_critic = pd.DataFrame(result_table_critic)

        if save_filename is not None:
            save_filename = save_filename[:-5] if save_filename.endswith(".json") else save_filename
            with open(f"{save_filename}_reviewer.json", "w") as f:
                json.dump(answers_reviewer, f, indent=4)
            with open(f"{save_filename}_critic.json", "w") as f:
                json.dump(answers_critic, f, indent=4)
            if verbose > 0:
                print(f"Answers saved to {save_filename}_[reviewer/critic]", flush=False)
        
        if save_filename_df is not None:
            save_filename_df = save_filename_df[:-4] if save_filename_df.endswith(".csv") else save_filename_df
            table_df_reviewer.to_csv(f"{save_filename_df}_reviewer.csv", index=False)
            table_df_critic.to_csv(f"{save_filename_df}_critic.csv", index=False)
            if verbose > 0:
                print(f"Tables saved to {save_filename_df}_[reviewer/critic].csv", flush=False)

        return table_df_critic


    def populate_table_grading_direct_generic(self,
                                              df: pd.DataFrame,
                                              col_text: str,
                                              system_prompt: str,
                                              user_prompt: str,
                                              labels_text: dict = {"positive": "positive", "negative": "negative"},
                                              table_domain: dict = None,
                                              save_filename: str = None,
                                              save_filename_df: str = None,
                                              verbose: int = 2
                                              ):
        """
        Uses the grading direct approach to generate a table for a text classification dataset.

        Parameters
        ----------
        df : pd.DataFrame
            The dataframe containing the texts to classify. Must contain a column "id" with unique identifiers for each text.
        col_text : str
            The name of the column containing the texts.
        system_prompt : str
            The system prompt to use for the LLM.
        user_prompt : str
            The user prompt to use for the LLM.
        labels_text : dict, default={"positive": "positive", "negative": "negative"}
            A dictionary mapping the positive and negative labels to their representation in text. For example: {"positive": "spam", "negative": "not spam"}
        table_domain : dict, default=None
            A dictionary containing the features names as keys and the possible values for each feature as values with description of the feature.
            Defines the domain of the table. No other values than the ones in the domain should be generated.
            If None, use the domain defined in the object (obtained from features and values extraction functions).
        save_filename : str, default=None
            If provided, save the extracted values with the reasoning to this file in JSON format.
        save_filename_df : str, default=None
            If provided, save the extracted values as a pandas DataFrame to this file in CSV format.
        verbose : int, default=2
            The verbosity level. If 0, no output is printed. 1: print only n_failures and progress, 2: print all information.

        Returns
        -------
        pd.DataFrame
            A pandas DataFrame with the features names as columns and the values for each feature extracted from the texts.
        """
        n_failures = 0
        papers = df.reset_index(drop=True, inplace=False)
        result_table = []
        reader = PaperReader()

        answers = {}

        if table_domain is None:
            if self.features_values == {}:
                raise ValueError("table_domain must be provided or generated before values extraction")
            table_domain = self.features_values 

        system_prompt = PROMPTS[system_prompt]  

        # create  list of key names for JSON from the features names
        key_names = ''
        for feat in table_domain.keys():
            key_names += f'"{feat}", '
        key_names = key_names[:-2]  # remove last comma and space

        # create description of the features for the prompt
        features_desc = ''
        for feat in table_domain.keys():
            desc = table_domain[feat]["description"]
            features_desc += f'"- {feat}": {desc}\n'
        features_desc = features_desc[:-1]  # remove last newline

        system_prompt = system_prompt.format(
            features_keys=key_names,
            features_descriptions=features_desc
        )

        for i, row in papers.iterrows():
            id = row["id"]
            text = row[col_text]

            answers[id] = {}
            
            if i % 25 == 0 and verbose > 0:
                print(f"Processing paper {i}/{len(papers)} [id: {id}] ...", flush=True)

            if text is None:
                if verbose > 1:
                    print(f"[FAIL] No summary found for paper {id}. Skipping paper.", flush=True)
                n_failures += 1
                del answers[id]
                continue
            
            paper_info = {"id": id}

            prompt = PROMPTS[user_prompt].format(
                main_text=text,
                features_keys=key_names
            )

            max_new_tokens = 1024
            try:
                tok_prompt = self.llm.tokenizer(prompt)
                tok_system = self.llm.tokenizer(system_prompt)
            except TypeError:
                if verbose > 1:
                    print(f"[FAIL] Error while tokenizing prompt for paper {id}, likely due to invalid characted. Skipping paper.", flush=True)
                n_failures += 1
                del answers[id]
                continue
            if len(tok_prompt['input_ids']) + len(tok_system['input_ids']) + max_new_tokens > self.llm.token_limit:  # take into account all prompts and the answer
                if verbose > 1:
                    print(f"[FAIL] Prompt for paper {id} is too long ({len(tok_prompt['input_ids'])} tokens). Skipping paper.", flush=True)
                n_failures += 1
                del answers[id]
                continue

            try:
                answer = self.llm.generate_text(
                    prompt_history=[{"role": "system", "content": system_prompt},
                                    {"role": "user", "content": prompt}],
                    max_new_tokens=max_new_tokens,
                    temperature=0.7,
                    do_sample=True
                )
            except OutOfMemoryError:
                if verbose > 1:
                    print(f"[FAIL] Out of memory error while generating text for paper {id}. Skipping paper.", flush=True)
                n_failures += 1
                del answers[id]
                continue

            exp_keys = ["review"]
            exp_keys.extend(table_domain.keys())
            exp_keys.extend(["decision"])
            answer_json = self.__parse_JSON_output(answer, expected_keys=exp_keys, verbose=verbose)

            if answer_json is None:
                n_failures += 1
                del answers[id]
                continue
            for feat in answer_json.keys():
                value = answer_json[feat]
                if feat != "review" and feat != "decision":
                    value = answer_json[feat]
                    if not type(value) is int:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not an integer. Got answer: {value}")
                        break
                    elif value < 1 or value > 9:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not between 1 and 9. Got answer: {value}")
                        break
                    else:
                        paper_info[feat] = value
                elif feat == "decision":
                    value = answer_json[feat]
                    if not type(value) is str:
                        n_failures += 1
                        if verbose > 1:
                            print(f"[FAIL] Failed to extract value for feature {feat} for paper {id}. Value is not a string. Got answer: {value}")
                        break
                    value = value.lower().strip()
                    if value not in [labels_text["positive"], labels_text["negative"]]:
                        print(f"[WARNING] decision for paper {id} is not valid: {value}. Set to '{labels_text['negative']}' by default.")
                        value = labels_text["negative"]
                answers[id][feat] = value
            
            if len(answers[id]) != len(exp_keys):
                # not all features have correctly been generated
                del answers[id]
                if verbose > 1:
                    print(f"[FAIL] Skipping paper {id} because of missing feature(s)", flush=True)
                    continue

            result_table.append(paper_info)

            # if verbose > 1:
            #     print(f"Paper {id} [{i}/{len(papers)}] - Got answer:\n{json.dumps(answer_json, indent=4)}")

        table_df = pd.DataFrame(result_table)

        if verbose > 0:
            print(f"[SUMMARY] Obtained values for {len(table_df)} papers (/ {len(papers)} total papers).")
            print(f"[SUMMARY] Number of failures: {n_failures}", flush=False)

        if save_filename is not None:
            save_filename = save_filename[:-5] if save_filename.endswith(".json") else save_filename
            with open(f"{save_filename}.json", "w") as f:
                json.dump(answers, f, indent=4)
            if verbose > 0:
                print(f"Answers saved to {save_filename}", flush=False)

        if save_filename_df is not None:
            table_df.to_csv(save_filename_df, index=False)
            if verbose > 0:
                print(f"Table saved to {save_filename_df}.csv", flush=False)
        return table_df
