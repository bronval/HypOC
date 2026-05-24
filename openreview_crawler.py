
#######################################
#
# Download pdf files and some metadata from OpenReview
#
#######################################

import os
import openreview
import pandas as pd
import requests


class ORCrawler:

    def __init__(self, conference_id: str, save_dir: str):
        """
        Instantiates the ORCrawler class.

        Parameters
        ----------
            conference_id : str
                            The id of the conference on OpenReview., e.g. 'ICLR.cc/2025/Conference'
            save_dir : str
                       The directory where the papers will be saved.
        """
        self.client = openreview.api.OpenReviewClient(baseurl='https://api2.openreview.net')
        self.conference_id = conference_id
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        self.group_setting = self.client.get_group(conference_id).content

        # for setting in self.group_setting:
        #     if "id" in setting:
        #         print(f"{setting:<50s}: {self.group_setting[setting]['value']}")


    def __get_review_scores(self, note, categories=["soundness", "presentation", "contribution", "rating"]):
        scores = {}
        for cat in categories:
            scores[cat] = []
        for reply in note.details["replies"]:
            if "summary" in reply["content"]:
                for cat in categories:
                    if cat in reply["content"]:
                        value = reply["content"][cat]["value"]
                        if type(value) == str:
                            value = int(value.strip().split(" ")[0].strip(":"))
                        scores[cat].append(value)
        return scores
    

    def __get_decision(self, note):
        n_replies = len(note.details["replies"])
        for idx_reply in range(n_replies):
            if "decision" in note.details["replies"][idx_reply]["content"]:
                value = note.details["replies"][idx_reply]["content"]["decision"]["value"].lower()
                if "accept" in value:
                    return "accepted"
                else:
                    return "rejected"
        return None
        

    def __is_strong_decision(self, review_scores, threshold_reject: float = 4.0, threshold_accept: float = 7.0, rating_column: str = "rating"):
        mean_rating = sum(review_scores[rating_column]) / len(review_scores[rating_column])
        if mean_rating < threshold_reject or mean_rating > threshold_accept:
            return True
        return False


    def download_papers(self, n_papers: int = 1000,
                        only_strong_decisions: bool = True,
                        threshold_reject: float = 4.0,
                        threshold_accept: float = 7.0,
                        review_categories: list = ["soundness", "presentation", "contribution", "rating"],
                        rating_column: str = "rating",
                        limit_accept: int = None,
                        limit_reject: int = None) -> pd.DataFrame:
        """
        Downlads the papers from OpenReview along with their metadata (id, decision, title).
        Saves the papers in the specified directory.

        Returns a pandas dataframe with the metadata of the downloaded papers
        
        Parameters
        ----------
        n_papers : int
                   The number of papers to download. Between 0 and 1000 by OpenReview API.
        only_strong_decisions : bool
                    If True, only papers with very low or very high ratings are considered (equivalent to strong reject and strong accept).
        threshold_reject : float
                    The threshold below which a paper is considered strongly rejected. Default is 4.0.
        threshold_accept : float
                    The threshold above which a paper is considered strongly accepted. Default is 7.0.
        review_categories : list
                    The categories of the reviews to download. Default is ["soundness", "presentation", "contribution", "rating"].
        rating_column : str
                    The column name for the rating in the review_categories list. Default is "rating".
        limit_accept : int
                    The maximum number of accepted papers to download. If None, all accepted papers are downloaded.
        limit_reject : int
                    The maximum number of rejected papers to download. If None, all rejected papers are downloaded.

        Returns
        -------
        pd.DataFrame
            A dataframe with the metadata of the downloaded papers.
        """
        counter = {"accepted": 0, "rejected": 0, "ignored": 0, "not_strong": 0}
        all_metadata = []
        n_downloaded = 0
        n_download_round = 0
        submissions = [0]
        offset = 0

        while n_downloaded < n_papers and len(submissions) > 0:
            limit = 1000
            if n_downloaded + limit > n_papers:
                limit = n_papers - n_downloaded
            submissions = self.client.get_notes(invitation=f'{self.conference_id}/-/{self.group_setting["submission_name"]["value"]}',
                                                limit=limit,
                                                offset=offset,
                                                details="replies")
  
            for i, note in enumerate(submissions):
                # get metadata
                id = note.id
                title = note.content['title']["value"]
                abstract = note.content['abstract']["value"]
                pdf_url = f"https://openreview.net/pdf?id={id}"

                # get decision
                decision = self.__get_decision(note)
                if decision is None:
                    # print(f"Note {id} has no decision, skipping", flush=True)
                    counter["ignored"] += 1
                    continue
                if limit_accept is not None:
                    if decision == "accepted" and counter["accepted"] >= limit_accept:
                        counter["ignored"] += 1
                        continue
                if limit_reject is not None:
                    if decision == "rejected" and counter["rejected"] >= limit_reject:
                        counter["ignored"] += 1
                        continue


                # get the review scores for the paper
                review_scores = self.__get_review_scores(note, categories=review_categories)

                # check for filtering based on ratings
                if only_strong_decisions:
                    if not self.__is_strong_decision(review_scores, threshold_reject=threshold_reject, threshold_accept=threshold_accept, rating_column=rating_column):
                        # print(f"Note {id} has no strong decision, skipping", flush=True)
                        counter["ignored"] += 1
                        counter["not_strong"] += 1
                        continue

                # get pdf file
                pdf_filename = f"paper_{id}.pdf"
                if not os.path.exists(os.path.join(self.save_dir, f"paper_{id}.pdf")):
                    try:
                        pdf_bytes = self.client.get_pdf(id, is_reference=False)
                    except openreview.OpenReviewException as e:
                        print(f"Error with openreview API, skipping document {id}", flush=True)
                        continue
                    except requests.exceptions.RequestException as e:
                        print(f"Error while getting pdf file, skipping document {id}", flush=True)
                        continue
                    with open(f"{self.save_dir}/{pdf_filename}", 'wb') as f:
                        f.write(pdf_bytes)

                # add metadata to the list
                metadata = {
                    "id": id,
                    "title": title,
                    "pdf_filename": pdf_filename,
                    "decision": decision,
                    "pdf_url": pdf_url,
                }
                counter[decision] += 1
                for cat in review_categories:
                    metadata[cat] = review_scores[cat]
                metadata["abstract"] = abstract
                all_metadata.append(metadata)

            n_downloaded = len(all_metadata)
            print(f"iter {n_download_round}: downloaded {n_downloaded} / {n_papers} papers  (limit={limit}, offset={offset})", flush=True)
            n_download_round += 1
            offset += len(submissions)

        print((f"Downloaded {counter['accepted'] + counter['rejected']} / {n_papers} papers ({counter['ignored']} ignored)"))
        print(f"Accepted: {counter['accepted']}")
        print(f"Rejected: {counter['rejected']}")
        print(f"counter: {counter}")

        df = pd.DataFrame(all_metadata)
        return df






if __name__ == "__main__":

    crawler = ORCrawler(conference_id='ICLR.cc/2026/Conference', save_dir='iclr26_papers')      # ICLR
    # crawler = ORCrawler(conference_id='ICML.cc/2025/Conference', save_dir='icml25_papers')      # ICML
    # crawler = ORCrawler(conference_id='NeurIPS.cc/2025/Conference', save_dir='neurips25_papers')# NeurIPS

    review_categories = ["soundness", "presentation", "contribution", "rating"]                 # ICLR
    # review_categories = ["overall_recommendation"]                                              # ICML
    # review_categories = ["quality", "clarity", "significance", "originality", "rating"]         # NeurIPS


    df = crawler.download_papers(n_papers=1000, only_strong_decisions=False,
                                 threshold_reject=4, threshold_accept=6.5,  # ICLR: 4, 7; ICML: 3.0, 4.0; NeurIPS: 2.3, 3.7; ICLR26: 4.0, 6.5
                                 review_categories=review_categories,
                                 limit_accept=850,
                                 limit_reject=750,
                                #  rating_column="overall_recommendation",  # ICML
                                 rating_column="rating")
    
    # df = crawler.download_papers(n_papers=1000, only_strong_decisions=False,
    #                              review_categories=review_categories,
    #                              limit_accept=850)

    df.to_csv("iclr26_papers_soft.csv", index=False)
