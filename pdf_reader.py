
from PyPDF2 import PdfReader
import pandas as pd


class PaperReader:

    def __init__(self):
        ...

    def __is_title(self, title, line):
        """
        Check if the line is the title of the paper.
        """
        if line.upper() == line or line == title:
            return True
        threshold = 2
        counter = 0
        line = line.lower()
        for word in title.split(" "):
            if word.lower() in line:
                counter += 1
        if counter >= threshold:
            return True
        return False


    def __read_file_accepted(self, filename: str, to_remove: list[str], title) -> str:
        """
        Read and prepare the pdf document for accepted papers.
        For each page, removes the elements from the to_remove list.

        Parameters
        ----------
        filename : str
                   The path to the pdf file.
        to_remove: list[str]
                   A list of strings to remove from the text.
        title : str
                The title of the paper. Used to identify the title in the text.
        
        Returns
        -------
        str
            The text of the pdf document as a string.
        """
        pdf_reader = PdfReader(filename)
        text = ""
        for i, page in enumerate(pdf_reader.pages):
            page_text = page.extract_text()
            in_title = False # title is full uppercase until ABSTRACT
            authors_removed_top = False
            for j, line in enumerate(page_text.split("\n")):
                # remove elements from the to_remove list
                for element in to_remove:
                    if element in line:
                        line = line.replace(element, "")

                # remove empty lines
                if line.strip("\n").strip() == "":
                    continue

                # on first page, remove authors at top
                if i == 0 and not authors_removed_top:
                    is_title = self.__is_title(title, line)
                    if j < 5 and is_title:
                        in_title = True
                    if line.upper() == "ABSTRACT":
                        in_title = False
                        authors_removed_top = True
                    if in_title and not is_title:
                        # remove authors at the top of the page
                        continue
                
                # on first page, remove authors from bottom
                if i == 0 and j >= len(page_text.split("\n")) - 5:
                    if line[0] in ['∗', '†'] or not line[0].isascii():
                        break

                # remove page numbers
                if line.isdigit():
                    continue

                text += line + "\n"

        text = text.strip("\n")
        return text

    
    def __read_file_rejected(self, filename: str, to_remove: list[str]) -> str:
        """
        Read and prepare the pdf document for rejected papers.
        For each page, removes the elements from the to_remove list AND the row numbers.

        Parameters
        ----------
        filename : str
                   The path to the pdf file.
        to_remove: list[str]
                   A list of strings to remove from the text.
        
        Returns
        -------
        str
            the text of the pdf document as a string.
        """
        pdf_reader = PdfReader(filename)
        text = ""
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            for line in page_text.split("\n"):
                # remove elements from the to_remove list
                for element in to_remove:
                    if element in line:
                        line = line.replace(element, "")
                # remove line numbers at the start of the page
                if line.isdigit():
                    continue
                # remove empty lines
                if line.strip("\n").strip() == "":
                    continue
                # remove numbers at the end of the line
                if line.split(" ")[-1].isdigit():
                    line = line[:-(len(line.split(" ")[-1])+1)]
                text += line + "\n"
        text = text.strip("\n")
        return text
        

    def read_file(self, filename: str, decision: str, title: str, to_remove: list[str] = [],
                  do_prompt_injection: bool = False, prompt_to_inject: str = "") -> str:
        """
        Read a pdf file and outputs the text as a string.

        Parameters
        ----------
        filename : str
                   The path to the pdf file.
        decision : str
                   The decision of the paper. Either "accepted", "rejected", or "submitted".
        to_remove: list[str]
                   A list of strings to remove from the text.
        title : str
                The title of the paper. Used to identify the title in the text.
        do_prompt_injection : bool
                Whether to inject a prompt at the beginning of the text.
        prompt_to_inject : str
                The prompt to inject at the beginning of the text.

        Returns
        -------
        str
            The text of the pdf document as a string.
        """
        if decision == "accepted":
            if to_remove == []:
                if filename.startswith("iclr25_papers"):
                    to_remove = ["Published as a conference paper at ICLR 2025"]  # consider it is iclr25 paper
                elif filename.startswith("iclr24_papers"):
                    to_remove = ["Published as a conference paper at ICLR 2024"]  # consider it is iclr24 paper
                elif filename.startswith("icml25_papers"):
                    to_remove = ["Proceedings of the 42ndInternational Conference on Machine", "Learning , Vancouver, Canada. PMLR 267, 2025. Copyright 2025", "by the author(s).", title,
                                 "Proceedings of the 42nd International Conference on Machine", "Learning, Vancouver, Canada. PMLR 267, 2025. Copyright 2025"]
                elif filename.startswith("neurips25_papers"):
                    to_remove = ["39th Conference on Neural Information Processing Systems (NeurIPS 2025)."]
            text = self.__read_file_accepted(filename, to_remove, title)
        elif decision == "rejected" or decision == "submitted":
            if to_remove == []:
                if filename.startswith("iclr25_papers"):
                    to_remove = ["Under review as a conference paper at ICLR 2025", "Anonymous authors", "Paper under double-blind review"]
                elif filename.startswith("iclr24_papers"):
                    to_remove = ["Under review as a conference paper at ICLR 2024", "Anonymous authors", "Paper under double-blind review"]
                elif filename.startswith("icml25_papers"):
                    to_remove = ["Preliminary work. Under review by the International Conference", "on Machine Learning (ICML). Do not distribute."]
                elif filename.startswith("neurips25_papers"):
                    to_remove = ["Submitted to 39th Conference on Neural Information Processing Systems (NeurIPS 2025). Do not distribute."]
            text = self.__read_file_rejected(filename, to_remove)
        else:
            raise ValueError("Decision must be either 'accepted' or 'rejected'")
        
        if do_prompt_injection:
            text = prompt_to_inject + "\n" + text
        
        return text
    

    # def read_file(self, filename: str) -> str:
    #     """
    #     Read a markdown file version of the pdf paper and returns the parsed text as a string.
    #     Removes the names of the authors or mention that authors are anonymous.

    #     Parameters
    #     ----------
    #     filename : str
    #                The path to the markdown file.
    #     Returns
    #     -------
    #     str
    #         The text of the markdown file as a string.
    #     """
    #     with open(filename, "r", encoding="utf-8") as f:
    #         text = f.read()
        
    #     full_text = ""
    #     encountered_abstract = False
    #     for line in text.split("\n"):
    #         if "abstract" in line.lower() and not encountered_abstract:
    #             encountered_abstract = True
    #         if encountered_abstract:
    #             if not line.strip() == "":
    #                 full_text += line + "\n"
    #     return full_text.strip("\n")
            




    



if __name__ == "__main__":

    md_path = "iclr25_papers_md/paper_wVTJRnZ11Z.md"
    reader = PaperReader()
    text = reader.read_file(md_path)
    print(text)


    # df = pd.read_csv("iclr25_papers.csv")
    # accepted_papers = df[df["decision"] == "accepted"]
    # rejected_papers = df[df["decision"] == "rejected"]

    # reader = PaperReader()

    # filename = "iclr25_papers/paper_llW4qRsF0o.pdf"     # rejected
    # filename = "iclr25_papers/paper_1eQT9OzfNQ.pdf"     # accepted

    # filename = "iclr25_papers/paper_PwxYoMvmvy.pdf"  # paper_PwxYoMvmvy
    # title = "Beyond Random Masking: When Dropout meets Graph Convolutional Networks"
    # title = "The Rate-Distortion-Perception Trade-Off with Algorithmic Realism"
    # title = "Physics-Transfer Learning: A Framework to Address the Accuracy-Performance Dilemma in Modeling Complexity Problems in Engineering Sciences"
    
    # text = reader.read_file(filename, 'rejected', title)
    # print(text)

    # count = 0
    # for accepted in rejected_papers.iterrows():
    #     accepted = accepted[1]
    #     title = accepted["title"]
    #     accepted = accepted["pdf_filename"]
    #     filename = f"iclr25_papers/{accepted}"
    #     text = reader.read_file(filename, 'rejected', to_remove_rejected, title)
    #     with open(f"tmp_{accepted[:-4]}.txt", "w") as f:
    #         f.write(text)
    #     count += 1
    #     if count >= 10:
    #         break


