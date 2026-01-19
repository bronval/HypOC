# HypOC: Hypothetical Output Conditioned Prompting for Classification
---
This repository contains the implementation and results for the HypOC paper submitted at IJCAI 2026.

---

## Folders:

- evaluations: contains all the metrics for each case of each conference presented in the paper
- conf_papers: contains the pdf of the papers submitted at the conference "conf"
- plots: contains all the plots created from the evaluations and presented in the paper
- results: contains all the generated scores for each case of each conference

---

## Files:
- analyse_critic: utility file to analyse the swaps of the judge approach
- classification.py: contains the functions to classify the generated scores
- evaluation.py: runs the full evaluation of the given case
- llm_handler.py: utility file to use various LLMs
- llms_infos.py: contains the needed information to use an LLM in the llm_handler.py file
- main.py: main file, runs the HypOC method
- openreview_crawler.py: used to download the papers from OpenReview using the API
- pdf_reader.py: contains the functions to read the PDF downloaded by OpenReview
- plots.py: contains the functions to create the plots presented in the paper
- prompts.py: contains all the prompts used for all approaches
- requirements.txt: contains the list of packages needed to run the method
- table_generation: contains the functions to generate the scores with each method
- utils.py: contains utility functions used to run the method

All csv files contains the information for the conferences or other benchmarks.

The PDFs to evaluate with the method can be downloaded by using the file openreview_crawler.py, as they were too many files to upload them properly on GitHub. Once the repository is public, a link to a drive will be given to access the papers used in the experiments of the papers.

