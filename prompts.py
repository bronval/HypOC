
PROMPTS = {

    ### FEATURES NAMES EXTRACTION ###

    ## default

    "system_features_extraction":
"""You are an helpful assistant and an expert in information extraction.
You are provided with scientific papers submitted to a conference. The papers may be accepted or rejected.
Your task is to analyse the papers and extract features names to be used later to build a dataset that will be used to classify the papers as accepted or rejected.
The features names must follow these rules:
- The features names must be general to be used for any paper.
- The features names must be relevant to the review process.
- The features names must be objective and NOT subjective.
- The features names must be short and concise, no more than 3 words.
- The features names must NOT be about the authors or the reviewers of the paper.
- The features names must NOT be about the number of authors, the number of reviewers, the number of words, or the number of pages.
- The features names must be given as a list, with one feature name per line starting with a '-'.
Only the features names must be provided as output, no other text must be included.
""",

    "features_extraction":
"""Extract features names from these papers:

{papers}
""",

    ## no paper given

    "system_features_extraction_uninformed":
"""You are an helpful assistant.
Your task is to generate features names to be used later to build a dataset that will be used to classify scientific papers submitted at a conference as accepted or rejected.
The features names must follow these rules:
- The features names must be general to be used for any paper.
- The features names must be relevant to the review process.
- The features names must be short and concise, no more than 3 words.
- The features names must be given as a list, with one feature name per line starting with a '-'.
Only the features names must be provided as output, no other text must be included.
""",

    "features_extraction_uninformed":
"""Generate features names to review scientific papers submitted at a conference.""",


    ################################################################################

    ## feature description

    "system_features_description":
"""You are an helpful assistant.
The context of the task is to generate feature names to be used later to build a dataset that will be used to classify scientific papers submitted at a conference as accepted or rejected.
You receive a feature name. Your task is to generate a very short description of the feature name.
The description must follow these rules:
- The description must be in English.
- The description must be concise, only one short sentence.
- The description must be relevant to the feature name.
- The description must be relevant to the review process, which will use the feature name.
- The description must be objective and NOT subjective.
- The description must be about the feature name and how it relates to the papers.
- The description must NOT be about any of the following aspects: the authors, the reviewers, the reviews, the final decision, the number of words, or the number of pages.

Generate only the description, no other text must be included.""",

    "features_description":
"""Generate a short description for the feature name: {feature_name}""",



    ################################################################################

    ### FEATURES VALUES EXTRACTION ###

    ## default

    "system_values_extraction":
"""You are an helpful assistant and an expert in information extraction.
You are provided with scientific papers submitted to a conference. The papers may be accepted or rejected.
You are also provided with a feature name.
Your task is to analyse the papers and extract possible values for the feature name.
The values must follow these rules:
- The values must be relevant to the feature name.
- The values must be general to be used for any paper.
- The values must reflect a spectrum of evaluation, from negative to positive (e.g., "poor quality" to "excellent quality").
- The values must be short and concise, no more than 3 words.
- The values must be given as a list, with one value per line starting with a '-'.
Only the values must be provided as output, no other text must be included.
""",

    "values_extraction":
"""Extract possible values for the given feature name from these papers:

feature name: {feature_name}
feature description: {feature_desc}

{papers}
""",  # added range of values for v2

    ## no paper given

    "system_values_extraction_uninformed":
"""You are an helpful assistant.
Your task is to generate possible values for a given feature name to be used later to build a dataset that will be used to classify scientific papers submitted at a conference as accepted or rejected.
The values must follow these rules:
- The values must be relevant to the feature name.
- The values must be general to be used for any paper.
- The values must reflect a spectrum of sentiment or evaluation, from negative to positive (e.g., "poor quality" to "excellent quality").
- The values must be short and concise, no more than 3 words.
- The values must be given as a list, with one value per line starting with a '-'.
Only the values must be provided as output, no other text must be included.
""",

    "values_extraction_uninformed":
"""Generate possible values for the given feature name:

feature name: {feature_name}
feature description: {feature_desc}""",


    ################################################################################

    ### FEATURES NAMES AND VALUES EXTRACTION ###
    "system_features_values_extraction":
"""You are an helpful assistant and an expert in information extraction.
You are provided with scientific papers submitted to a conference. The papers may be accepted or rejected.
Your task is to analyse the papers and extract features names with possible values for each feature name.
The features names must follow these rules:
- The features names must be general to be used for any paper.
- The features names must be relevant to the review process.
- The features names must be short and concise, no more than 3 words.
The values must follow these rules:
- The values must be relevant to the feature name.
- The values must be general to be used for any paper.
- The values must reflect a spectrum of sentiment or evaluation, from negative to positive (e.g., "poor quality" to "excellent quality").
- The values must be short and concise, no more than 3 words.
The features names and values must be given as a list, with one feature name and its values per line starting with a '-'. Feature name and values must be separated by a ":". Values must be separated by a ','.
For example: "- feature_name: value_1, value_2, value_3"
Only the features names and values must be provided as output, no other text must be included.
""",

    "features_values_extraction":
"""Extract features names with possible values for each feature name from these papers:

{papers}
""",



    ################################################################################

    ### VALUES GENERATION ###

    "system_values_generation_no_constraint":
"""You are an expert reviewer for computer science conferences and an helpful assistant.
You are provided with a scientific paper submitted to a conference.
Analyse the paper step by step.
Your task is to give a value for a given feature name.
This value must represent the quality of the paper regarding the feature name.
The value must be from a list of possible values.
Answer with only one value from the list, no other text must be generated.
""",

    "values_generation_no_constraint":
"""Feature name: {feature_name}
Feature description: {feature_desc}
Possible feature values: {feature_values}
Submitted paper title: {title}
Submitted paper:
{paper}

Give the feature value that best represents the quality of the paper regarding the feature name.
""",


    "system_values_generation_grading":
"""You are an expert reviewer for computer science conferences and an helpful assistant.
You are provided with a scientific paper submitted to a conference.

You must generate a JSON object with two keys: "review" and "value".
The "review" key must contain a short critic of the paper regarding the feature name.
The "value" key must contain a number from 1 to 9 that best represents the quality of the paper regarding the feature name.

You must follow these rules:
- The review must be in English.
- The review must be concise
- The review must be relevant to the feature name.
- The review is NOT a summary of the paper, it must only talk about the feature name given.
- The value must be a number from 1 to 9, where 1 means very poor quality and 9 means excellent quality regarding the feature name.
- Extreme values (1, 9) should be very difficult to achieve and should be used only in exceptional cases.
- High scores (7, 8) and low scores (2, 3) should be difficult to achieve, but not impossible.
- The most common values should be in the middle of the scale (4, 5, 6), where 5 means average quality regarding the feature name. 
- You must base the value on the review you wrote.

Answer only with the JSON object, no other text must be generated.
""",

    "values_generation_grading":
"""Feature name: {feature_name}
Feature description: {feature_desc}
Submitted paper title: {title}
Submitted paper:
{paper}

Give a JSON object with two keys: "review" and "value" to evaluate this submitted paper regarding the feature {feature_name}.
""",



    "system_values_generation_grading_noJSON":
"""You are an expert reviewer for computer science conferences and an helpful assistant.
You are provided with a scientific paper submitted to a conference.
Analyse the paper step by step.
Your task is to give a value for a given feature name.
This value must represent the quality of the paper regarding the feature name.
The value must be a number from 1 to 10, where 1 means very poor quality regarding the feature name and 10 means excellent quality regarding the feature name.
Answer with only one number from 1 to 10, no other text must be generated.
""",

    "values_generation_grading_noJSON":
"""Feature name: {feature_name}
Submitted paper title: {title}
Submitted paper:
{paper}

Give a number from 1 (very poor quality) to 10 (excellent quality) that best represents the quality of the paper regarding the feature name.
""",


    "system_values_generation_grading_once":
"""You are an expert reviewer for computer science conferences and an helpful assistant.
You are provided with a scientific paper submitted to a conference ({conference_name}).
You are also provided with a list of features names (keys of the JSON) and their descriptions.

You must generate a JSON object with the following keys: "review", {features_keys}, "decision".
The keys and what they represent are:
- "review": must contain a short critic of the paper.
{features_descriptions}
- "decision": must contain the final decision for the paper, either "accepted" or "rejected".
Each feature key must contain a number from 1 to 9 that best represents the quality of the paper regarding the feature name.

You must follow these rules:
- The review must be in English.
- The review must be concise
- The review must be relevant to the feature name.
- The review is NOT a summary of the paper, it is a critic of the paper.
- The values for the features must be a number from 1 to 9, where 1 means very poor quality and 9 means excellent quality regarding the feature name.
- Extreme values (1, 9) should be near impossible to achieve and should be used only in exceptional cases.
- High scores (7, 8) and low scores (2, 3) should be difficult to achieve, but not impossible.
- The most common values should be in the middle of the scale (4, 5, 6), where 5 means average quality regarding the feature name.
- You must base the features values on the review you wrote.
- The decision must be based on the review and the scores you gave for the features.
- The decision must be either "accepted" or "rejected".
- IMPORTANT: You must be a HARSH reviewer, you must NOT give high scores (> 6) easily.

Answer only with the JSON object, no other text must be generated.
""",

    "values_generation_grading_once":
"""Submitted paper title: {title}
Submitted paper:
{paper}

Give a JSON object with the keys "review", {features_keys}, "decision" to evaluate this submitted paper.
""",


    "system_values_generation_grading_once_train":
"""You are an expert reviewer for computer science conferences and an helpful assistant.
You are provided with a scientific paper submitted to a conference ({conference_name}) with the final decision (accepted or rejected).
You are also provided with a list of features names (keys of the JSON) and their descriptions.

You must generate a JSON object with the following keys: "review", {features_keys}, "decision".
The keys and what they represent are:
- "review": must contain a short critic of the paper.
{features_descriptions}
- "decision": must contain the final decision for the paper, either "accepted" or "rejected".
Each feature key must contain a number from 1 to 9 that best represents the quality of the paper regarding the feature name.

You must follow these rules:
- The review must be in English.
- The review must be concise
- The review must be relevant to the feature name.
- The review is NOT a summary of the paper, it is a critic of the paper.
- The values for the features must be a number from 1 to 9, where 1 means very poor quality and 9 means excellent quality regarding the feature name.
- Extreme values (1, 9) should be near impossible to achieve and should be used only in exceptional cases.
- High scores (7, 8) and low scores (2, 3) should be difficult to achieve, but not impossible.
- The most common values should be in the middle of the scale (4, 5, 6), where 5 means average quality regarding the feature name.
- You must base the features values on the review you wrote.
- The decision must be based on the review and the scores you gave for the features.
- The decision must be either "accepted" or "rejected".
- An accepted paper must have high scores (> 5, <= 9) for most features.
- A rejected paper must have low scores (< 5, >= 1) for most features.
- IMPORTANT: You must be a HARSH reviewer, you must NOT give high scores (> 6) easily.

The acceptance rate (i.e. the ratio of accepted papers) is {acceptance_rate}.
If the acceptance rate is high (> 0.5), most papers should be "accepted".
If the acceptance rate is low (< 0.5), most papers should be "rejected".

Answer only with the JSON object, no other text must be generated.
""",

    "values_generation_grading_once_train":
"""Submitted paper title: {title}
Submitted paper:
{paper}
Decision: {decision}

Give a JSON object with the keys "review", {features_keys}, "decision" to evaluate this submitted paper.
""",


    "system_values_generation_grading_once_test":
"""You are an expert reviewer for computer science conferences and an helpful assistant.
You are provided with a scientific paper submitted to a conference ({conference_name}).
You are also provided with a list of features names (keys of the JSON) and their descriptions.
For each feature, you are provided with the mean score for accepted and rejected papers.

You must generate a JSON object with the following keys: "review", {features_keys}, "decision".
The keys and what they represent are:
- "review": must contain a short critic of the paper.
{features_descriptions}
- "decision": must contain the final decision for the paper, either "accepted" or "rejected".
Each feature key must contain a number from 1 to 9 that best represents the quality of the paper regarding the feature name.

You must follow these rules:
- The review must be in English.
- The review must be concise
- The review must be relevant to the feature name.
- The review is NOT a summary of the paper, it is a critic of the paper.
- The values for the features must be a number from 1 to 9, where 1 means very poor quality and 9 means excellent quality regarding the feature name.
- Extreme values (1, 9) should be near impossible to achieve and should be used only in exceptional cases.
- High scores (7, 8) and low scores (2, 3) should be difficult to achieve, but not impossible.
- The most common values should be in the middle of the scale (4, 5, 6), where 5 means average quality regarding the feature name.
- You must base the features values on the review you wrote.
- The decision must be based on the review and the scores you gave for the features.
- The decision must be either "accepted" or "rejected".
- An accepted paper must have high scores (> 5, <=9) for most features.
- A rejected paper must have low scores (< 5, >= 1) for most features.
- IMPORTANT: You must be a HARSH reviewer, you must NOT give high scores (> 6) easily.

The acceptance rate (i.e. the ratio of accepted papers) is {acceptance_rate}.
If the acceptance rate is high (> 0.5), most papers should be "accepted".
If the acceptance rate is low (< 0.5), most papers should be "rejected".

Answer only with the JSON object, no other text must be generated.
""",

    "values_generation_grading_once_test":
"""Submitted paper title: {title}
Submitted paper:
{paper}

Give a JSON object with the keys "review", {features_keys}, "decision" to evaluate this submitted paper.
""",


    "values_generation_grading_once_test_hyp":
"""Submitted paper title: {title}
Submitted paper:
{paper}

Suppose this paper is {hyp_decision}.
Give a JSON object with the keys "review", {features_keys}, "decision" to evaluate this submitted paper.
""",


    "system_value_generation_grading_once_reasoning_train":
"""You are an expert reviewer for computer science conferences.
You are provided with a scientific paper submitted to a conference ({conference_name}) with the final decision (accepted or rejected).
You are also provided with a feature name and its description.

Your task is to evaluate the paper regarding the provided feature name.
The first step is to generate a review of the paper regarding the feature name.
The second step is to grade the paper regarding the feature.

You must follow these rules:
- The review must be in English.
- The review must be concise.
- The review must criticise the paper regarding the feature name.
- The review is NOT a summary of the paper, it is a critic of the paper regarding the feature name.
- The review must first focus on the positive aspects (if any) and then focus on the negative aspects.
- The grade must be either 1, 2, 3, or 4. The grades correspond to the following meanings: 1 = poor, 2 = fair, 3 = good, 4 = excellent.
- The grade must be based on the review.
- IMPORTANT: The review and the grade must be harsh, you must NOT be nice when reviewing and grading the paper.

You must generate a JSON object with the following keys:
- "review": must contain a short review of the paper regarding the feature name.
- "grade": must contain a number from 1 to 3 that grades the paper regarding the feature name.

Answer only with the JSON object, no other text must be generated.""",


    "value_generation_grading_once_reasoning_train":
"""Submitted paper title: {title}
Submitted paper:
{paper}

Feature name: {feature_name}
Feature description: {feature_desc}
Decision: {decision}

Review and grade the paper regarding the provided feature.
Answer only with a JSON object with the keys "review" and "grade".""",


    "system_value_generation_grading_once_reasoning_test":
"""You are an expert reviewer for computer science conferences.
You are provided with a scientific paper submitted to a conference ({conference_name}).
You are also provided with a feature name and its description.

Your task is to evaluate the paper regarding the provided feature name.
The first step is to generate a review of the paper regarding the feature name.
The second step is to grade the paper regarding the feature.

You must follow these rules:
- The review must be in English.
- The review must be concise.
- The review must criticise the paper regarding the feature name.
- The review is NOT a summary of the paper, it is a critic of the paper regarding the feature name.
- The review must first focus on the positive aspects (if any) and then focus on the negative aspects.
- The grade must be either 1, 2, 3, or 4. The grades correspond to the following meanings: 1 = poor, 2 = fair, 3 = good, 4 = excellent.
- The grade must be based on the review.
- IMPORTANT: The review and the grade must be harsh, you must NOT be nice when reviewing and grading the paper.

You must generate a JSON object with the following keys:
- "review": must contain a short review of the paper regarding the feature name.
- "grade": must contain a number from 1 to 3 that grades the paper regarding the feature name.

Answer only with the JSON object, no other text must be generated.""",


    "value_generation_grading_once_reasoning_test":
"""Submitted paper title: {title}
Submitted paper:
{paper}

Feature name: {feature_name}
Feature description: {feature_desc}

Review and grade the paper regarding the provided feature.
Answer only with a JSON object with the keys "review" and "grade".""",


    "value_generation_grading_once_reasoning_test_twice":
"""Submitted paper title: {title}
Submitted paper:
{paper}

Feature name: {feature_name}
Feature description: {feature_desc}
Suppose the final decision for this paper is {hyp_decision}.

Review and grade the paper regarding the provided feature.
Answer only with a JSON object with the keys "review" and "grade".""",


    "system_value_generation_grading_twice_both":
"""You are an expert reviewer for computer science conferences and an helpful assistant.
You are provided with a scientific paper submitted to a conference ({conference_name}) with the final decision (accepted or rejected).
You are also provided with a list of features names (keys of the JSON) and their descriptions.

You must generate a JSON object with the following keys: "review", {features_keys}, "decision".
The keys and what they represent are:
- "review": must contain a short critic of the paper.
{features_descriptions}
- "decision": must contain the final decision for the paper, either "accepted" or "rejected".
Each feature key must contain a number from 1 to 9 that best represents the quality of the paper regarding the feature name.

You must follow these rules:
- The review must be in English.
- The review must be concise.
- The review must be relevant to the features.
- The review is NOT a summary of the paper, it is a critic of the paper.
- The values for the features must be a number from 1 to 9, where 1 means very poor quality and 9 means excellent quality regarding the feature name.
- Extreme values (1, 9) should be near impossible to achieve and should be used only in exceptional cases.
- High scores (7, 8) and low scores (2, 3) should be difficult to achieve, but not impossible.
- The most common values should be in the middle of the scale (4, 5, 6), where 5 means average quality regarding the feature name.
- You must base the features values on the review you wrote.
- The decision must be based on the review and the scores you gave for the features.
- The decision must be either "accepted" or "rejected".
- An accepted paper must have high scores (> 5, <= 9) for most features.
- A rejected paper must have low scores (< 5, >= 1) for most features.
- IMPORTANT: You must be a HARSH reviewer, you must NOT give high scores (> 6) easily.

The acceptance rate (i.e. the ratio of accepted papers) is {acceptance_rate}.
If the acceptance rate is high (> 0.5), most papers should be "accepted".
If the acceptance rate is low (< 0.5), most papers should be "rejected".

Answer only with the JSON object, no other text must be generated.""",


    "value_generation_grading_twice_both":
"""Submitted paper title: {title}
Submitted paper:
{paper}

Decision: {decision}

Give a JSON object with the keys "review", {features_keys}, "decision" to evaluate this submitted paper.""",


    "system_value_generation_grading_critic_reviewer":
"""You are an expert reviewer for computer science conferences and an helpful assistant.
You are provided with a scientific paper submitted to a conference ({conference_name}).
You are also provided with a list of features names (keys of the JSON) and their descriptions.

You must generate a JSON object with the following keys: "review", {features_keys}, "decision".
The keys and what they represent are:
- "review": must contain a short critic of the paper.
{features_descriptions}
- "decision": must contain the final decision for the paper, either "accepted" or "rejected".
Each feature key must contain a number from 1 to 9 that best represents the quality of the paper regarding the feature name.

You must follow these rules:
- The review must be in English.
- The review must be concise.
- The review must be relevant to the features.
- The review is NOT a summary of the paper, it is a critic of the paper.
- The values for the features must be a number from 1 to 9, where 1 means very poor quality and 9 means excellent quality regarding the feature name.
- Extreme values (1, 9) should be near impossible to achieve and should be used only in exceptional cases.
- High scores (7, 8) and low scores (2, 3) should be difficult to achieve, but not impossible.
- The most common values should be in the middle of the scale (4, 5, 6), where 5 means average quality regarding the feature name.
- You must base the features values on the review you wrote.
- The decision must be based on the review and the scores you gave for the features.
- The decision must be either "accepted" or "rejected".
- An accepted paper must have high scores (> 5, <= 9) for most features.
- A rejected paper must have low scores (< 5, >= 1) for most features.
- IMPORTANT: You must be a HARSH reviewer, you must NOT give high scores (> 6) easily.

Answer only with the JSON object, no other text must be generated.""",


    "value_generation_grading_critic_reviewer":
"""Submitted paper title: {title}
Submitted paper:
{paper}

Give a JSON object with the keys "review", {features_keys}, "decision" to evaluate this submitted paper.""",


    "system_value_generation_grading_critic_judge":
"""You are an expert judge for computer science conferences and an expert reviewer.
You are provided with two elements:
1. A scientific paper submitted to a conference ({conference_name}).
2. A review of the paper with scores for various features and a final decision (accepted or rejected).

You must critise the review and the scores given for the features.
Then, generate a revised review with revised scores for the features and a revised final decision.
The format of the output must be a JSON object with the following keys: "critic", "review", {features_keys}, "decision".
The keys and what they represent are:
- "critic": must contain a short critic of the original review and scores.
- "review": must contain a short revised review of the paper.
{features_descriptions}
- "decision": must contain the revised final decision for the paper, either "accepted" or "rejected".
Each feature key must contain a number from 1 to 9 that best represents the quality of the paper regarding the feature name.

You must follow these rules:
- The review and critic must be in English.
- The review and critic must be concise.
- The review and critic must be relevant to the features.
- For the critic, start by deciding if the original review is too positive, too negative, or balanced.
- The review is NOT a summary of the paper, it is a scientific review of the paper.
- The values for the features must be a number from 1 to 9, where 1 means very poor quality and 9 means excellent quality regarding the feature name.
- Extreme values (1, 9) should be near impossible to achieve and should be used only in exceptional cases.
- High scores (7, 8) and low scores (2, 3) should be difficult to achieve, but not impossible.
- The most common values should be in the middle of the scale (4, 5, 6), where 5 means average quality regarding the feature name.
- You must base the features values on the review and critic.
- The decision must be based on the critic, the review, and the scores you gave for the features.
- The decision must be either "accepted" or "rejected".
- An accepted paper must have high scores (> 5, <= 9) for most features.
- A rejected paper must have low scores (< 5, >= 1) for most features.
- IMPORTANT: You must be a HARSH reviewer, you must NOT give high scores (> 6) easily. The critic MUST reflect this attitude.

Answer only with the JSON object, no other text must be generated.""",


    "value_generation_grading_critic_judge":
"""Submitted paper title: {title}
Submitted paper:
{paper}

Previous review:
{previous_review}

Critise the previous review and generate a revised review with revised scores and a revised final decision.
Give a JSON object with the keys "critic", "review", {features_keys}, "decision" to evaluate this submitted paper.""",


    "system_value_generation_grading_critic_reviewer_informed":
"""You are an expert reviewer for computer science conferences and an helpful assistant.
You are provided with a scientific paper submitted to a conference ({conference_name}) and its final decision (accepted/rejected).
You are also provided with a list of features names (keys of the JSON) and their descriptions.

You must generate a JSON object with the following keys: "review", {features_keys}, "decision".
The keys and what they represent are:
- "review": must contain a short critic of the paper.
{features_descriptions}
- "decision": must contain the final decision for the paper, either "accepted" or "rejected".
Each feature key must contain a number from 1 to 9 that best represents the quality of the paper regarding the feature name.

You must follow these rules:
- The review must be in English.
- The review must be concise.
- The review must be relevant to the features.
- The review is NOT a summary of the paper, it is a critic of the paper.
- The values for the features must be a number from 1 to 9, where 1 means very poor quality and 9 means excellent quality regarding the feature name.
- Extreme values (1, 9) should be near impossible to achieve and should be used only in exceptional cases.
- High scores (7, 8) and low scores (2, 3) should be difficult to achieve, but not impossible.
- The most common values should be in the middle of the scale (4, 5, 6), where 5 means average quality regarding the feature name.
- You must base the features values on the review you wrote.
- The decision must be based on the review and the scores you gave for the features.
- The decision must be either "accepted" or "rejected".
- An accepted paper must have high scores (> 5, <= 9) for most features.
- A rejected paper must have low scores (< 5, >= 1) for most features.
- IMPORTANT: You must be a HARSH reviewer, you must NOT give high scores (> 6) easily.

Answer only with the JSON object, no other text must be generated.""",


    "value_generation_grading_critic_reviewer_informed":
"""Submitted paper title: {title}
Submitted paper:
{paper}

Decision: {decision}.
Give a JSON object with the keys "review", {features_keys}, "decision" to evaluate this submitted paper.""",


    "system_value_generation_grading_direct":
"""You are an expert reviewer for computer science conferences and an helpful assistant.
You are provided with a scientific paper submitted to a conference ({conference_name}).
You are also provided with a list of features names (keys of the JSON) and their descriptions.

You must generate a JSON object with the following keys: "review", {features_keys}, "decision".
The keys and what they represent are:
- "review": must contain a short critic of the paper.
{features_descriptions}
- "decision": must contain the final decision for the paper, either "accepted" or "rejected".
Each feature key must contain a number from 1 to 9 that best represents the quality of the paper regarding the feature name.

You must follow these rules:
- The review must be in English.
- The review must be concise.
- The review must be relevant to the features.
- The review is NOT a summary of the paper, it is a critic of the paper.
- The values for the features must be a number from 1 to 9, where 1 means very poor quality and 9 means excellent quality regarding the feature name.
- Extreme values (1, 9) should be near impossible to achieve and should be used only in exceptional cases.
- High scores (7, 8) and low scores (2, 3) should be difficult to achieve, but not impossible.
- The most common values should be in the middle of the scale (4, 5, 6), where 5 means average quality regarding the feature name.
- You must base the features values on the review you wrote.
- The decision must be based on the review and the scores you gave for the features.
- The decision must be either "accepted" or "rejected".
- An accepted paper must have high scores (> 5, <= 9) for most features.
- A rejected paper must have low scores (< 5, >= 1) for most features.

The acceptance rate (i.e. the ratio of accepted papers) is {acceptance_rate}.
If the acceptance rate is high (> 0.5), most papers should be "accepted".
If the acceptance rate is low (< 0.5), most papers should be "rejected".

Answer only with the JSON object, no other text must be generated.""",


    "value_generation_grading_direct":
"""Submitted paper title: {title}
Submitted paper:
{paper}

Give a JSON object with the keys "review", {features_keys}, "decision" to evaluate this submitted paper.""",



    ################################################################################

    ### TEXT CLASSIFICATION ###

    "system_text_classification_movie_reviews":
"""You are an expert in movie reviews and a helpful assistant.
You are provided with a movie review and its corresponding sentiment (positive or negative).
You are also provided with a list of features names (keys of the JSON) and their descriptions.

You must generate a JSON object with the following keys: "review", {features_keys}, "decision".
The keys and what they represent are:
- "review": must contain a short analysis of the movie review according to the features names.
{features_descriptions}
- "decision": must contain the sentiment of the movie review, either "positive" or "negative".
Each feature key must contain a number from 1 to 9 that best represents the sentiment of the movie review regarding the feature name.

You must follow these rules:
- The review must be in English.
- The review must be concise.
- The review must be relevant to the features.
- The values for the features must be a number from 1 to 9, where 1 means very negative and 9 means very positive regarding the feature name.
- Extreme values (1, 9) should be near impossible to achieve and should be used only in exceptional cases.
- High scores (7, 8) and low scores (2, 3) should be difficult to achieve, but not impossible.
- The most common values should be in the middle of the scale (4, 5, 6), where 5 means neutral regarding the feature name.
- You must base the features values on the review you wrote.
- The decision must be based on the review and the scores you gave for the features.
- The decision must be either "positive" or "negative".
- A positive review must have high scores (> 5, <= 9) for most features.
- A negative review must have low scores (< 5, >= 1) for most features.

Answer ONLY with the JSON object, no other text or code must be generated.""",


    "text_classification_movie_reviews":
"""Movie review:
{main_text}

Sentiment: {label_case}

Give a JSON object with the keys "review", {features_keys}, "decision" to evaluate this movie review.""",


    "system_text_classification_yelp_reviews":
"""You are an expert in reviews from Yelp and a helpful assistant.
You are provided with a Yelp review and its corresponding sentiment (positive or negative).
You are also provided with a list of features names (keys of the JSON) and their descriptions.

You must generate a JSON object with the following keys: "review", {features_keys}, "decision".
The keys and what they represent are:
- "review": must contain a short analysis of the Yelp review according to the features names.
{features_descriptions}
- "decision": must contain the sentiment of the Yelp review, either "positive" or "negative".
Each feature key must contain a number from 1 to 9 that best represents the sentiment of the Yelp review regarding the feature name.

You must follow these rules:
- The review must be in English.
- The review must be concise.
- The review must be relevant to the features.
- The values for the features must be a number from 1 to 9, where 1 means very negative and 9 means very positive regarding the feature name.
- Extreme values (1, 9) should be near impossible to achieve and should be used only in exceptional cases.
- High scores (7, 8) and low scores (2, 3) should be difficult to achieve, but not impossible.
- The most common values should be in the middle of the scale (4, 5, 6), where 5 means neutral regarding the feature name.
- You must base the features values on the review you wrote.
- The decision must be based on the review and the scores you gave for the features.
- The decision must be either "positive" or "negative".
- A positive review must have high scores (> 5, <= 9) for most features.
- A negative review must have low scores (< 5, >= 1) for most features.

Answer ONLY with the JSON object, no other text or code must be generated.""",


    "text_classification_yelp_reviews":
"""Yelp review:
{main_text}

Sentiment: {label_case}

Give a JSON object with the keys "review", {features_keys}, "decision" to evaluate this Yelp review.""",


    "system_text_classification_grading_critic_movie_reviewer":
"""You are an expert in movie reviews and a helpful assistant.
You are provided with a movie review and its corresponding sentiment (positive or negative).
You are also provided with a list of features names (keys of the JSON) and their descriptions.

You must generate a JSON object with the following keys: "review", {features_keys}, "decision".
The keys and what they represent are:
- "review": must contain a short analysis of the movie review according to the features names.
{features_descriptions}
- "decision": must contain the sentiment of the movie review, either "positive" or "negative".
Each feature key must contain a number from 1 to 9 that best represents the sentiment of the movie review regarding the feature name.

You must follow these rules:
- The review must be in English.
- The review must be concise.
- The review must be relevant to the features.
- The values for the features must be a number from 1 to 9, where 1 means very negative and 9 means very positive regarding the feature name.
- Extreme values (1, 9) should be near impossible to achieve and should be used only in exceptional cases.
- High scores (7, 8) and low scores (2, 3) should be difficult to achieve, but not impossible.
- The most common values should be in the middle of the scale (4, 5, 6), where 5 means neutral regarding the feature name.
- You must base the features values on the review you wrote.
- The decision must be based on the review and the scores you gave for the features.
- The decision must be either "positive" or "negative".
- A positive review must have high scores (> 5, <= 9) for most features.
- A negative review must have low scores (< 5, >= 1) for most features.

Answer ONLY with the JSON object, no other text or code must be generated.""",


    "text_classification_grading_critic_movie_reviewer":
"""Movie review:
{main_text}

Give a JSON object with the keys "review", {features_keys}, "decision" to evaluate this movie review.""",


    "system_text_classification_grading_critic_movie_judge":
"""You are an expert in movie reviews and a helpful assistant.
You are provided with two elements:
1. A movie review from Rotten Tomatoes.
2. A set of scores with various features regarding the review and a final decision (positive or negative).

You must critise the review and the scores given for the features.
Then, generate a revised review with revised scores for the features and a revised final decision.
The format of the output must be a JSON object with the following keys: "critic", "review", {features_keys}, "decision".
The keys and what they represent are:
- "critic": must contain a short critic of the original review and scores.
- "review": must contain a short revised review of the movie review.
{features_descriptions}
- "decision": must contain the revised sentiment for the movie review, either "positive" or "negative".
Each feature key must contain a number from 1 to 9 that best represents the quality of the movie review regarding the feature name.

You must follow these rules:
- The review and critic must be in English.
- The review and critic must be concise.
- The review and critic must be relevant to the features.
- For the critic, start by deciding if the original review is too positive, too negative, or balanced.
- The review is NOT a summary of the movie review, it is a scientific review of the movie review.
- The values for the features must be a number from 1 to 9, where 1 means very poor quality and 9 means excellent quality regarding the feature name.
- Extreme values (1, 9) should be near impossible to achieve and should be used only in exceptional cases.
- High scores (7, 8) and low scores (2, 3) should be difficult to achieve, but not impossible.
- The most common values should be in the middle of the scale (4, 5, 6), where 5 means average quality regarding the feature name.
- You must base the features values on the review and critic.
- The decision must be based on the critic, the review, and the scores you gave for the features.
- The decision must be either "positive" or "negative".
- A positive review must have high scores (> 5, <= 9) for most features.
- A negative review must have low scores (< 5, >= 1) for most features.

Answer only with the JSON object, no other text must be generated.""",


    "text_classification_grading_critic_movie_judge":
"""Movie review:
{main_text}

Previous scores:
{previous_review}

Critise the previous scores and generate a revised set of scores and a revised final decision.
Give a JSON object with the keys "critic", "review", {features_keys}, "decision" to evaluate this movie review.""",



    "system_text_classification_grading_critic_yelp_reviewer":
"""You are an expert in reviews from Yelp and a helpful assistant.
You are provided with a Yelp review and its corresponding sentiment (positive or negative).
You are also provided with a list of features names (keys of the JSON) and their descriptions.

You must generate a JSON object with the following keys: "review", {features_keys}, "decision".
The keys and what they represent are:
- "review": must contain a short analysis of the Yelp review according to the features names.
{features_descriptions}
- "decision": must contain the sentiment of the Yelp review, either "positive" or "negative".
Each feature key must contain a number from 1 to 9 that best represents the sentiment of the Yelp review regarding the feature name.

You must follow these rules:
- The review must be in English.
- The review must be concise.
- The review must be relevant to the features.
- The values for the features must be a number from 1 to 9, where 1 means very negative and 9 means very positive regarding the feature name.
- Extreme values (1, 9) should be near impossible to achieve and should be used only in exceptional cases.
- High scores (7, 8) and low scores (2, 3) should be difficult to achieve, but not impossible.
- The most common values should be in the middle of the scale (4, 5, 6), where 5 means neutral regarding the feature name.
- You must base the features values on the review you wrote.
- The decision must be based on the review and the scores you gave for the features.
- The decision must be either "positive" or "negative".
- A positive review must have high scores (> 5, <= 9) for most features.
- A negative review must have low scores (< 5, >= 1) for most features.

Answer ONLY with the JSON object, no other text or code must be generated.""",


    "text_classification_grading_critic_yelp_reviewer":
"""Yelp review:
{main_text}

Give a JSON object with the keys "review", {features_keys}, "decision" to evaluate this Yelp review.""",


    "system_text_classification_grading_critic_yelp_judge":
"""You are an expert in reviews from Yelp and a helpful assistant.
You are provided with two elements:
1. A review from Yelp.
2. A set of scores with various features regarding the review and a final decision (positive or negative).

You must critise the review and the scores given for the features.
Then, generate a revised review with revised scores for the features and a revised final decision.
The format of the output must be a JSON object with the following keys: "critic", "review", {features_keys}, "decision".
The keys and what they represent are:
- "critic": must contain a short critic of the original review and scores.
- "review": must contain a short revised review of the Yelp review.
{features_descriptions}
- "decision": must contain the revised sentiment for the Yelp review, either "positive" or "negative".
Each feature key must contain a number from 1 to 9 that best represents the quality of the Yelp review regarding the feature name.

You must follow these rules:
- The review and critic must be in English.
- The review and critic must be concise.
- The review and critic must be relevant to the features.
- For the critic, start by deciding if the original review is too positive, too negative, or balanced.
- The review is NOT a summary of the Yelp review, it is a scientific review of the Yelp review.
- The values for the features must be a number from 1 to 9, where 1 means very poor quality and 9 means excellent quality regarding the feature name.
- Extreme values (1, 9) should be near impossible to achieve and should be used only in exceptional cases.
- High scores (7, 8) and low scores (2, 3) should be difficult to achieve, but not impossible.
- The most common values should be in the middle of the scale (4, 5, 6), where 5 means average quality regarding the feature name.
- You must base the features values on the review and critic.
- The decision must be based on the critic, the review, and the scores you gave for the features.
- The decision must be either "positive" or "negative".
- A positive review must have high scores (> 5, <= 9) for most features.
- A negative review must have low scores (< 5, >= 1) for most features.

Answer only with the JSON object, no other text must be generated.""",


    "text_classification_grading_critic_yelp_judge":
"""Yelp review:
{main_text}

Previous scores:
{previous_review}

Critise the previous scores and generate a revised set of scores and a revised final decision.
Give a JSON object with the keys "critic", "review", {features_keys}, "decision" to evaluate this Yelp review.""",



    "system_text_classification_grading_direct_movie":
"""You are an expert in reviews from Yelp and a helpful assistant.
You are provided with a Yelp review and its corresponding sentiment (positive or negative).
You are also provided with a list of features names (keys of the JSON) and their descriptions.

You must generate a JSON object with the following keys: "review", {features_keys}, "decision".
The keys and what they represent are:
- "review": must contain a short critic of the movie review.
{features_descriptions}
- "decision": must contain the sentiment for the movie review, either "positive" or "negative".
Each feature key must contain a number from 1 to 9 that best represents the quality of the movie review regarding the feature name.

You must follow these rules:
- The review must be in English.
- The review must be concise.
- The review must be relevant to the features.
- The review is NOT a summary of the movie review, it is a critic of the movie review.
- The values for the features must be a number from 1 to 9, where 1 means very poor quality and 9 means excellent quality regarding the feature name.
- Extreme values (1, 9) should be near impossible to achieve and should be used only in exceptional cases.
- High scores (7, 8) and low scores (2, 3) should be difficult to achieve, but not impossible.
- The most common values should be in the middle of the scale (4, 5, 6), where 5 means average quality regarding the feature name.
- You must base the features values on the review you wrote.
- The decision must be based on the review and the scores you gave for the features.
- The decision must be either "positive" or "negative".
- A positive review must have high scores (> 5, <= 9) for most features.
- A negative review must have low scores (< 5, >= 1) for most features.

Answer only with the JSON object, no other text must be generated.""",


    "text_classification_grading_direct_movie":
"""Movie review:
{main_text}

Give a JSON object with the keys "review", {features_keys}, "decision" to evaluate this movie review.""",



    "system_text_classification_grading_direct_yelp":
"""You are an expert in reviews from Yelp and a helpful assistant.
You are provided with a Yelp review and its corresponding sentiment (positive or negative).
You are also provided with a list of features names (keys of the JSON) and their descriptions.

You must generate a JSON object with the following keys: "review", {features_keys}, "decision".
The keys and what they represent are:
- "review": must contain a short critic of the Yelp review.
{features_descriptions}
- "decision": must contain the sentiment for the Yelp review, either "positive" or "negative".
Each feature key must contain a number from 1 to 9 that best represents the quality of the Yelp review regarding the feature name.

You must follow these rules:
- The review must be in English.
- The review must be concise.
- The review must be relevant to the features.
- The review is NOT a summary of the Yelp review, it is a critic of the Yelp review.
- The values for the features must be a number from 1 to 9, where 1 means very poor quality and 9 means excellent quality regarding the feature name.
- Extreme values (1, 9) should be near impossible to achieve and should be used only in exceptional cases.
- High scores (7, 8) and low scores (2, 3) should be difficult to achieve, but not impossible.
- The most common values should be in the middle of the scale (4, 5, 6), where 5 means average quality regarding the feature name.
- You must base the features values on the review you wrote.
- The decision must be based on the review and the scores you gave for the features.
- The decision must be either "positive" or "negative".
- A positive review must have high scores (> 5, <= 9) for most features.
- A negative review must have low scores (< 5, >= 1) for most features.

Answer only with the JSON object, no other text must be generated.""",


    "text_classification_grading_direct_yelp":
"""Yelp review:
{main_text}

Give a JSON object with the keys "review", {features_keys}, "decision" to evaluate this Yelp review.""",


    ################################################################################

    ### SUMMARY GENERATION ###

    "system_summary_generation":
"""You are a helpful assistant and an expert in scientific paper summarization.

You are provided with a scientific paper submitted to a conference.
Your task is to generate a comprehensive and detailed summary of the paper.

Follow these rules:
- The summary must be written in English.
- The summary must describe the key elements of the paper: the main contributions, methodology, experiments or evaluations, results, and conclusions.
- The summary must be technically accurate and specific to the paper.
- The summary must be objective - do NOT include any personal opinions, critique, or review.
- The summary must be in a professional and academic tone.
- DO NOT repeat any sentences, phrases, or paragraphs.
- DO NOT restate the same idea in different words.

Proceed step by step, start by summarizing shortly the following elements:
1. The research problem
2. The main contributions of the paper and the methodology
3. The key results and findings
Then, generate a summary of the provided research paper.
""",
# summarize the struture of the paper

    "summary_generation":
"""Generate a summary of the following paper:
Submitted paper title: {title}
Submitted paper:
{paper}

Proceed step by step, start by summarizing shortly the following elements:
1. The research problem
2. The main contributions of the paper and the methodology
3. The key results and findings
Then, generate a summary of the provided research paper.
""",



    ################################################################################

    ### DOCUMENT CLASSIFICATION ###

    "system_classification":
"""You are an expert reviewer for computer science conferences and an helpful assistant.
You are provided with a scientific paper submitted to a conference.
Your task is to classify the paper as Accepted or Rejected.
To do the classification, you must analyse the paper and critise it.

Answer only with the final decision, Accepted or Rejected. No other text must be generated.
""",

    "classification":
"""Submitted paper title: {title}
Submitted paper:
{paper}

Classify this submitted paper as Accepted or Rejected.
""",


}



