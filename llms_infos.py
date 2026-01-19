#################################################################################################
#
# Contains the required information to load a LLM model and its tokenizer by name
#
#################################################################################################

llms_infos = {

    ## FROM HUGGINGFACE ##

    "llama3.1": {
        "model_name": "meta-llama/Llama-3.1-8B-Instruct",
        "need_tokenizer": True,
        "source": "huggingface",
        "token_limit": 131072
    },

    "deepseekr1": {
        "model_name": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        "need_tokenizer": True,
        "source": "huggingface",
        "token_limit": None
    },

    ## FROM OPENAI ##

    "gpt4o": {
        "model_name": "gpt-4o-2024-11-20",
        "need_tokenizer": False,
        "source": "openai",
        "token_limit": None
    },

    "gpt4o-mini": {
        "model_name": "gpt-4o-mini-2024-07-18",
        "need_tokenizer": False,
        "source": "openai",
        "token_limit": None
    },

    "gpt5-mini": {
        "model_name": "gpt-5-mini-2025-08-07",
        "need_tokenizer": False,
        "source": "openai",
        "token_limit": None
    },

    ## FROM DEEPSEEK ##

    "deepseek-v3": {
        "model_name": "deepseek-chat",
        "need_tokenizer": False,
        "source": "deepseek",
        "token_limit": None
    }

    ## FROM GEMINI ##

    ## FORM CLAUDE ##



}



