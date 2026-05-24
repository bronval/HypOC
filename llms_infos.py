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

    "phi4": {
        "model_name": "microsoft/Phi-4-mini-instruct",
        "need_tokenizer": True,
        "source": "huggingface",
        "token_limit": None
    },

    "qwen3": {
        "model_name": "Qwen/Qwen3-4B-Instruct-2507",
        "need_tokenizer": True,
        "source": "huggingface",
        "token_limit": None
    },

    "ministral3": {
        "model_name": "mistralai/Ministral-3-8B-Instruct-2512",
        "need_tokenizer": True,
        "source": "huggingface",
        "token_limit": None
    },

    "gemma3": {
        "model_name": "google/gemma-3-1b-it",
        "need_tokenizer": True,
        "source": "huggingface",
        "token_limit": None
    },

    "granite4": {
        "model_name": "ibm-granite/granite-4.0-micro-base",
        "need_tokenizer": True,
        "source": "huggingface",
        "token_limit": None
    },

    "mistral": {
        "model_name": "mistralai/Mistral-7B-Instruct-v0.3",
        "need_tokenizer": True,
        "source": "huggingface",
        "token_limit": None
    },

    "olmo3": {
        "model_name": "allenai/Olmo-3-7B-Instruct",
        "need_tokenizer": True,
        "source": "huggingface",
        "token_limit": None
    },

    "minicpm": {
        "model_name": "openbmb/MiniCPM-V-2_6",
        "need_tokenizer": True,
        "source": "huggingface",
        "token_limit": None
    },

    "gemma4": {
        "model_name": "google/gemma-4-E4B-it",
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



