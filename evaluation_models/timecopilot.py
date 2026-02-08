#!/usr/bin/env python
# coding: utf-8

# # Foundation Model Ensemble (GIFT-Eval)
# 
# This notebook demonstrates the evaluation of a foundation model ensemble built using the [TimeCopilot](https://timecopilot.dev) library on the [GIFT-Eval](https://huggingface.co/spaces/Salesforce/GIFT-Eval) benchmark.
# 
# TimeCopilot is an open‑source AI agent for time series forecasting that provides a unified interface to multiple forecasting approaches, from foundation models to classical statistical, machine learning, and deep learning methods, along with built‑in ensemble capabilities for robust and explainable forecasting.
# 
# 
# 
# ## Model Description
# 
# This ensemble leverages [**TimeCopilot's MedianEnsemble**](https://timecopilot.dev/api/models/ensembles/#timecopilot.models.ensembles.median.MedianEnsemble) feature, which combines three state-of-the-art foundation models:
# 
# - [**Chronos-2** (AWS)](https://timecopilot.dev/api/models/foundation/models/#timecopilot.models.foundation.chronos.Chronos).
# - [**TimesFM-2.5** (Google Research)](https://timecopilot.dev/api/models/foundation/models/#timecopilot.models.foundation.timesfm.TimesFM).
# - [**TiRex** (NXAI)](https://timecopilot.dev/api/models/foundation/models/#timecopilot.models.foundation.tirex.TiRex).
# 
# The ensemble uses **median aggregation with isotonic regression** to ensure monotonic quantiles for probabilistic forecasting, providing robustness against outliers and model-specific biases.
# 
# ## TimeCopilot's Key Features
# 
# - [**Foundation model integration**](https://timecopilot.dev/model-hub/): Unified API for 30+ state‑of‑the‑art foundation models
# - **Ensemble capabilities**: Built-in ensemble methods
# - **Zero-shot capability**: Leverages pretrained foundation models out‑of‑the‑box
# - **Dependency management**: Handles complex model requirements automatically
# - **GPU efficiency**: Optimized memory sharing and multi‑model execution

# ## Requirements and Installation
# 
# Install TimeCopilot library:
# 

# In[ ]:


get_ipython().run_line_magic('pip', 'install "timecopilot>=0.0.22"')


# ## Dataset Setup
# 
# TimeCopilot includes built-in [GIFT-Eval integration](https://timecopilot.dev/api/gift-eval/gift-eval/#timecopilot.gift_eval.eval.GIFTEval) for dataset handling:

# In[ ]:


from timecopilot.gift_eval.eval import GIFTEval

# TimeCopilot's built-in GIFT-Eval dataset downloader
# Handles the complete benchmark dataset with all 97 configurations
storage_path = "./data/gift-eval"
GIFTEval.download_data(storage_path=storage_path)


# ## Model Implementation
# 
# Using TimeCopilot's [model hub](https://timecopilot.dev/model-hub/) and [ensemble capabilities](https://timecopilot.dev/api/models/ensembles/) to create a foundation model ensemble:

# In[ ]:


from timecopilot.models.ensembles.median import MedianEnsemble
from timecopilot.models.foundation.chronos import Chronos
from timecopilot.models.foundation.timesfm import TimesFM
from timecopilot.models.foundation.tirex import TiRex
from timecopilot.models.utils.forecaster import Forecaster

batch_size = 64

# TimeCopilot's MedianEnsemble with isotonic regression for robust forecasting
# Automatically handles dependency conflicts and GPU memory management
ensemble = MedianEnsemble(
    models=[
        # Each model uses TimeCopilot's unified interface despite different architectures
        Chronos(
            repo_id="amazon/chronos-2",
            batch_size=batch_size,
        ),
        TimesFM(
            repo_id="google/timesfm-2.5-200m-pytorch",
            batch_size=batch_size,
        ),
        TiRex(
            batch_size=batch_size,
        ),
    ],
    alias="TimeCopilot",
)


# ## Evaluation

# ### Defining the evaluator

# With TimeCopilot you can evaluate any [Forecaster](https://timecopilot.dev/api/models/utils/forecaster/#timecopilot.models.utils.forecaster.Forecaster) in a standardized way using its [GIFT-Eval](https://timecopilot.dev/api/gift-eval/gift-eval/#timecopilot.gift_eval.eval.GIFTEval) integration.

# In[4]:


import pandas as pd
from timecopilot.gift_eval.eval import GIFTEval
from timecopilot.gift_eval.gluonts_predictor import GluonTSPredictor


def evaluate_forecaster(
        forecaster: Forecaster,
        dataset_name: str,
        term: str,
        output_path: str,
        storage_path: str,
    ):
    """Evaluate a forecaster on a GIFT-Eval dataset defined by dataset name and term."""

    # TimeCopilot's GIFT-Eval loader handles dataset preprocessing automatically
    gifteval = GIFTEval(
        dataset_name=dataset_name,
        term=term,
        output_path=output_path,
        storage_path=storage_path,
    )

    # GluonTS wrapper for GIFT-Eval compatibility
    # It can receive any Forecaster from TimeCopilot
    predictor = GluonTSPredictor(
        forecaster=forecaster,
        max_length=4_096,
        batch_size=1_024,
    )

    # Run evaluation with GIFT-Eval's standardized metrics
    gifteval.evaluate_predictor(predictor, batch_size=512)


# ### Performing evaluation

# In the GIFT-Eval benchmark, each dataset is defined by a combination of a dataset name and its term (short, medium or long).

# In[ ]:


import torch


if torch.cuda.is_available(): # remove if you want to run on CPU
    combinations = [
        ("m4_weekly", "short"),
        ("bizitobs_l2c/H", "short"),
        ("bizitobs_l2c/H", "medium"),
        ("bizitobs_l2c/H", "long"),
    ]

    for dataset_name, term in combinations:
        evaluate_forecaster(
            forecaster=ensemble,
            dataset_name=dataset_name,
            term=term,
            output_path=f"./results/timecopilot",
            storage_path=storage_path,
        )

    # Load consolidated results in GIFT-Eval format
    eval_df = pd.read_csv("./results/timecopilot/all_results.csv")


# In[13]:


if torch.cuda.is_available():
  from IPython.display import display

  display(eval_df)


# You can access the complete combination of datasets with the following:

# In[14]:


from timecopilot.gift_eval.utils import DATASETS_WITH_TERMS


# In[15]:


DATASETS_WITH_TERMS[:3]


# In[16]:


len(DATASETS_WITH_TERMS)


# The code for the complete evaluation can be found in the [library's repo](https://github.com/AzulGarza/timecopilot/tree/main/experiments/gift-eval/).

# ## Reproducibility statement

# The TimeCopilot's [GIFT-Eval integration](https://timecopilot.dev/api/gift-eval/gift-eval/#timecopilot.gift_eval.eval.GIFTEval) was designed considering reproducibility as one of its main features. The library can replicate the official results provided by the mantainers of the benchmark for the [`SeasonalNaive`](https://huggingface.co/spaces/Salesforce/GIFT-Eval/tree/main/results/seasonal_naive) method. The following code replicates the Seasonal Naive performance for the datasets evaluated in this notebook. The reproducibility of the results for the rest of the datasets are tested continuously in the [library's repo](https://github.com/AzulGarza/timecopilot/blob/main/tests/gift_eval/test_evaluation.py).

# In[ ]:


from timecopilot.models.stats import SeasonalNaive

combinations = [
    ("m4_weekly", "short"),
    ("bizitobs_l2c/H", "short"),
    ("bizitobs_l2c/H", "medium"),
    ("bizitobs_l2c/H", "long"),
]

for dataset_name, term in combinations:
    evaluate_forecaster(
        forecaster=SeasonalNaive(alias="Seasonal_Naive"),
        dataset_name=dataset_name,
        term=term,
        output_path=f"./results/seasonal_naive",
        storage_path=storage_path,
    )
eval_df_sn = pd.read_csv("./results/seasonal_naive/all_results.csv")


# In[18]:


eval_df_sn


# In[19]:


official_eval_sn = pd.read_csv(
    "https://huggingface.co/spaces/Salesforce/GIFT-Eval/raw/main/results/seasonal_naive/all_results.csv"
)


# In[20]:


official_eval_sn = official_eval_sn.set_index("dataset").loc[eval_df_sn["dataset"]].reset_index()


# In[21]:


official_eval_sn


# In[22]:


pd.testing.assert_frame_equal(official_eval_sn, eval_df_sn)


# ## Changelog
# 
# ### **2025-11-06**
# 
# We introduced newer models based on the most recent progress in the field: Chronos-2, TimesFM-2.5 and TiRex.
# 
# ### **2025-08-05**
# 
# GIFT‑Eval recently [enhanced its evaluation dashboard](https://github.com/SalesforceAIResearch/gift-eval?tab=readme-ov-file#2025-08-05) with a new flag that identifies models likely affected by data leakage (i.e., having seen parts of the test set during training). While the test set itself hasn’t changed, this new insight helps us better interpret model performance. To keep our results focused on truly unseen data, we’ve excluded any flagged models from this experiment and added the Sundial model to the ensemble. The previous experiment details remain available [here](https://github.com/AzulGarza/timecopilot/tree/v0.0.14/experiments/gift-eval).
