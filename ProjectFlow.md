### Step-1 [Init]
- This module is making sure all the initial resources are correctly downloaded.
- Run it once.

#### Step-1.a[Init- Download Base Data]
- downloaded below files.
  - /Volumes/Jay_4TB/data/LC_Quad/base_train.csv
    - SCHEMA: [question, sparql]
  - /Volumes/Jay_4TB/data/LC_Quad/base_test.csv
    - SCHEMA: [question, sparql]

#### Step-1.b[Init- Generate Vocabulary]
- extract tokens from "base_train.csv", "base_test.csv" 
    - e.g. "wd:Q188920", "wdt:P31", "ps:P27", "p:P119"
    - saved to /Volumes/Jay_4TB/data/LC_Quad/lcquad_token.json

#### Step-1.c[Init- Download Base Tokenizer, Causal LLM Model]
- download base tokenizer based on model name. 
    - (config['model']['chosen_model'])
    - Added new tokens, special tokens, pad token. (20K additional tokens)
    - /Volumes/Jay_4TB/model_utils/models/LC_Quad/lcquad_tokenizer_{model_ind}
    - PAD_TOKEN: 151668, EOS_TOKEN: 151643
- download base model based on model name. 
    - (config['model']['chosen_model'])
    - model is resized to include additional tokens.
    - /Volumes/Jay_4TB/model_utils/models/LC_Quad/base_model_{model_ind}

### Step-2 [Data Preprocess]
- read "base_train.csv", "base_test.csv"
- clean data and generate "entry" column.
    ```
    Question: what is the total list of records discharged by jerry lee lewis
    <SPARQL> 
    select distinct ?obj where { wd:Q202729 wdt:P358 ?obj . ?obj wdt:P31 wd:Q273057 }
    ```
- save modified data
    - /Volumes/Jay_4TB/data/LC_Quad/modf_train_data.csv, train-shape: (52091, 3)
    - /Volumes/Jay_4TB/data/LC_Quad/modf_valid_data.csv, valid-shape: (5788, 3)
    - /Volumes/Jay_4TB/data/LC_Quad/modf_test_data.csv, test-shape: (14343, 3)

### Step-3 [CLM data, model train, test]
- CLM ~ Causal Language Model (learn to generate next token)
- read "modf_train_data.csv", "modf_valid_data.csv", "modf_test_data.csv"
- use tokenizer, generate "LCQUADCLMDataset"
    - /Volumes/Jay_4TB/data/LC_Quad/train_clm_dataset.pt
- Here CLM model is trained on SPARQL data ~ Custom Domain Adaptive training
- Trained CLM model is saved 
    -  /Volumes/Jay_4TB/model_utils/models/LC_Quad/lcquad_clm_model_{model_ind}/{model_version}
    - {model_version} is Current timestamp and "latest"

### Step-4 [SFT data, model train, test]
- SFT ~ Instructional Supervised FineTuning 
- read "modf_train_data.csv", "modf_valid_data.csv", "modf_test_data.csv"
- use tokenizer, generate "LCQUADSFTDataset"
    - /Volumes/Jay_4TB/data/LC_Quad/train_sft_dataset.pt
    - /Volumes/Jay_4TB/data/LC_Quad/valid_sft_dataset.pt
    - /Volumes/Jay_4TB/data/LC_Quad/test_sft_dataset.pt
- Check the sample data
    - lcquad_finetuning/docs/input_sft_batch_sample.txt [TEXT_FILE](https://github.com/jaydeepchakraborty/lcquad_finetuning/blob/dev/docs/input_sft_batch_sample.txt)
- TRAIN SFT model
    - load "train_sft_dataset.pt", "valid_sft_dataset.pt"
    - load trained CLM model
        -  /Volumes/Jay_4TB/model_utils/models/LC_Quad/lcquad_clm_model_{model_ind}/{model_version}
        - {model_version} is "latest"
    - save trained SFT model
        -  /Volumes/Jay_4TB/model_utils/models/LC_Quad/lcquad_sft_model_{model_ind}/{model_version}
        - {model_version} is Current timestamp and "latest"        
- TEST SFT model
    - load "test_sft_dataset.pt"
    - load trained SFT
        -  /Volumes/Jay_4TB/model_utils/models/LC_Quad/lcquad_sft_model_{model_ind}/{model_version}
        - {model_version} is "latest"

### Step-5 [RM data, model train, test]
- Reward Model


### Step-6 [RLHF data, model train, test]
- Reinforcement Learning with Human Feedback


### Step-7 [Inference ~ SPARQL Generation]