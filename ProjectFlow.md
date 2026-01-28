***
#####################################################################<br>
SYSTEM INIT<br>
#####################################################################<br>
***

### Step-0 [System Init]
- Goal: This module is loading config file and logger info.
- Model files are below.
    - lcquad_finetuning/config/lcquad_data_config.yaml
    - lcquad_finetuning/config/lcquad_model_config.yaml
- Both config and logger are passed to every other modules

***
#####################################################################<br>
DATA - MODEL INIT<br>
#####################################################################<br>
***

### Step-1 [Data - Model Init]
- Goal: This module is making sure all the initial resources are correctly downloaded.
- Run it once.

#### Step-1.a[Data - Model Init- Download Base Data]
- Original LCQUAD data (train: 19293. test: 4781)
- downloaded below files. (data is augmented)
  - /Volumes/Jay_4TB/data/LC_Quad/base_train.csv
    - SCHEMA: [question, sparql] (sample size: [57879, 2])
  - /Volumes/Jay_4TB/data/LC_Quad/base_test.csv
    - SCHEMA: [question, sparql] (sample size: [14343, 2])

#### Step-1.b[Data - Model Init- Generate Vocabulary]
- extract tokens from "base_train.csv", "base_test.csv" 
    - e.g. "wd:Q188920", "wdt:P31", "ps:P27", "p:P119"
    - saved to /Volumes/Jay_4TB/data/LC_Quad/lcquad_token.json (new tokens: 22674)

#### Step-1.c[Data - Model Init- Download Base Tokenizer, Causal LLM Model]
- download base tokenizer based on model name. 
    - (config['model']['chosen_model'])
    - Added new tokens, special tokens, pad token. (22.7K additional tokens)
    - /Volumes/Jay_4TB/model_utils/models/LC_Quad/lcquad_tokenizer_{model_ind}
    - Important tokens
        - PAD_TOKEN: <PAD>, 151668
        - EOS_TOKEN: <|endoftext|>, 151643
        - <SPARQL>, 151665 (separator between question and SPARQL in prompt)
        - IGNORE: -100 (default for torch)
    - original token numbers: 151665, updated token numbers: 174343 (151665 + 22674 + special_tokens)
- download base model based on model name. 
    - (config['model']['chosen_model'])
    - model is resized to include additional tokens.
    - /Volumes/Jay_4TB/model_utils/models/LC_Quad/base_model_{model_ind}
        - Total: 1578.1M | Trainable: 1578.1M

***
#####################################################################<br>
DATA PREPROCESS<br>
#####################################################################<br>
***

### Step-2 [Data Preprocess]
- Goal: populate data needed for the rest of the modules
- read "base_train.csv", "base_test.csv"
- clean data and generate "prompt_with_response", "prompt_without_response" column.
    ```
    prompt_with_response:
    Question: what is the total list of records discharged by jerry lee lewis\n
    <SPARQL>\n
    select distinct ?obj where { wd:Q202729 wdt:P358 ?obj . ?obj wdt:P31 wd:Q273057 }
    ```
    ```
    prompt_without_response:
    Question: what is the total list of records discharged by jerry lee lewis\n
    <SPARQL>\n
    
    ```
- SCHEMA: [question, sparql, prompt_with_response, prompt_without_response]
- save modified data
    - /Volumes/Jay_4TB/data/LC_Quad/modf_train_data.csv, train-shape: (52091, 3) [57879 = 52091 + 5788]
    - /Volumes/Jay_4TB/data/LC_Quad/modf_valid_data.csv, valid-shape: (5788, 3)
    - /Volumes/Jay_4TB/data/LC_Quad/modf_test_data.csv, test-shape: (14343, 3)

***
#####################################################################<br>
CLM ~ Causal Language Model<br>
#####################################################################<br>
***

### Step-3 [CLM]
- CLM ~ Causal Language Model (learn to generate next token ~ autoregressive model)
- Goal: This model learns the new tokens ( in SPARQL texts )

#### Step-3.a [CLM data]
- read "modf_train_data.csv", "modf_valid_data.csv", "modf_test_data.csv"
    - ** ERROR: possibility of data-leakage (because of involving validation and test data)
- use tokenizer, generate "LCQUADCLMDataset"
    - /Volumes/Jay_4TB/data/LC_Quad/train_clm_dataset.pt (only unique SPARQLs 24074 ~ 19293 + 4781)
    - read only column: ["sparql"]
    - OUTPUT SCHEMA: ['input_ids', 'labels']

#### Step-3.b [CLM model train]
- Here CLM model is trained on SPARQL data ~ Custom Domain Adaptive training
- NO dataloader (**used transformer package Trainer)
- Load BASE model, 
    - /Volumes/Jay_4TB/model_utils/models/LC_Quad/base_model_{model_ind}
- Trained CLM model is saved 
    -  /Volumes/Jay_4TB/model_utils/models/LC_Quad/lcquad_clm_model_{model_ind}/{model_version}
    - {model_version} is <Current Timestamp> and "latest"
    - Total: 1578.1M | Trainable: 1578.1M (full training, no reduction of training parameter)

#### Step-3.c [CLM model test]
- TEST CLM model
    - On entire Dataset
        - Hit@1 = 82.2%, In ~82.2% of non-trivial positions, the model’s top-1 prediction is exactly the true next token.
        - Hit@5 = 88.1%, In ~88.1% of cases, the correct token is within the top 5 predictions.
        - Mean Rank = 523, the average position of the true next token in the model’s predicted list.
    - On specific DataSample
        - prefix = "SELECT ?answer WHERE { wd:Q4549135 " , next_token = "wdt:P22 ?X", generate rank of the next_token. ideal is 1.

***
#####################################################################<br>
SFT ~ Instructional Supervised FineTuning<br>
#####################################################################<br>
***

### Step-4 [SFT]
- SFT ~ Instructional Supervised FineTuning 
- Goal: train the model with "prompt instruction" data.

#### Step-4.a [SFT data]
- read "modf_train_data.csv", "modf_valid_data.csv", "modf_test_data.csv"
- use tokenizer, generate "LCQUADSFTDataset"
    - /Volumes/Jay_4TB/data/LC_Quad/train_sft_dataset.pt (52091)
    - /Volumes/Jay_4TB/data/LC_Quad/valid_sft_dataset.pt (5788)
    - /Volumes/Jay_4TB/data/LC_Quad/test_sft_dataset.pt (14343)
    - SCHEMA: ['question', 'sparql', 'prompt_with_response', 'prompt_without_response']

#### Step-4.b [SFT model train]
- TORCH train DataLoader: loads 
    - "train_sft_dataset.pt", "valid_sft_dataset.pt" 
    - (dataloader~ 6512*8 ~ 52091, 1447*4 ~ 5788, -> 8,4 batch_size)
    - prompt_with_response, right padding ***
    - SCHEMA: ['org_txt', 
                'ip_org_token_ids', 'ip_org_text_lst', 'ip_modf_token_ids', 'ip_modf_text_lst',   
                'lbl_org_token_ids', 'lbl_org_text_lst', 'lbl_modf_token_ids', 'lbl_modf_text_lst']
    - Check the sample data
        - lcquad_finetuning/docs/input_sft_batch_sample.txt [TEXT_FILE](https://github.com/jaydeepchakraborty/lcquad_finetuning/blob/dev/docs/input_sft_batch_sample.txt)
- TRAIN SFT model
    - X: 'ip_modf_token_ids' Y: 'lbl_modf_token_ids'
    - load trained CLM model
        -  /Volumes/Jay_4TB/model_utils/models/LC_Quad/lcquad_clm_model_{model_ind}/{model_version}
        - {model_version} is "latest"
    - save trained SFT model
        -  /Volumes/Jay_4TB/model_utils/models/LC_Quad/lcquad_sft_model_{model_ind}/{model_version}
        - {model_version} is Current timestamp and "latest" 

#### Step-4.c [SFT model test]
- TEST SFT model
    - prompt_with_response, right padding ***
    - TORCH test DataLoader: loads "test_sft_dataset.pt" (dataloader~ 3586*4 ~ 14343, -> 4 batch_size)
        - SCHEMA: ['org_txt', 
                'ip_org_token_ids', 'ip_org_text_lst', 'ip_modf_token_ids', 'ip_modf_text_lst',   
                'lbl_org_token_ids', 'lbl_org_text_lst', 'lbl_modf_token_ids', 'lbl_modf_text_lst']
    - Check the sample data
        - lcquad_finetuning/docs/input_sft_batch_sample.txt [TEXT_FILE](https://github.com/jaydeepchakraborty/lcquad_finetuning/blob/dev/docs/input_sft_batch_sample.txt)
    - X: 'ip_modf_token_ids'
    - load trained SFT
        -  /Volumes/Jay_4TB/model_utils/models/LC_Quad/lcquad_sft_model_{model_ind}/{model_version}
        - {model_version} is "latest"
    - generate test loss

#### Step-4.d [SFT model inference]
- INFERENCE SFT model (DEBUGGING PURPOSE)
    - prompt_without_response, left padding ***
    - TORCH DataLoader: 
        loads "train_sft_dataset.pt", "valid_sft_dataset.pt", "test_sft_dataset.pt" (dataloader~ 6512*8 ~ 52091, 1447*4 ~ 5788, 3586*4 ~ 14343, -> 8,4,4 batch_size)
        - SCHEMA: ['org_txt', 
                'ip_org_token_ids', 'ip_org_text_lst', 'ip_modf_token_ids', 'ip_modf_text_lst',   
                'lbl_org_token_ids', 'lbl_org_text_lst', 'lbl_modf_token_ids', 'lbl_modf_text_lst']
    - Check the sample data
        - lcquad_finetuning/docs/input_sft_batch_sample.txt [TEXT_FILE](https://github.com/jaydeepchakraborty/lcquad_finetuning/blob/dev/docs/input_sft_batch_sample.txt)
    - X: 'ip_modf_token_ids'
    - output csv:
        - /Volumes/Jay_4TB/data/LC_Quad/train_sft_result_data.csv (52091)
        - /Volumes/Jay_4TB/data/LC_Quad/valid_sft_result_data.csv (5788)
        - /Volumes/Jay_4TB/data/LC_Quad/test_sft_result_data.csv (14343)
        - SCHEMA: ['prompt', 'question', 'original_sparql', 'generated_sparql']

***
#####################################################################<br>
RM ~ Reward Model<br>
#####################################################################<br>
***

### Step-5 [RM]
- Reward Model ~ learns the score how good generated SPARQL are 
- Goal: the reward is used for RHLF - PPO training (later module)

#### Step-5.b [RM reward-score generation]
- copy CSV (/Volumes/Jay_4TB/data/LC_Quad/)
    - train_sft_result_data.csv --> train_rm_data.csv 
    - valid_sft_result_data.csv --> valid_rm_data.csv
    - test_sft_result_data.csv --> test_rm_data.csv
    - SCHEMA: ['prompt', 'question', 'original_sparql', 'generated_sparql']
- generate score (RULE BASED)
    - violation score = nli_violation + term_violation + numeric_mismatch + attention_gap + ood_score
    - reward_score = 1 - score
- save below files
    - /Volumes/Jay_4TB/data/LC_Quad/train_rm_with_reward_score_data.csv (52091)
    - /Volumes/Jay_4TB/data/LC_Quad/valid_rm_with_reward_score_data.csv (5788)
    - /Volumes/Jay_4TB/data/LC_Quad/test_rm_with_reward_score_data.csv (14343)
    - OUTPUT SCHEMA: ['question', 'original_sparql', 'generated_sparql', 'reward_score']

#### Step-5.c [RM data]
- read files
    - /Volumes/Jay_4TB/data/LC_Quad/train_rm_with_reward_score_data.csv
    - /Volumes/Jay_4TB/data/LC_Quad/valid_rm_with_reward_score_data.csv
    - /Volumes/Jay_4TB/data/LC_Quad/test_rm_with_reward_score_data.csv
    - use tokenizer, generate "LCQUADRMDataset"
        - /Volumes/Jay_4TB/data/LC_Quad/train_rm_with_reward_score_dataset.pt (52091)
        - /Volumes/Jay_4TB/data/LC_Quad/valid_rm_with_reward_score_dataset.pt (5788)
        - /Volumes/Jay_4TB/data/LC_Quad/test_rm_with_reward_score_dataset.pt (14343)
        - OUTPUT SCHEMA: ['question', 'original_sparql', 'generated_sparql', 'reward_score']

#### Step-5.d [RM model train]
- TORCH train DataLoader: loads 
    - "train_rm_with_reward_score_dataset.pt", "valid_rm_with_reward_score_dataset.pt", "test_rm_with_reward_score_dataset.pt" 
    - (dataloader~ 6512*8 ~ 52091, 1447*4 ~ 5788, 3586*4 ~ 14343, -> 8,4,4 batch_size)
    - populate "prompt" column from prompt_without_response, right padding ***
    ```
    Question: what is the total list of records discharged by jerry lee lewis
    <SPARQL> 
    'generated_sparql'
    ```
    - SCHEMA: ['prompt', 
                'ip_org_token_ids', 'ip_org_text_lst', 'ip_modf_token_ids', 'ip_modf_text_lst',   
                'lbl_org_token_ids', 'lbl_org_text_lst', 'lbl_modf_token_ids', 'lbl_modf_text_lst']
    - Check the sample data
        - PENDING
- TRAIN RM model
    - X: 'ip_modf_token_ids' Y: 'reward_scores'
    - load CLM - Causal Language model (trained on new tokens)
        -  /Volumes/Jay_4TB/model_utils/models/LC_Quad/lcquad_clm_model_{model_ind}/{model_version}
        - {model_version} is "latest"
    - train the Reward Model (RM) and saved to below location
        - /Volumes/Jay_4TB/model_utils/models/LC_Quad/lcquad_rm_model_{model_ind}/{model_version}
        - {model_version} is Current timestamp and "latest"

#### Step-5.e [RM model test]
- PENDING 

***
#####################################################################<br>
RLHF ~ Reinforcement Learning with Human Feedback<br>
#####################################################################<br>
***

### Step-6 [RLHF]
- Reinforcement Learning with Human Feedback.
- Here, PPO (Proximal Policy Optimization) algorithm is used.
- Goal: It improves the SFT model parameters

#### Step-6.a [RLHF data]
- read modf_train_data.csv
- use tokenizer, generate "LCQUADRLHFDataset"
    - /Volumes/Jay_4TB/data/LC_Quad/train_rlhf_dataset.pt (52091)
    - OUTPUT SCHEMA: ['prompt_without_response']

#### Step-6.b [RLHF train]
- TORCH DataLoader: loads 
    - "train_rlhf_dataset.pt" (dataloader~ 6512*8 ~ 52091 -> 8 batch_size)
    - SCHEMA: ['input_ids', 'attention_mask', 'prompt_without_response']
    - left padding **

- [Policy Model]
    - "Policy Model" is LoRA-trained SFT model ~ instruction-tuned.
- [Reference Model]
    - It is a copy of the LoRA-trained SFT (instruction-tuned) policy.
- [Reward model]
    - It is the reward model to give score how good the generated SPARQL is
- [Value model]
    - it also gives score

```
  FOR each EPOCH:
    FOR each batch in DATALOADER:

        1) invoke the loaded "Policy Model" using ['input_ids', 'attention_mask']
        2) Policy Model generates "generated_ids" (generated_ids are the predicted SPARQL TOKEN IDs)

        3) invoke the "Reference Model" using [CONCAT(input_ids, generated_ids), CONCAT(attention_mask, generated_attention_mask)]
        4) the output will be used to generate "log_prob_old"

        5) invoke the "Policy Model" using [CONCAT(input_ids, generated_ids), CONCAT(attention_mask, generated_attention_mask)]
        6) the output will be used to generate "log_prob_new"

        7) invoke the "Reward Model" using [CONCAT(input_ids, generated_ids), CONCAT(attention_mask, generated_attention_mask)]
        8) calculate reward_score

        7) invoke the "Value Model" using [CONCAT(input_ids, generated_ids), CONCAT(attention_mask, generated_attention_mask)]
        8) calculate value_score

        9) calculate advantage = reward_score - value_score

        10) Calculate total_loss = policy_loss + value_loss
        11) policy_loss is calculated using "log_prob_old", "log_prob_new", "advantage"
        12) value_loss is calculated using "value_score", "reward_score"

        13) "Policy Model" parameters are updated
        14) "Value Model" parameters are updated

```

- the modified SFT model and saved to below location
    - /Volumes/Jay_4TB/model_utils/models/LC_Quad/lcquad_rlhf_model_{model_ind}/{model_version}
    - {model_version} is Current timestamp and "latest"
    - /Volumes/Jay_4TB/model_utils/models/LC_Quad/lcquad_inf_model_{model_ind}/{model_version}
    - {model_version} is Current timestamp and "latest"


***
#####################################################################<br>
Inference ~ SPARQL Generation<br>
#####################################################################<br>
***

### Step-7 [Inference ~ SPARQL Generation]
- Goal: it generates FINAL SPARQL output (used test data only)

#### Step-7.a [Inferenc data]
- read "modf_test_data.csv"
- use tokenizer, generate "LCQUADINFDataset"
    - /Volumes/Jay_4TB/data/LC_Quad/test_inf_dataset.pt (14343)
    - OUTPUT SCHEMA: ['question', 'original_sparql', 'prompt_without_response']

#### Step-7.b [Inference ~ SPARQL Generation]
- TORCH DataLoader: loads 
    - "test_inf_dataset.pt" (dataloader~ 3586*4 ~ 14343 -> 4 batch_size)
    - SCHEMA: ['question', 'original_sparql', 'prompt_without_response', 'ip_modf_token_ids']
    - left padding **
- load Final model for inference
    - /Volumes/Jay_4TB/model_utils/models/LC_Quad/lcquad_inf_model_{model_ind}/{model_version}
    - {model_version} is "latest"
- Calculate score (how good the generated SPARQL is?)
    - Canonical Exact Match
    - BLEU
    - Token-level Precision / Recall / F1
    - Triple-Pattern Precision / Recall / F1 
