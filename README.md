# NLP CA4 – Question 2: Supervised Fine-Tuning (SFT) with LoRA

This project corresponds to **Course Assignment 4 – Question 2 (CA4 Q2)** for the **Natural Language Processing (NLP)** course.  
The assignment focuses on **fine-tuning a large language model (LLM)** using **Supervised Fine-Tuning (SFT)** with **LoRA (Low-Rank Adaptation)** and then evaluating the model both **qualitatively** and **quantitatively**.

The notebook is written in Persian and follows the official assignment instructions step by step. This README mirrors the **exact structure of the notebook** so it is clear what each part is about and what is expected in the solution.

---

## Repository Structure

```
CA4/
├── NLP_CA4_Q2_Kashani_810101490.ipynb   # Main notebook (instructions + implementation)
└── README.md                           # This file
```

> Any required datasets or model checkpoints should be placed in the same directory or in a `data/` subfolder, according to the paths used inside the notebook.

---

## Goal of the Assignment

The main goals of CA4 Q2 are:

- Become familiar with a real instruction-following dataset
- Load and inspect a pre-trained language model and its tokenizer
- Prepare data for **Supervised Fine-Tuning (SFT)**
- Configure and apply **LoRA** for parameter-efficient fine-tuning
- Train the model using SFT + LoRA
- Merge and save the adapted weights
- Evaluate the fine-tuned model:
  - Qualitatively (manual inspection of outputs)
  - Quantitatively (using the `ifeval` benchmark via `lm-evaluation-harness`)

---

## Notebook Structure (Mapped to Assignment Sections)

The notebook is divided into **four main sections**, exactly as specified in the assignment.

---

### Part 1: Familiarization with Data and Model

#### 1. Loading and Inspecting the Dataset
In this section, the notebook:
- Loads the instruction-following dataset
- Inspects sample entries
- Analyzes the structure of prompts and responses
- Verifies that the data format is suitable for instruction tuning

The goal is to understand **what kind of supervision signal** is provided to the model.

#### 2. Comparing Different Tokenizers
Here, different tokenizers are tested and compared in terms of:
- Tokenization behavior
- Token counts
- How prompts and responses are segmented

This helps motivate the choice of tokenizer for training.

#### 3. Loading the Model
In this step:
- A pre-trained language model is loaded (e.g., from HuggingFace)
- The model configuration and size are inspected
- The model is prepared for fine-tuning (e.g., moved to device, set to train mode)

#### 4. Inspecting the Chat Template
The notebook examines:
- The chat / instruction template used by the model
- How user and assistant messages are formatted
- How this template should be applied to the dataset samples before training

This is crucial for **instruction-following behavior**.

---

### Part 2: Preparation and Configuration

#### 1. Preparing the Data for SFT
This section:
- Converts raw dataset samples into the final training format
- Applies the chat template to each example
- Tokenizes inputs and outputs
- Builds the final training dataset ready for SFT

#### 2. Defining the LoRA Configuration
Here, the LoRA setup is defined, including:
- Target modules (e.g., attention layers, projection layers)
- Rank (r)
- Alpha
- Dropout
- Which parameters are frozen vs. trainable

This enables **parameter-efficient fine-tuning** instead of full fine-tuning.

#### 3. Setting Training Hyperparameters
The notebook configures:
- Learning rate
- Batch size
- Number of epochs / steps
- Optimizer and scheduler
- Logging and checkpointing options

These choices control training stability and performance.

---

### Part 3: Model Training

#### 1. Running SFT with LoRA
In this part:
- The training loop is launched
- The model is fine-tuned on the prepared dataset
- Training loss and logs are monitored

Only the LoRA parameters are updated, keeping the base model mostly frozen.

#### 2. Saving and Merging LoRA Weights
After training:
- The LoRA adapters are saved
- They are merged into the base model weights
- The final fine-tuned model is saved for inference and evaluation

---

### Part 4: Performance Evaluation

#### 1. Qualitative Evaluation
The notebook performs:
- Manual prompt testing
- Comparison of model outputs before and after fine-tuning
- Analysis of improvements in instruction-following behavior

This gives an **intuitive understanding** of what the model learned.

#### 2. Quantitative Evaluation with `ifeval`
For objective evaluation:
- The `lm-evaluation-harness` tool is used
- The `ifeval` benchmark is run
- Scores before and after fine-tuning are compared

This provides a **numeric measure** of performance gains from SFT + LoRA.

---

## Tools and Libraries

The notebook typically uses:

- Python
- PyTorch
- HuggingFace `transformers`
- HuggingFace `datasets`
- `peft` (for LoRA)
- `trl` (for SFT training, if used)
- `lm-evaluation-harness` (for evaluation)
- `numpy`, `pandas`, `tqdm`

---

## How to Run

1. Open the notebook:
```bash
jupyter notebook NLP_CA4_Q2_Kashani_810101490.ipynb
```

2. Follow and run the cells **in order**, because:
- Each section builds on the previous one
- Data preparation, configuration, training, and evaluation are sequential

3. Make sure required models and datasets can be downloaded or are available locally as specified in the notebook.

---

## Outputs

Running the notebook produces:

- Logs of dataset inspection and preprocessing
- Training logs and loss curves
- Saved LoRA adapters and merged model weights
- Qualitative example generations
- Quantitative evaluation scores from `ifeval`

All results are shown inside the notebook.

---

## Notes

- This project focuses on **parameter-efficient fine-tuning** rather than full fine-tuning.
- The main learning outcome is understanding the **full SFT pipeline**:
  data → template → tokenization → LoRA config → training → evaluation.
- Exact hyperparameters and model choices are documented inside the notebook.

---

## Troubleshooting

### Model or dataset download issues
- Make sure you have an active internet connection
- Or manually download the required resources and update paths

### Out-of-memory (OOM) errors
- Reduce batch size
- Use smaller model variants
- Enable gradient checkpointing or mixed precision if available

### Missing libraries
Install required packages, for example:
```bash
pip install torch transformers datasets peft trl tqdm
```