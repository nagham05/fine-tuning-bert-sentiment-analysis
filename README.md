## **Project Overview**

The goal of this notebook is to perform **Sentiment Analysis** on airline-related tweets. It classifies text into three distinct categories: **Positive**, **Negative**, and **Neutral**.

### **Key Technologies**

* **Model**: `bert-base-cased`
* **Libraries**: `transformers`, `datasets`, `pandas`, `numpy` , `torch`, `scikit-learn`
* **Hardware Support**: Configured for GPU/MPS acceleration during inference

---

## **Data Pipeline**

### **1. Data Preparation**

The notebook utilizes the `Tweets.csv` dataset. The following cleaning steps are performed:

* **Feature Selection**: Only the `text` and `airline_sentiment` columns are retained.
* **Label Encoding**: Sentiment labels are mapped to integers:
* `negative`  **0**
* `positive`  **1**
* `neutral`  **2**


* **Storage**: The cleaned data is saved as `data.csv` for compatibility with Hugging Face loaders.

### **2. Hugging Face Dataset Conversion**

To optimize for training, the CSV is converted into a `DatasetDict`.

* **Train/Test Split**: 70% training, 30% testing.
* **Tokenization**: Uses the `AutoTokenizer` for `bert-base-cased` with truncation enabled to handle varying sentence lengths.

---

## **Model Training**

### **Model Architecture**

The notebook loads `BertForSequenceClassification` with a classification head initialized for **3 labels**.

* **Total Parameters**: ~108 Million.
* **Trainable Layers**: All layers are set to trainable by default.

### **Training Configuration**

The `Trainer` API is configured with the following hyperparameters:

* **Epochs**: 3
* **Batch Size**: 16 (Train), 64 (Eval)
* **Strategies**: Evaluation and Saving are performed at the end of every epoch.
* **Metrics**: Accuracy and Micro-F1 score.

---

## **Performance & Results**

### **Training Logs**

| Epoch | Training Loss | Validation Loss | Accuracy | F1 Score |
| --- | --- | --- | --- | --- |
| 1 | 0.2517 | 0.6234 | 83.31% | 0.8331 |
| 2 | 0.2025 | 0.6283 | 83.01% | 0.8301 |
| 3 | 0.1489 | 0.7863 | **84.04%** | **0.8404** |

*Note: The final training run achieved a total training loss of approximately 0.175.*

---

## **Inference**

The notebook demonstrates how to load a saved checkpoint using the `pipeline` API for real-world predictions.

**Example output format:**

```python
[{'label': 'LABEL_2', 'score': 0.9692}, # Neutral
 {'label': 'LABEL_0', 'score': 0.9988}] # Negative

```

---

## **How to Use**

1. **Install Dependencies**: Ensure `transformers`, `datasets`, and `torchinfo` are installed.
2. **Dataset**: Place `Tweets.csv` in the root directory.
3. **Run Pipeline**: Execute cells sequentially to clean data, tokenize, train, and evaluate.
4. **Checkpoints**: Trained models are stored in the `training_dir` folder.

**Would you like me to help you write a Python script to automate the inference process for new tweets using your saved model?**
