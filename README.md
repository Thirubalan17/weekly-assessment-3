# Deep Learning & NLP — Weekly Assessment

This repository contains implementations covering neural network fundamentals, PyTorch training pipelines, classical NLP baselines with word embeddings, and fine-tuning/serving Transformer models with FastAPI.

---

## Project Overview & Design Decisions

### Task 1: Neural Network Fundamentals (`Task_1.ipynb`)
- **2-4-1 NumPy MLP on XOR:** Built from scratch using ReLU in the hidden layer, Sigmoid in the output layer, and Binary Cross-Entropy loss (`lr=0.5`, `5000` epochs).
- **Learning Rate Analysis:** Demonstrated smooth convergence at `lr=0.5`, slow learning at `lr=0.01`, and instability/divergence at `lr=5.0`.
- **Autograd & Regularisation:** Verified manual gradient calculations (`w.grad = -32.0`, `b.grad = -16.0`) using PyTorch autograd and documented Dropout, BatchNorm, and Early Stopping.

### Task 2: PyTorch Training Pipeline (`Task_2.ipynb`)
- **Data Handling:** Scaled the Breast Cancer dataset using `StandardScaler` (fit only on training data to avoid leakage) and wrapped it in a custom `CsvDataset` class with `DataLoader` (`batch_size=32`).
- **Model & Training:** Built an `MLP` (`Linear` + `BatchNorm1d` + `ReLU` + `Dropout`), trained with Adam and early stopping, saved `state_dict`, and verified identical evaluation accuracy upon reloading in `.eval()` mode.

### Task 3: Classical NLP Baseline & Embeddings (`Task3.ipynb`)
- **Baseline:** Cleaned 320 support tickets (lowercasing, punctuation removal, tokenization) and trained a `TfidfVectorizer` + `LogisticRegression` pipeline, inspecting top keywords per class.
- **Embeddings:** Trained Word2Vec to verify semantic similarity (`king - man + woman -> queen`) and compared averaged sentence embeddings against TF-IDF features.

### Task 4: Transformers — Fine-Tuning & FastAPI Serving (`Task_4.py` & `app.py`)
- **Tokenization & Pipelines:** Inspected DistilBERT sub-word tokens, `input_ids`, and `attention_mask`, and ran pre-trained `sentiment-analysis` and `ner` pipelines.
- **Fine-Tuning & Model Choice:** Fine-tuned `distilbert-base-uncased` (an **encoder-only** model suited for bidirectional text classification rather than GPT's autoregressive text generation) using the Hugging Face `Trainer` API and saved the model to `./saved_ticket_model`.

| Metric | TF-IDF + Logistic Regression | Fine-Tuned DistilBERT (3 Epochs) |
| :--- | :---: | :---: |
| **Accuracy** | `1.00` | `1.00` |
| **Macro F1 Score** | `1.00` | `1.00` |
| **Training Time** | `~0.015 s` | `48.82 s` |
| **Inference Time (64 val texts)** | `~0.002 s` | `1.1474 s` |

---

## Setup & Installation (Windows PowerShell)

Open **PowerShell** in your project folder (`C:\Users\Dell\Downloads\weeklytask\deeplearning\weekly_assessment`) and install the required packages:

```powershell
python -m pip install numpy matplotlib torch scikit-learn gensim datasets transformers "accelerate>=1.1.0" fastapi uvicorn
```

---

## How to Run Task 4 & Serve the FastAPI Endpoint (PowerShell)

> **Important:** You must run `Task_4.py` **first** so it trains and saves the `./saved_ticket_model` folder that `app.py` loads at startup.

### Step 1: Fine-Tune and Save the Model
Run `Task_4.py` in PowerShell:
```powershell
python Task_4.py
```
Wait until training finishes (~48 seconds on CPU), then verify that the saved model folder exists:
```powershell
Test-Path .\saved_ticket_model
# Should output: True
```

### Step 2: Start the FastAPI Server
In the same PowerShell window, launch Uvicorn:
```powershell
python -m uvicorn app:app --reload
```
Keep this PowerShell window open. You should see: `Uvicorn running on http://127.0.0.1:8000`.

### Step 3: Test the API (Browser)

####  Browser (Swagger UI)
1. Open **`http://127.0.0`** in Chrome/Edge.
2. Click **`POST /predict`** → **Try it out**.
3. Enter `{"text": "I was charged twice on my credit card for my monthly invoice."}` and click **Execute** to see the `200 OK` response (`Billing`).
4. Enter `{"text": "   "}` and click **Execute** to verify the `422 Unprocessable Entity` validation error.


# 2. Empty Input Validation Check (Returns 422 Error)
Invoke-RestMethod -Uri "http://127.0.0" `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"text": "   "}'
```
