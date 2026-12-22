import time
from datasets import Dataset
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    pipeline,
)


## DistilBERT Tokenizer (2 Sentences) & Pipelines (3 Sentences )

model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

print("--- 1A. TOKENIZER OUTPUT (2 SENTENCES) ---")
for s in [
    "My billing invoice is wrong.",
    "App crashes on login.",
]:
  enc = tokenizer(s)
  print(f"Text:           {s}")
  print(f"Tokens:         {tokenizer.convert_ids_to_tokens(enc['input_ids'])}")
  print(f"Input IDs:      {enc['input_ids']}")
  print(f"Attention Mask: {enc['attention_mask']}\n")

print("--- 1B. SENTIMENT & NER PIPELINES (3 SENTENCES EACH) ---")
sent_pipe = pipeline("sentiment-analysis")
for s in [
    "Support solved my problem fast!",
    "Worst service ever.",
    "The update arrived today.",
]:
  res = sent_pipe(s)[0]
  print(f"Sentiment: '{s}' -> {res['label']} ({res['score']:.2f})")

ner_pipe = pipeline("ner", aggregation_strategy="simple")
for s in [
    "Ravi works at Zoho in Chennai.",
    "Priya visited Bengaluru yesterday.",
    "Google launched Gemini in India.",
]:
  ents = [(e["word"], e["entity_group"]) for e in ner_pipe(s)]
  print(f"NER:       '{s}' -> {ents}")


## Prepare 320-Row Ticket Dataset & Split

templates = {
    0: [
        "Charged twice on my credit card for monthly invoice.",
        "Send a refund for the extra billing payment.",
    ],
    1: [
        "Mobile app crashes when uploading a PDF file.",
        "Getting a 500 server error on the dashboard API.",
    ],
    2: [
        "Forgot my password and reset email is not arriving.",
        "Help unlock my user account and two factor login.",
    ],
    3: [
        "Courier package delayed in transit for five days.",
        "Tracking shows delivered but parcel never arrived.",
    ],
}
label_names = ["Billing", "Technical", "Account", "Delivery"]

texts, labels = [], []
mods = ["urgent", "please check", "today", "support request"]
for i in range(320):
  cls = i % 4
  texts.append(f"{mods[i % 4]} {templates[cls][i % 2]}")
  labels.append(cls)

X_train, X_val, y_train, y_val = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)


## Baseline: TF-IDF + Logistic Regression (Timed)

t0 = time.time()
vec = TfidfVectorizer()
X_tr_tfidf = vec.fit_transform(X_train)
clf = LogisticRegression(max_iter=1000).fit(X_tr_tfidf, y_train)
tfidf_train_time = time.time() - t0

t0 = time.time()
tfidf_preds = clf.predict(vec.transform(X_val))
tfidf_inf_time = time.time() - t0

tfidf_acc = accuracy_score(y_val, tfidf_preds)
tfidf_f1 = f1_score(y_val, tfidf_preds, average="macro")


## Fine-Tune DistilBERT with Trainer API (Timed) & Save Model

train_ds = Dataset.from_dict({"text": X_train, "label": y_train})
val_ds = Dataset.from_dict({"text": X_val, "label": y_val})


def tok_fn(batch):
  return tokenizer(batch["text"], truncation=True, padding=True)


train_ds = train_ds.map(tok_fn, batched=True)
val_ds = val_ds.map(tok_fn, batched=True)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=4,
    id2label={i: n for i, n in enumerate(label_names)},
    label2id={n: i for i, n in enumerate(label_names)},
)


def compute_metrics(eval_pred):
  logits, y_true = eval_pred
  preds = np.argmax(logits, axis=-1)
  return {
      "accuracy": accuracy_score(y_true, preds),
      "macro_f1": f1_score(y_true, preds, average="macro"),
  }


args = TrainingArguments(
    output_dir="./tmp_bert",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    eval_strategy="epoch",
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
)

t0 = time.time()
trainer.train()
bert_train_time = time.time() - t0

t0 = time.time()
bert_out = trainer.predict(val_ds)
bert_inf_time = time.time() - t0

bert_preds = np.argmax(bert_out.predictions, axis=-1)
bert_acc = accuracy_score(y_val, bert_preds)
bert_f1 = f1_score(y_val, bert_preds, average="macro")

# Save model & tokenizer for FastAPI
save_dir = "./saved_ticket_model"
trainer.save_model(save_dir)
tokenizer.save_pretrained(save_dir)

print("\n--- MODEL COMPARISON ---")
print(
    f"TF-IDF     | Acc: {tfidf_acc:.2f} | Macro F1: {tfidf_f1:.2f} | Train:"
    f" {tfidf_train_time:.3f}s | Inf: {tfidf_inf_time:.4f}s"
)
print(
    f"DistilBERT | Acc: {bert_acc:.2f} | Macro F1: {bert_f1:.2f} | Train:"
    f" {bert_train_time:.2f}s | Inf: {bert_inf_time:.4f}s"
)
