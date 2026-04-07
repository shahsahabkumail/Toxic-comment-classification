import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


test = pd.read_csv("test.csv")

x_test = test["comment_text"].astype(str)
y_test = test["toxic"]


model_path = r"D:\fyp\FYP\prototype\toxic_distilbert"

tokenizer = DistilBertTokenizerFast.from_pretrained(model_path)
model = DistilBertForSequenceClassification.from_pretrained(model_path)

model.eval()

predictions = []
confidences = []

for text in x_test:

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probs = F.softmax(outputs.logits, dim=1)

    pred = torch.argmax(probs, dim=1).item()
    confidence = torch.max(probs).item()

    predictions.append(pred)
    confidences.append(confidence)

print("\nMetrics")
print("Accuracy :", accuracy_score(y_test, predictions))
print("Precision:", precision_score(y_test, predictions))
print("Recall   :", recall_score(y_test, predictions))
print("F1 Score :", f1_score(y_test, predictions))
print("Confusion Matrix:\n", confusion_matrix(y_test, predictions))


predictions = np.array(predictions)

fp = np.where((y_test == 0) & (predictions == 1))[0]
fn = np.where((y_test == 1) & (predictions == 0))[0]

fp_samples = x_test.iloc[fp][:10]
fn_samples = x_test.iloc[fn][:10]

print("\nFalse Positives (Non-toxic predicted as Toxic):")
print(fp_samples)

print("\nFalse Negatives (Toxic predicted as Non-toxic):")
print(fn_samples)


confidences = np.array(confidences)

print("\nAverage Confidence:", np.mean(confidences))
print("Lowest Confidence:", np.min(confidences))
print("Highest Confidence:", np.max(confidences))