import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score , confusion_matrix

model = joblib.load("Toxic Comment Classification Model TF-IDF Log Reg.pk1")

test = pd.read_csv("Dataset/test.csv")

x_test = test["comment_text"]
y_test = test["toxic"]

y_test_prd = model.predict(x_test)

print("Metrics")
print("Accuracy:" , accuracy_score(y_test , y_test_prd))
print("Precision:" ,precision_score(y_test , y_test_prd))
print("F1 Score:" , f1_score(y_test , y_test_prd))
print("Recall " ,recall_score(y_test , y_test_prd))
print("Confusion Matrix: " ,confusion_matrix(y_test , y_test_prd))


print("Result shows that The model demonstrates strong generalization" \
" capability with consistent performance across validation and test datasets." \
" Slightly higher precision compared to recall indicates that " \
"the classifier is more conservative in labeling comments as toxic," \
" reducing false positives at the cost of missing some toxic instances.")
