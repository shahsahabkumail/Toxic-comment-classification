import pandas as pd
import numpy as np
import streamlit as st
import joblib

#models only
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


train = pd.read_csv("Dataset/train.csv")
val = pd.read_csv("Dataset/validation.csv")
#test = pd.read_csv("Dataset/test.csv")

#st.write(train.head(), train.shape , train.columns , train["toxic"].value_counts() , train.isnull().sum() , train["comment_text"].sample(5))
#st.write(val.head(), val.shape , val.columns , val["toxic"].value_counts() , val.isnull().sum() , val["comment_text"].sample(5))

x_train = train["comment_text"]
y_train = train["toxic"]
x_val = val["comment_text"]
y_val = val["toxic"]
#x_test = test["comment_text"]
#y_test = test["toxic"]

#st.write(x_train.shape, y_train.shape ,  x_test.shape , y_test.shape , x_val.shape , y_val.shape )
pipe= Pipeline([("tf_idf" , TfidfVectorizer(ngram_range=(1,2) , stop_words="english" , max_features= 30000 , lowercase=True , min_df=2)),
                ("lr" , LogisticRegression(max_iter=1500 , solver="lbfgs")) ])
pipe.fit(x_train , y_train)
st.success("training complete")

y_val_prd = pipe.predict(x_val)

st.write("Metrics")
st.write("Accuracy:" , accuracy_score(y_val , y_val_prd))
st.write("Precision:" ,precision_score(y_val , y_val_prd))
st.write("F1 Score:" , f1_score(y_val , y_val_prd))
st.write("Recall " ,recall_score(y_val , y_val_prd))
st.write("Confusion Matrix: " ,confusion_matrix(y_val , y_val_prd))

feature_names = pipe.named_steps["tf_idf"].get_feature_names_out()
coe = pipe.named_steps["lr"].coef_[0]

fp = np.where((y_val == 0) & (y_val_prd == 1))[0]
fn = np.where((y_val == 1) & (y_val_prd == 0))[0]

fp_samples = x_val.iloc[fp][:10]
fn_samples = x_val.iloc[fn][:10]

tp_ps = np.argsort(coe)[-20:]
tp_ng = np.argsort(coe)[:20]

toxic_words = feature_names[tp_ps]
non_toxic_words = feature_names[tp_ng]

st.write("Top Toxic Indicators:")
st.write(toxic_words)

st.write("Top Non-Toxic Indicators:")
st.write(non_toxic_words)

st.write("False Positives (Non-toxic predicted as Toxic):")
st.write(fp_samples)

st.write("False Negatives (Toxic predicted as Non-toxic):")
st.write(fn_samples)

joblib.dump(pipe, "Toxic Comment Classification Model TF-IDF Log Reg.pk1")
st.success("Model saved successfully!")