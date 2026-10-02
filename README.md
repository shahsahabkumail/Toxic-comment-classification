# Toxic-comment-classification
This project aims to develop a machine learning–based system to classify comments as toxic or non-toxic automatically.

What is this project?
This is a tool that uses Artificial Intelligence to detect "toxic" or "rude" comments in text. I built this to compare two
different ways a computer can "read" text:

The Simple Way (Logistic Regression): It counts how many times certain words appear.

The Smart Way (DistilBERT): It's a Deep Learning "Transformer" model that understands the meaning and context of a sentence.

What's in this folder?
app.py — The main code for the website (Streamlit).

toxic_distilbert/ — The "Brain" of the smart AI model (the 4 files we downloaded).

models/ — The baseline model files (.pkl files).

requirements.txt — A list of libraries the computer needs to install.

How to run it

Install the libraries: Open your terminal/command prompt and type:
Bash
pip install -r .\requirements.txt

Start the app:

Bash
streamlit run app.py
Test it: Type a sentence like "I love this project!" (Non-Toxic) or something mean to see how the models react!

########
 Note on Model Weights:
Due to file size limits, the trained DistilBERT model (model.safetensors) is stored on Google Drive. You can download it (no longer available use own distilbert model) and place it in the /2. Prototype/toxic_distilbert/ folder to run the project locally.
