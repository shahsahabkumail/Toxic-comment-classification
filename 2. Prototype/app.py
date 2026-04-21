
import streamlit as st
import pandas as pd
from preprocessing import preprocessing_text
from augmentation import augmentation
import joblib
#from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import torch
import torch.nn.functional as F
from analyzer import suggestions

@st.cache_resource
def load_models():
    log_reg = joblib.load("Toxic Comment Classification Model TF-IDF Log Reg.pk1")
    
    from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
    tokenizer = DistilBertTokenizerFast.from_pretrained("./toxic_distilbert")
    bert_model = DistilBertForSequenceClassification.from_pretrained("./toxic_distilbert")
    
    return log_reg, tokenizer, bert_model


### Staging

if "stage" not in st.session_state:
    st.session_state.stage = 1
if "processed_df" not in st.session_state:
    st.session_state.processed_df = None
if "processed_text" not in st.session_state:
    st.session_state.processed_text = None
if "processed_column" not in st.session_state:
    st.session_state.processed_column = None
if "suggestions" not in st.session_state:
    st.session_state.suggestions = {}

#### STAGE 1: Input, Preprocessing, Augmentation   #########

if st.session_state.stage == 1:

    st.title("Toxic Comment Classification")

    InputData = st.text_input("Enter Comments")
    InputFile = st.file_uploader("Upload CSV file ", type=["csv"], accept_multiple_files=False)
    
    if InputData and len(InputData) > 2000:
        st.warning(f"Input is too long! Only the first {2000} characters will be used.")
        InputData = InputData[:2000]
    
    mainInput = None
    augmented_text = None

    if InputFile is not None:
        readFile = pd.read_csv(InputFile)
        st.success("File Uploaded Successfully")
        st.dataframe(readFile.head())
        st.write("Size: ", readFile.shape)
        mainInput = readFile
    elif InputData:
        st.write("Your Input: ", InputData)
        mainInput = InputData

    if mainInput is not None:
        current_hash = hash(str(mainInput))
        if st.session_state.get("last_input_hash") != current_hash:
            st.session_state.suggestions = suggestions(mainInput)
            st.session_state.last_input_hash = current_hash
            for i, j in st.session_state.suggestions.items():
                st.session_state[i] = j

        st.subheader("Preprocessing Options")
        col1, col2, col3 = st.columns(3)
        with col1:
            use_lower = st.checkbox("Lowercase", value=st.session_state.suggestions.get("use_lower", False))
            use_rm_num = st.checkbox("Remove Numbers", value=st.session_state.suggestions.get("use_rm_num", False))
        with col2:
            use_rm_url = st.checkbox("Remove URLs", value=st.session_state.suggestions.get("use_rm_url", False))
            use_rm_pn = st.checkbox("Remove Punctuation", value=st.session_state.suggestions.get("use_rm_pn", False))
        with col3:
            use_rm_wh = st.checkbox("Remove Extra Whitespace", value=st.session_state.suggestions.get("use_rm_wh", False))

        st.subheader("Augmentation Options")
        col4, col5, col6 = st.columns(3)
        with col4:
            use_synonym = st.checkbox("Synonym Replace", value=st.session_state.suggestions.get("use_synonym", False))
            use_insertion = st.checkbox("Random Insertion", value=st.session_state.suggestions.get("use_insertion", False))
            use_swap = st.checkbox("Random Swap", value=st.session_state.suggestions.get("use_swap", False))
        with col5:
            use_delete = st.checkbox("Random Delete", value=st.session_state.suggestions.get("use_delete", False))
            use_shuffle = st.checkbox("Sentence Shuffle", value=st.session_state.suggestions.get("use_shuffle", False))
        with col6:
            use_crop = st.checkbox("Sentence Crop", value=st.session_state.suggestions.get("use_crop", False))
            use_noise = st.checkbox("Noise Injection", value=st.session_state.suggestions.get("use_noise", False))


    # main input csv to be preffered
    # if mainInput is not None:
    #     st.subheader("Preprocessing Options")
    #     col1 , col2 , col3 = st.columns(3)
    #     with col1:
    #         use_lower = st.checkbox("Lowercase")
    #         use_rm_num = st.checkbox("Remove Numbers")
    #     with col2:
    #         use_rm_url = st.checkbox("Remove URLs")
    #         use_rm_pn = st.checkbox("Remove Punctuation")
    #     with col3:
    #         use_rm_wh = st.checkbox("Remove Extra Whitespace")

    #     st.subheader("Augmentation Options (Use with caution as it may alter the meaning of the text)")
    #     col4 , col5 , col6 = st.columns(3)
    #     with col4:
    #         use_synonym = st.checkbox("Synonym Replace")
    #         use_insertion = st.checkbox("Random Insertion")
    #         use_swap = st.checkbox("Random Swap")
    #     with col5:
    #         use_delete = st.checkbox("Random Delete")
    #         use_shuffle = st.checkbox("Sentence Shuffle")
    #     with col6:
    #         use_crop = st.checkbox("Sentence Crop")
    #         use_noise = st.checkbox("Noise Injection")

        if isinstance(mainInput, str):

            preprocessed_text = preprocessing_text(
                mainInput,
                use_lower,
                use_rm_num,
                use_rm_url,
                use_rm_pn,
                use_rm_wh
            )

            augmented_text = augmentation(
                preprocessed_text,
                use_synonym,
                use_insertion,
                use_swap,
                use_delete,
                use_shuffle,
                use_crop,
                use_noise
            )

            st.write("Final Output:")
            st.write(augmented_text)

        elif isinstance(mainInput, pd.DataFrame):

            df = mainInput.copy()

            text_col = df.select_dtypes(include=["object"]).columns.tolist()

            if len(text_col) == 0:
                st.error("No text column detected in uploaded CSV.")
            else:
                if len(text_col) == 1:
                    col_name = text_col[0]
                    st.info(f"Auto-detected text column: {col_name}")
                else:
                    col_name = st.selectbox("Select Text Column", text_col)

                df[col_name] = df[col_name].astype(str)

                df[col_name] = df[col_name].apply(
                    lambda x: preprocessing_text(
                        x,
                        use_lower,
                        use_rm_num,
                        use_rm_url,
                        use_rm_pn,
                        use_rm_wh
                    )
                )

                df[col_name] = df[col_name].apply(
                    lambda x: augmentation(
                        x,
                        use_synonym,
                        use_insertion,
                        use_swap,
                        use_delete,
                        use_shuffle,
                        use_crop,
                        use_noise
                    )
                )

                st.write("Processed Data Preview:")
                st.dataframe(df.head())

                st.session_state.processed_df = df
                st.session_state.processed_column = col_name
    if st.button("Proceed to Prediction"):
        if mainInput is None or (isinstance(mainInput, str) and not mainInput.strip()):
            st.error("Please enter some text or upload a file first.")
        elif isinstance(mainInput, str):
            if augmented_text:
                st.session_state.processed_text = augmented_text
                st.session_state.stage = 2
                st.rerun()
            else:
                st.error("The processed text is empty! Check your settings.")
        elif isinstance(mainInput, pd.DataFrame):
            if st.session_state.processed_df is None:
                st.error("Dataframe processing failed. Please check your settings.")
            else:
                st.session_state.processed_text = augmented_text
                st.session_state.stage = 2
                st.rerun()
            


##### Stage 1: Comlete ###### No changes needed####

#### STAGE 2: Model Prediction   #########
elif st.session_state.stage == 2:

    st.title("Model Prediction")

    model_choice = st.selectbox(
        "Choose a model:",
        ["TF-IDF + Logistic Regression", "DistilBERT"]
    )
    log_reg, tokenizer, bert_model = load_models()
    if model_choice == "TF-IDF + Logistic Regression":
        #model = joblib.load("Toxic Comment Classification Model TF-IDF Log Reg.pk1")
        #tokenizer = None
        model = log_reg
    else:
        # importing after selection to save memory if not needed
        # from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
        # import torch
        # import torch.nn.functional as F

        # tokenizer = DistilBertTokenizerFast.from_pretrained("./toxic_distilbert")
        #model = DistilBertForSequenceClassification.from_pretrained("./toxic_distilbert")
        
        model = bert_model
        model.eval()


    if st.session_state.processed_df is not None:

        df = st.session_state.processed_df.copy()
        text_col = st.session_state.processed_column

        if model_choice == "TF-IDF + Logistic Regression":

            predictions = model.predict(df[text_col])
            probabilities = model.predict_proba(df[text_col])
            confidences = probabilities.max(axis=1) * 100

        else:
            predictions = []
            confidences = []

            for text in df[text_col].astype(str):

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

                predicted_class = torch.argmax(probs, dim=1).item()
                confidence_score = torch.max(probs).item() * 100

                predictions.append(predicted_class)
                confidences.append(confidence_score)

        df["prediction"] = ["Toxic" if p == 1 else "Non-Toxic" for p in predictions]
        df["confidence (%)"] = confidences

        st.subheader("Prediction Results")
        st.dataframe(df.head(20))

        st.write("Total rows:", len(df))
        st.write("Toxic:", (df["prediction"] == "Toxic").sum())
        st.write("Non-Toxic:", (df["prediction"] == "Non-Toxic").sum())

        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Predictions CSV",
            data=csv,
            file_name="predictions.csv",
            mime="text/csv"
        )

    else:

        text = st.session_state.processed_text
        st.write("Input Text:")
        st.info(text)

        if model_choice == "TF-IDF + Logistic Regression":

            prediction = model.predict([text])[0]
            probability = model.predict_proba([text])[0]
            confidence = max(probability) * 100

        else:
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

            prediction = torch.argmax(probs, dim=1).item()
            confidence = torch.max(probs).item() * 100

        if prediction == 1:
            st.error("Toxic Comment Detected")
        else:
            st.success("Non-Toxic Comment")

        st.write(f"Confidence: {confidence:.2f}%")
##### Stage 2: Complete ###### No changes needed####


##### back button to stage 1 ######
    if st.button("Go Back"):
        st.session_state.stage = 1
        st.session_state.processed_text = None
        st.session_state.processed_df = None
        st.session_state.processed_column = None
        st.rerun()
