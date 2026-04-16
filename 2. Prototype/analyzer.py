import re
import pandas as pd

def suggestions(input_data):
    
    if isinstance(input_data, pd.DataFrame):
        # Get first 50 rows of the first text column found
        text_cols = input_data.select_dtypes(include=['object']).columns
        if len(text_cols) > 0:
            sample_text = " ".join(input_data[text_cols[0]].astype(str).head(50))
        else:
            return {}
    else:
        sample_text = str(input_data)

    # Logic-based suggestions
    suggestions = {
        "use_lower": bool(re.search(r'[A-Z]', sample_text)),  # Suggest if text has uppercase letters
        "use_rm_num": bool(re.search(r'\d', sample_text)),
        "use_rm_url": bool(re.search(r'https?://\S+|www\.\S+', sample_text)),
        "use_rm_pn": bool(re.search(r'[^\w\s]', sample_text)),
        "use_rm_wh": bool(re.search(r'\s{2,}', sample_text)),
        # Augmentation: Suggest if text is short (under ~15 words avg)
        "use_synonym": len(sample_text.split()) / 50 < 15,
        "use_noise": False, # Keep specialized ones off by default
        "use_shuffle": len(sample_text.split('.')) > 2 # Suggest if multiple sentences
    }
    
    return suggestions