# analyzer.py
import re
import pandas as pd

def analyze_text_needs(input_data):
    if isinstance(input_data, pd.DataFrame):
       
        text_sample = " ".join(input_data.iloc[:100].astype(str).values.flatten())
    else:
        text_sample = input_data

    suggestions = {
        "use_lower": True,
        "use_rm_num": bool(re.search(r'\d', text_sample)),
        "use_rm_url": bool(re.search(r'https?://\S+|www\.\S+', text_sample)),
        "use_rm_pn": bool(re.search(r'[^\w\s]', text_sample)),
        "use_rm_wh": text_sample.startswith(" ") or text_sample.endswith(" ") or "  " in text_sample,

        "use_synonym": len(text_sample.split()) < 10, 
        "use_noise": False 
    }
    
    return suggestions