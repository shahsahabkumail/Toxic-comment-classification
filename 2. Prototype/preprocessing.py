import re

def lower(text):
    return text.lower()
def rm_num(text):
    return re.sub(r'\d+' , "" , text)
def rm_url(text):
    return re.sub(r'https?://\S+|www\.\S+', "" , text)
def rm_pn(text):
    return re.sub(r'[^\w\s]', "" , text)
def rm_wh(text):
    return text.strip()

def preprocessing_text(text,
               use_lower=False,
               use_rm_num=False,
               use_rm_url=False,
               use_rm_pn=False,
               use_rm_wh=False):

    if use_lower:
        text = lower(text)
    if use_rm_num:
        text = rm_num(text)
    if use_rm_url:
        text = rm_url(text)
    if use_rm_pn:
        text = rm_pn(text)
    if use_rm_wh:
        text = rm_wh(text)

    return text