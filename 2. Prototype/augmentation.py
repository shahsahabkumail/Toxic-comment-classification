import random
from nltk.corpus import wordnet as wn

def synonym_replace(text):
    words = text.split()
    #print(words)
    if not words: return text
    r_word = random.choice(words)
    try:
        syn = wn.synsets(r_word)
        if syn:
            synn = syn[0].lemmas()[0].name().replace('_', ' ')
            # Replace only the specific chosen word
            new_words = [synn if w == r_word else w for w in words]
            return " ".join(new_words)
    except:
        return text

def random_insertion(text):
    words = text.split()
    r_word = random.choice(words)
    try:
        syn = wn.synsets(r_word)
    except:
        return text
    if syn:
        synn = syn[0].lemmas[0].name()
        pos = random.randint(0,len(words))
        words.insert(pos,synn)
    return ' '.join(words)
        
def random_swap(text , n=1):
    words = text.split()
    if len(words) < 2:
        return text 
    for i in range(n):
        i1, i2 = random.sample(range(len(words)),2)
        words[i1] , words[i2] = words[i2] , words[i1]
    return " ".join(words)

def random_delete(text, p=.1):
    words =text.split()
    if len(words)==0:
        return text
    out = []
    for i in words:
        chance = random.random()
        if chance>p:
            out.append(i)
    #print(out)
    if len(out)==0:
        return random.choice(words)
    return " ".join(out)

def sen_shuffle(text):
    sen = text.split(". ")
    if len(sen)<=1:
        return text
    random.shuffle(sen)
    return '. '.join(sen)

def sen_crop(text,min_s=1):
    sen = text.split(". ")
    if len(sen)<=min_s:
        return text
    n = random.randint(min_s , len(sen))
    crop = random.sample( sen , n )
    return ". ".join(crop)

def noise(text,prob=0.1):
    noisy = ''
    for i in text:
        if random.random() < prob:
            noisy += random.choice("abcdefghijklmnopqrstuvwxyz0123456789")
        else:
            noisy += i
    return noisy

def augmentation(text,
                       use_synonym=False,
                       use_insertion=False,
                       use_swap=False,
                       use_delete=False,
                       use_shuffle=False,
                       use_crop=False,
                       use_noise=False):

    if use_synonym:
        text = synonym_replace(text)
    if use_insertion:
        text = random_insertion(text)
    if use_swap:
        text = random_swap(text)
    if use_delete:
        text = random_delete(text)
    if use_shuffle:
        text = sen_shuffle(text)
    if use_crop:
        text = sen_crop(text)
    if use_noise:
        text = noise(text)

    return text