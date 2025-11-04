# import pandas as pd
# import re
# from transformers import AutoTokenizer, AutoModel
# import torch
# import numpy as np
# from sklearn.feature_extraction.text import TfidfVectorizer

# def clean_text(text):
#     text = text.lower()
#     text = re.sub(r'\d+', '', text)  # Remove numbers
#     text = re.sub(r'\W+', ' ', text)  # Remove punctuation
#     text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
#     return text.strip()

# def embed_text(text):
#     inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
#     with torch.no_grad():
#         outputs = model(**{k: v.to(device) for k, v in inputs.items()})
#     return outputs.last_hidden_state.mean(dim=1).squeeze().numpy()

# def bert():
#     df = pd.read_excel('data/marrow_test.xlsx')
#     df['Accession_date'] = pd.to_datetime(df['Accession_date'])

#     cutoff_date = pd.Timestamp('2022-09-29')

#     df = df.loc[df['Accession_date'] > cutoff_date]

#     print("Dropping nulls...")
#     df = df.dropna(subset=['Text'])
#     print("Dropped nulls.")

#     print(df.shape)

#     texts = df['Text']

#     # labels = df['Diagnosis']

#     df['cleaned_text'] = df['Text'].apply(clean_text)

#     print("Loading BERT...")
#     tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
#     model = AutoModel.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")

#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     model.to(device)

#     print("Embedding...")
#     embeddings = np.array([embed_text(t) for t in df['cleaned_text']])

#     print(embeddings)


# def tfidf(df):
#     vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1,2))
#     X = vectorizer.fit_transform(df['cleaned_text'])
#     return X

# def main():
#     df['cleaned_text'] = df['Text'].apply(clean_text)



import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report


df = pd.read_csv("working/text.csv", encoding='ISO-8859-1')


# temp 
# df = pd.read_csv("data/text.csv", encoding='ISO-8859-1')
# df = pd.read_csv("working/marrow_test_all_columns.csv", encoding='ISO-8859-1')


print(df['Text'].head())


# nltk.download('punkt')
# nltk.download('punkt_tab')
# nltk.download('wordnet')
# nltk.download('stopwords')

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)  # remove punctuation and digits
    tokens = nltk.word_tokenize(text)
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in stop_words]
    return " ".join(tokens)

df['clean_description'] = df['Text'].astype(str).apply(clean_text)


def label_description(text):
    text = text.lower()
    if "suspicious" in text:
        return 2
    elif "fails" in text or "failed" in text or "fail" in text or "no definite" in text:
        return 0
    elif "unique" in text or "clonal" in text or "demonstrates the presence" in text or "reveals" in text or "distinct population" in text or "neoplastic plasma" in text or "plasma cell neoplasm" in text or "myeloid" in text or "leukemia" in text or "lymphoma" in text or "no abberant" in text:
        return 1
    else:
        return 2

df['label'] = df['Text'].apply(label_description)

# temp working
# df.drop('clean_description', axis=1).to_excel("working/labeled-with-ambiguous.xlsx")

print("number of negative: ", df['label'].value_counts()[0])
print("number of positive: ", df['label'].value_counts()[1])
print("number of ambiguous: ", df['label'].value_counts()[2])
print("initial size: ", len(df))

# df = df.dropna(subset=['label'])  # drop ambiguous rows

rows_to_drop_index = df[df['label'] == 2].index
df.drop(rows_to_drop_index, inplace=True)


print("final size: ", len(df))

label = df.pop('label')
df.insert(0, 'label', label)
df.to_csv("working/labeled.csv")


# ML for text; probably useless

# vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=5000)
# X = vectorizer.fit_transform(df['clean_description'])
# y = df['label']


# X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

# model = LogisticRegression(max_iter=1000)
# model.fit(X_train, y_train)

# y_pred = model.predict(X_test)
# print(classification_report(y_test, y_pred))


# def predict_clonal_presence(text):
#     cleaned = clean_text(text)
#     X_new = vectorizer.transform([cleaned])
#     return model.predict(X_new)[0]

# example = "Flow cytometric analysis fails to identify clonal populations"
# print(predict_clonal_presence(example))  # ➝ 0

# example = "Flow cytometric analysis reveals the presence of abnormal cell populations"
# print(predict_clonal_presence(example))  # ➝ 1


# if __name__ == "__main__":
#     main()