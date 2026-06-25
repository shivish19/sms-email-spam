import streamlit as st
import pickle
import string
import nltk

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
ps=PorterStemmer()

tfidf=pickle.load(open('vectorizer.pkl','rb'))
model=pickle.load(open('model.pkl','rb'))


# steps
# 1. preprocess input text
# 2. vectorize
# 3.model predict
# 4. display
def transform_text(text):
    text=text.lower()
    text=nltk.word_tokenize(text)

    y=[]
    for  i in text:
        if i.isalnum():
            y.append(i)

    text=y[:]  #list copy
    y.clear()
    for i in text:
        if i not  in stopwords.words('english') and i not in string.punctuation :
            y.append(i)

    text=y[:]
    y.clear()


    for i in text:
        y.append(ps.stem(i))


        
    return " ".join(y)

st.title("Email/SMS Classifier")
input_text= st.text_input("Enter you text: ")

if st.button('Predict'):
        
    transformed_text=transform_text(input_text)

    # vectorize
    vectorized_text=tfidf.transform([transformed_text])

    # model test
    result=model.predict(vectorized_text)[0]

    if result==1:
        st.header('spam')
    else:
        st.header('not spam')


