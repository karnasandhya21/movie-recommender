import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = {
    'title': ['Bahubali', 'RRR', 'Pushpa', 'KGF', 'Jawan', 'Pathaan', 'Animal', 'Kalki 2898 AD', 'Devara', 'Salaar', 'Arjun Reddy', 'Geetha Govindam', 'Ala Vaikunthapurramuloo', 'Sarileru Neekevvaru'],
    'genre': ['Action Drama', 'Action Drama', 'Action Drama', 'Action Drama', 'Action Thriller', 'Action Thriller', 'Action Drama', 'SciFi Action', 'Action Drama', 'Action Thriller', 'Romance Drama', 'Romance Comedy', 'Comedy Drama', 'Comedy Action']
}
df = pd.DataFrame(movies)

tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['genre'])
similarity = cosine_similarity(tfidf_matrix)

def recommend(movie_name):
    idx = df[df['title'] == movie_name].index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    recommended = [df['title'][i[0]] for i in scores[1:6]]
    return recommended

st.title("🎬 Movie Recommendation System")
st.write("Oka movie select chey, nenu similar movies suggest chestha!")

selected = st.selectbox("Movie select chey:", df['title'])

if st.button("Recommend"):
    result = recommend(selected)
    st.write(f"**{selected}** chusav ante, ivee kuda nachuthayi:")
    for m in result:
        st.write(f"👉 {m}")