import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="NETFLIX - Movie Recommender", page_icon="🍿", layout="wide")

# NETFLIX STYLE CSS
st.markdown("""
<style>
.stApp { background-color: #141414 !important; }
h1 { color: #E50914 !important; font-size: 60px !important; font-weight: 900 !important; letter-spacing: 3px; }
h2, h3, p, label, span { color: white !important; }
.movie-card {
    background: linear-gradient(180deg, #2a2a2a, #1a1a1a);
    border-radius: 12px; padding: 15px; margin: 8px;
    border: 1px solid #333; text-align: center;
    min-height: 260px;
}
.movie-card:hover { border: 2px solid #E50914; transform: scale(1.03); }
.poster { font-size: 70px; }
.title { font-size: 20px; font-weight: bold; color: white; margin-top: 10px; }
.rating { color: #FFC107; font-size: 16px; }
.genre { color: #aaa; font-size: 14px; }
.stButton>button { background-color: #E50914 !important; color: white !important; font-weight: bold; border-radius: 8px; padding: 10px 30px; border: none; }
div[data-testid="stSelectbox"] { background-color: #333; }
</style>
""", unsafe_allow_html=True)

# DATA with Posters Emoji
movies_data = [
    ("Bahubali 2", "Action Drama", 2017, 8.2, "👑", "Epic king story"),
    ("RRR", "Action Drama", 2022, 8.0, "🔥", "Friendship + Freedom fight"),
    ("Pushpa", "Action Drama", 2021, 7.6, "🪓", "Mass dialogue, Allu Arjun"),
    ("KGF", "Action Drama", 2018, 8.2, "⛏️", "Gold mines, Yash mass"),
    ("Kalki 2898 AD", "SciFi Action", 2024, 7.2, "🚀", "Future + Mythology"),
    ("Jawan", "Action Thriller", 2023, 7.0, "🎭", "SRK double role"),
    ("Animal", "Action Drama", 2023, 6.1, "🦁", "Father-son emotion"),
    ("Hi Nanna", "Romance Drama", 2023, 8.0, "❤️", "Heart touching love"),
    ("Premalu", "Romance Comedy", 2024, 8.2, "😂", "Full comedy love story"),
    ("Jersey", "Sports Drama", 2019, 8.4, "🏏", "Cricket + Father emotion"),
    ("HanuMan", "Superhero Action", 2024, 7.8, "🦸", "Desi superhero"),
    ("Devara", "Action Drama", 2024, 6.8, "🌊", "Sea + Mass NTR"),
    ("Salaar", "Action Thriller", 2023, 6.6, "💥", "Prabhas mass action"),
    ("Arjun Reddy", "Romance Drama", 2017, 7.7, "💔", "Intense love story"),
    ("Geetha Govindam", "Romance Comedy", 2018, 7.5, "💕", "Cute love comedy"),
    ("Interstellar", "SciFi Drama", 2014, 8.7, "🌌", "Space + Emotion"),
    ("Avengers Endgame", "Action SciFi", 2019, 8.4, "🦸‍♂️", "Superheroes final war"),
    ("Dangal", "Sports Drama", 2016, 8.3, "🤼", "Wrestling + Father"),
    ("3 Idiots", "Comedy Drama", 2009, 8.4, "🎓", "College life best movie"),
    ("Vikram", "Action Thriller", 2022, 8.3, "🕶️", "Kamal + Fahad mass"),
]

df = pd.DataFrame(movies_data, columns=['title','genre','year','rating','emoji','desc'])

# AI Logic
tfidf = TfidfVectorizer(stop_words='english')
mat = tfidf.fit_transform(df['genre'])
sim = cosine_similarity(mat)

def recommend(name):
    idx = df[df['title']==name].index[0]
    scores = sorted(list(enumerate(sim[idx])), key=lambda x: x[1], reverse=True)
    return [df.iloc[i[0]] for i in scores[1:7]]

# HEADER - Netflix la
col_logo, col_search = st.columns([2,1])
with col_logo:
    st.markdown("<h1>NETFLIX</h1><p style='text-align:left; font-size:18px; color:#aaa;'>Movie Recommendation Engine - Made by Sandhya</p>", unsafe_allow_html=True)
with col_search:
    search = st.text_input("🔍 Search movie...")

# TOP BAR
st.markdown("### 🔥 Trending Now")
cols = st.columns(5)
top5 = df.sort_values('rating', ascending=False).head(5)
for i, (_, row) in enumerate(top5.iterrows()):
    with cols[i]:
        st.markdown(f"""
        <div class='movie-card'>
            <div class='poster'>{row['emoji']}</div>
            <div class='title'>{row['title']}</div>
            <div class='rating'>⭐ {row['rating']} | {row['year']}</div>
            <div class='genre'>{row['genre']}</div>
            <p style='font-size:13px; color:#ccc;'>{row['desc']}</p>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")
st.markdown("### 🎬 Nee Movie Select Chey - Similar Movies Chupistha")

selected = st.selectbox("Movie:", df['title'])
if st.button("Get Recommendations →"):
    recs = recommend(selected)
    st.markdown(f"### Because you watched **{selected}**")
    cols2 = st.columns(3)
    for i, row in enumerate(recs):
        with cols2[i % 3]:
            st.markdown(f"""
            <div class='movie-card'>
                <div class='poster'>{row['emoji']}</div>
                <div class='title'>{row['title']}</div>
                <div class='rating'>⭐ {row['rating']} | {row['year']}</div>
                <div class='genre'>{row['genre']}</div>
                <p style='font-size:13px; color:#ccc;'>{row['desc']}</p>
            </div>
            """, unsafe_allow_html=True)

st.markdown("---")
st.markdown("<p style='text-align:center; color:#666;'>Made with ❤️ by Karna Sandhya | Python • ML • Streamlit</p>", unsafe_allow_html=True)
