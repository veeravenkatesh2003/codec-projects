import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

movies = pd.DataFrame({
    "movie_id": [1,2,3,4,5,6,7,8,9,10,
                 11,12,13,14,15,16,17,18,19,20],
    "title": [
        "The Matrix", "John Wick", "Interstellar", "Inception", "The Dark Knight",
        "Avengers", "Avengers Age of Ultron", "Avatar", "Titanic", "The Terminator",
        "Terminator 2", "The Shawshank Redemption", "The Godfather", "The Prestige",
        "Shutter Island", "Joker", "Iron Man", "Iron Man 2", "Doctor Strange", "Spider-Man"
    ],
    "genres": [
        "Action Sci-Fi", "Action Thriller", "Sci-Fi Adventure", "Sci-Fi Thriller", "Action Crime",
        "Action Sci-Fi", "Action Sci-Fi", "Sci-Fi Adventure", "Romance Drama", "Action Sci-Fi",
        "Action Sci-Fi", "Drama", "Crime Drama", "Mystery Thriller",
        "Mystery Thriller", "Crime Drama", "Action Sci-Fi", "Action Sci-Fi",
        "Action Fantasy", "Action Fantasy"
    ],
    "overview": [
        "A hacker discovers reality is a simulation and fights machines.",
        "A retired hitman seeks revenge for the killing of his dog.",
        "A team travels through a wormhole to save humanity.",
        "A thief enters dreams to steal secrets.",
        "Batman faces the Joker who brings chaos to Gotham.",
        "Superheroes team up to stop Loki and save the world.",
        "Avengers fight Ultron who wants to destroy humanity.",
        "A marine on an alien planet joins the natives.",
        "A love story set during the sinking of the Titanic.",
        "A cyborg assassin travels to kill Sarah Connor.",
        "The T-800 returns to protect John Connor.",
        "A man wrongly imprisoned forms a lifelong friendship.",
        "A mafia family fights to maintain power.",
        "Two magicians battle through illusions.",
        "A marshal investigates a mental hospital patient.",
        "A failed comedian becomes a criminal mastermind.",
        "A billionaire builds an armored suit to fight threats.",
        "Tony Stark faces new enemies while improving his suit.",
        "A surgeon becomes a powerful sorcerer.",
        "Peter Parker becomes Spider-Man to fight evil."
    ]
})

ratings = pd.DataFrame({
    "user_id": [1,1,1,1,2,2,2,3,3,3,4,4,5,5,5,6,6,7,7,7,
                8,8,9,9,10,10,10,11,11,11],
    "movie_id": [
        1,3,4,5, 2,4,10, 1,11,5, 3,12, 13,14,15, 16,5, 6,17,2,
        10,11, 18,7, 9,19,20, 8,3,4
    ],
    "rating": [
        5,5,4,5, 5,4,3, 3,5,4, 5,5, 5,4,5, 4,5, 5,4,5,
        4,5, 5,3, 4,5,5, 5,4,4
    ]
})

def content_based_recommend(movie_title, top_n=5):
    df = movies.copy()
    df["combined"] = df["overview"] + " " + df["genres"]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(df["combined"])
    similarity = cosine_similarity(tfidf_matrix)
    try:
        idx = df[df.title == movie_title].index[0]
    except:
        return ["Movie Not Found"]
    scores = list(enumerate(similarity[idx]))
    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:top_n+1]
    return [df.iloc[i[0]].title for i in sorted_scores]

def collaborative_recommend(user_id, top_n=5):
    user_movie_matrix = ratings.pivot_table(
        index="user_id", columns="movie_id", values="rating"
    ).fillna(0)
    similarity = cosine_similarity(user_movie_matrix)
    similarity_df = pd.DataFrame(
        similarity, index=user_movie_matrix.index, columns=user_movie_matrix.index
    )
    similar_users = similarity_df[user_id].sort_values(ascending=False)[1:]
    recommendations = {}
    for other_user, sim_score in similar_users.items():
        user_ratings = ratings[ratings.user_id == other_user]
        for _, row in user_ratings.iterrows():
            movie = row.movie_id
            rating = row.rating
            if movie not in recommendations:
                recommendations[movie] = sim_score * rating
            else:
                recommendations[movie] += sim_score * rating
    watched = ratings[ratings.user_id == user_id].movie_id.values
    for w in watched:
        if w in recommendations:
            del recommendations[w]
    sorted_recommend = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
    top_movie_ids = [m[0] for m in sorted_recommend[:top_n]]
    return movies[movies.movie_id.isin(top_movie_ids)].title.tolist()

def main():
    print("\n==============================")
    print("MOVIE RECOMMENDATION SYSTEM")
    print("==============================\n")

    while True:
        print("\nChoose Option:")
        print("1 - Content-Based Recommendation")
        print("2 - Collaborative Filtering Recommendation")
        print("3 - Exit")

        choice = input("Enter your choice: ")

        if choice == "1":
            movie = input("\nEnter movie name: ")
            result = content_based_recommend(movie)
            print("\nRecommended Movies:")
            for r in result:
                print("->", r)

        elif choice == "2":
            uid = int(input("\nEnter User ID (1–11): "))
            result = collaborative_recommend(uid)
            print("\nMovies You May Like:")
            for r in result:
                print("->", r)

        elif choice == "3":
            print("\nGoodbye!")
            break

        else:
            print("Invalid choice. Try again.")

if __name__ == "__main__":
    main()
