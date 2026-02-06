Movie Recommendation System

This project implements a **Movie Recommendation System** using  
**User–User Collaborative Filtering** on the **MovieLens 100K dataset**.

An interactive web application is built using **Streamlit** to recommend
movies for both existing users and new users (cold-start handling).

---

Features
- User–User Collaborative Filtering
- Cosine Similarity for user similarity
- Rating prediction using weighted averages
- Cold-start handling for new users
- Interactive Streamlit UI
- Movie title mapping from MovieLens metadata

---

##Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- Streamlit

---

Dataset
- MovieLens 100K Dataset (GroupLens Research)
- 100,000 ratings
- 943 users
- 1682 movies

---

How to Run

```bash
pip install -r requirements.txt
streamlit run app.py
