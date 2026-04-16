import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# --- Configuration globale de la page ---
st.set_page_config(page_title="Dashboard Marketing BI", layout="wide")
st.title("📊 Dashboard Decision Intelligence - Campagne Marketing")
st.markdown("Ce dashboard permet d'analyser la base clients, visualiser les segments et prédire la propension d'achat.")


# --- Chargement des données et du modèle ---
@st.cache_data  # Mise en cache pour éviter de recharger la donnée à chaque clic
def load_data():
    return pd.read_csv('marketing_clustered.csv')


df = load_data()
modele = joblib.load('modele_scoring.pkl')

# --- Création des onglets de navigation ---
tab1, tab2, tab3 = st.tabs(["📌 KPIs & Exploration", "🧩 Segmentation Clients", "🎯 Outil de Scoring"])

# -------- ONGLET 1 : KPIs --------
with tab1:
    st.header("Analyse Exploratoire et KPIs Métiers")

    # Ligne de KPIs
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Clients analysés", len(df))
    col2.metric("Revenu Moyen", f"{df['Income'].mean():.0f} €")
    col3.metric("Dépense Moyenne", f"{df['Total_Depenses'].mean():.0f} €")
    taux_acceptation = (df['Response'].sum() / len(df)) * 100
    col4.metric("Taux d'acceptation global", f"{taux_acceptation:.1f} %")

    st.markdown("---")

    # Graphique interactif
    st.subheader("Distribution des revenus clients")
    fig1 = px.histogram(df, x="Income", nbins=50, color_discrete_sequence=['#ff7200'])
    st.plotly_chart(fig1, use_container_width=True)

# -------- ONGLET 2 : CLUSTERING --------
with tab2:
    st.header("Segmentation des clients")
    st.write(
        "Nous avons appliqué un algorithme de Machine Learning (K-Means) pour regrouper les clients par comportements d'achats.")

    fig2 = px.scatter(df, x="Income", y="Total_Depenses", color="Cluster",
                      title="Vue des Clusters : Revenu vs Dépenses",
                      hover_data=['Age', 'Enfants_Total'],
                      color_continuous_scale=px.colors.sequential.Viridis)
    st.plotly_chart(fig2, use_container_width=True)

# -------- ONGLET 3 : PREDICTION --------
with tab3:
    st.header("Prédiction d'Appétence (Scoring)")
    st.write("Saisissez les informations d'un client pour prédire s'il acceptera la prochaine offre marketing.")

    # Formulaire utilisateur
    with st.form("prediction_form"):
        colA, colB = st.columns(2)
        with colA:
            income = st.number_input("Revenu Annuel (€)", value=55000)
            depenses = st.number_input("Dépenses Totales (€)", value=600)
            age = st.number_input("Âge du client", value=45)
            enfants = st.number_input("Nombre d'enfants", value=1, min_value=0)
        with colB:
            recency = st.number_input("Récence (Jours depuis dernier achat)", value=25)
            web_purch = st.number_input("Nombre d'achats Web", value=4)
            store_purch = st.number_input("Nombre d'achats en Magasin", value=4)

        submit = st.form_submit_button("Lancer la prédiction 🚀")

        if submit:
            # Création de la donnée au bon format pour le modèle
            input_data = pd.DataFrame({
                'Income': [income], 'Total_Depenses': [depenses], 'Age': [age],
                'Enfants_Total': [enfants], 'Recency': [recency],
                'NumWebPurchases': [web_purch], 'NumStorePurchases': [store_purch]
            })

            # Prédiction
            prediction = modele.predict(input_data)
            proba = modele.predict_proba(input_data)[0][1]  # Probabilité de la classe "1" (Accepte)

            st.markdown("---")
            if prediction[0] == 1:
                st.success(
                    f"✅ **Résultat : Le client a de fortes chances d'accepter l'offre !** (Probabilité : {proba * 100:.1f}%)")
            else:
                st.warning(
                    f"❌ **Résultat : Le client risque de refuser l'offre.** (Probabilité d'acceptation : {proba * 100:.1f}%)")