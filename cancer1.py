import streamlit as st
import joblib
import numpy as np


# 1. Chargement du modèle

model = joblib.load('best_model_Logisticregression.pkl')

# 2. Configuration de la page Streamlit
st.set_page_config(page_title="Diagnostic médical AI",layout="centered")
st.title("Diagnostic médical AI")
st.write("Ajoutez les mesures ci-dessous pour obtenir une prédiction du modèle")

# 3.Crtéation des curseurs(sliders) pour les entrées utilisateur
#Note : Les nom doivents correspondres à l'ordre de tes six variables

st.sidebar.header("Paramètres de la tumeur")

def user_input_feature():
    permiter_mean = st.sidebar.slider("Périmètre moyen", 40.0, 200.0, 90.0) 
    area_worst = st.sidebar.slider("Aire maximale", 100.0, 2500.0, 500.0)
    perimeter_worst = st.sidebar.slider("Périmètre maximal", 50.0, 200.0, 100.0)    
    radius_worst = st.sidebar.slider("Rayon maximal", 10.0, 30.0, 15.0)
    radius_mean = st.sidebar.slider("Rayon moyen", 10.0, 30.0, 15.0)
    area_mean = st.sidebar.slider("Aire moyenne", 100.0, 2500.0, 500.0)
    
    data = np.array([[permiter_mean, area_worst, perimeter_worst, 
                     radius_worst, radius_mean, area_mean]])
    return data

input_df = user_input_feature() 

# 4. Bouton de prédiction 
if st.button('Lancer le diagnostic'):
    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df) #probabilité de la prédiction 
    
    st.subheader("Résultat du diagnostic : ")
    
    if prediction[0] == 1:
        st.error('La tumeur est diagnostiquée comme 🤒😷 MALIGNE')
    else:
        st.success("la tumeur est diagnostiquée comme 😇 BENIGNE")   
    
    #Affichage de la confiance du modèle 
    st.write(f"Confiance du modèle : {np.max(probability)*100:.2f}%")     

#5. Section d'information
st.markdown("---")
st.info("Note : Ce mopdèle est un outil d'aide  à la décision basé sur la Régression Logistique et ne remplace pas l'avis d'un professionnel de santé. Consultez toujours un médecin pour un diagnostic précis et un traitement approprié.")    

