import streamlit as st

st.set_page_config(page_title="PFAS Foundry", layout="wide")

home_page = st.Page("pages/Home_Landing.py", title="Home", default=True)
predict_page = st.Page("pages/0_Predict_BDE.py", title="Predict")
results_page = st.Page("pages/3_Results.py", title="Results")
how_to_page = st.Page("pages/1_How_to_Use.py", title="How to Use")
about_page = st.Page("pages/2_About.py", title="About")
explorer_page = st.Page("pages/4_Data_Explorer.py", title="Data Explorer")

redox_page = st.Page("pages/5_Redox_Predictor.py", title="Redox Predictor")
redox_how_to_page = st.Page("pages/12_How_to_Use_Redox.py", title="How to Use")
redox_about_page = st.Page("pages/11_About_Redox.py", title="About")

partition_page = st.Page("pages/6_Partition_Predictor.py", title="Partition Predictor")
partition_how_to_page = st.Page("pages/10_How_to_Use_Partition.py", title="How to Use")
partition_about_page = st.Page("pages/9_About_Partition_Models.py", title="About")

dipole_page = st.Page("pages/7_Dipole_Predictor.py", title="Dipole Predictor")
dipole_how_to_page = st.Page("pages/14_How_to_Use_Dipole.py", title="How to Use")
dipole_about_page = st.Page("pages/13_About_Dipole.py", title="About")

homo_page = st.Page("pages/8_HOMO_LUMO_Predictor.py", title="HOMO-LUMO Predictor")
homo_how_to_page = st.Page("pages/16_How_to_Use_HOMO_LUMO.py", title="How to Use")
homo_about_page = st.Page("pages/15_About_HOMO_LUMO.py", title="About")

pg = st.navigation({
    "": [home_page],
    "Database": [explorer_page],
    "BDE Predictor": [predict_page, how_to_page, about_page],
    "Redox Potential Predictor": [redox_page, redox_how_to_page, redox_about_page],
    "Partition Coefficient Predictor": [
        partition_page, partition_how_to_page, partition_about_page
    ],
    "Dipole Moment Predictor": [dipole_page, dipole_how_to_page, dipole_about_page],
    "HOMO-LUMO Gap Predictor": [homo_page, homo_how_to_page, homo_about_page],
})

pg.run()
