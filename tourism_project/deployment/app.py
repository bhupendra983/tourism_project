import streamlit as st
import pandas as pd
from huggingface_hub import hf_hub_download
import joblib

# Download and load the trained model
model_path = hf_hub_download(repo_id="bhupendra983/tourism_project/tourism_model", filename="best_tourism_v1.joblib")
model = joblib.load(model_path)

# Title
st.title("Tourism Package Purchase Prediction")

st.write("""
This application predicts whether a customer will purchase a tourism package
based on their profile and interaction details.
""")

# User Inputs (based on your dataset)

# Categorical
TypeofContact = st.selectbox("Type of Contact", ["Company Invited", "Self Enquiry"])
Occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Free Lancer", "Others"])
Gender = st.selectbox("Gender", ["Male", "Female"])
ProductPitched = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
MaritalStatus = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
Designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])

# Numeric
Age = st.number_input("Age", 18, 100, 30)
CityTier = st.selectbox("City Tier", [1, 2, 3])
DurationOfPitch = st.number_input("Duration Of Pitch", 0, 500, 30)
NumberOfPersonVisiting = st.number_input("Number Of Persons Visiting", 1, 10, 2)
NumberOfFollowups = st.number_input("Number Of Followups", 0, 10, 2)
PreferredPropertyStar = st.selectbox("Preferred Property Star", [1, 2, 3, 4, 5])
NumberOfTrips = st.number_input("Number Of Trips", 0, 20, 2)
Passport = st.selectbox("Passport", [0, 1])
PitchSatisfactionScore = st.selectbox("Pitch Satisfaction Score", [1, 2, 3, 4, 5])
OwnCar = st.selectbox("Own Car", [0, 1])
NumberOfChildrenVisiting = st.number_input("Children Visiting", 0, 5, 0)
MonthlyIncome = st.number_input("Monthly Income", 1000, 1000000, 30000)

# 🧾 Create input dataframe
input_data = pd.DataFrame([{
    'TypeofContact': TypeofContact,
    'Occupation': Occupation,
    'Gender': Gender,
    'ProductPitched': ProductPitched,
    'MaritalStatus': MaritalStatus,
    'Designation': Designation,
    'Age': Age,
    'CityTier': CityTier,
    'DurationOfPitch': DurationOfPitch,
    'NumberOfPersonVisiting': NumberOfPersonVisiting,
    'NumberOfFollowups': NumberOfFollowups,
    'PreferredPropertyStar': PreferredPropertyStar,
    'NumberOfTrips': NumberOfTrips,
    'Passport': Passport,
    'PitchSatisfactionScore': PitchSatisfactionScore,
    'OwnCar': OwnCar,
    'NumberOfChildrenVisiting': NumberOfChildrenVisiting,
    'MonthlyIncome': MonthlyIncome
}])

# 🚀 Prediction
if st.button("Predict Purchase"):

    # IMPORTANT: apply same preprocessing as training
    input_processed = pd.get_dummies(input_data)

    # Align columns with training data
    input_processed = input_processed.reindex(columns=Xtrain.columns, fill_value=0)

    prediction = model.predict(input_processed)[0]

    st.subheader("Prediction Result:")

    if prediction == 1:
        st.success("✅ Customer is likely to PURCHASE the package")
    else:
        st.error("❌ Customer is NOT likely to purchase")
