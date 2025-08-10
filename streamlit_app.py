import streamlit as st
import pandas as pd
import joblib
import os
import sys

# Define the path for the saved model file
MODEL_PATH = "customer_churn_model.joblib"

# --- Main App Logic ---
st.title("Customer Churn Prediction Dashboard")
st.write("Enter customer details to predict if they will churn.")

# Check if model file exists
if not os.path.exists(MODEL_PATH):
    st.error(f"Error: Model file `{MODEL_PATH}` not found!")
    st.write("Please ensure you have run the `train_and_save_model.py` script first.")
    st.write("The model file should be in the same directory as this script.")
else:
    try:
        # Use st.cache_resource to load the model only once
        @st.cache_resource
        def load_model():
            """Loads the trained machine learning pipeline from the joblib file."""
            print("Attempting to load model...", file=sys.stderr)
            return joblib.load(MODEL_PATH)

        model_pipeline = load_model()
        st.success("Model loaded successfully!")
        print("Model loaded successfully!", file=sys.stderr)

        # --- Create Input Form for Customer Data ---
        with st.form("churn_prediction_form"):
            st.subheader("Customer Information")
            
            col1, col2 = st.columns(2)
            with col1:
                gender = st.selectbox("Gender", ('Male', 'Female'))
                senior_citizen = st.selectbox("Senior Citizen", (0, 1), format_func=lambda x: "Yes" if x == 1 else "No")
                partner = st.selectbox("Partner", ('Yes', 'No'))
                dependents = st.selectbox("Dependents", ('Yes', 'No'))
                phone_service = st.selectbox("Phone Service", ('Yes', 'No'))
                multiple_lines = st.selectbox("Multiple Lines", ('No phone service', 'No', 'Yes'))
                internet_service = st.selectbox("Internet Service", ('DSL', 'Fiber optic', 'No'))
                online_security = st.selectbox("Online Security", ('Yes', 'No', 'No internet service'))
                online_backup = st.selectbox("Online Backup", ('Yes', 'No', 'No internet service'))
                
            with col2:
                device_protection = st.selectbox("Device Protection", ('Yes', 'No', 'No internet service'))
                tech_support = st.selectbox("Tech Support", ('Yes', 'No', 'No internet service'))
                streaming_tv = st.selectbox("Streaming TV", ('Yes', 'No', 'No internet service'))
                streaming_movies = st.selectbox("Streaming Movies", ('Yes', 'No', 'No internet service'))
                contract = st.selectbox("Contract", ('Month-to-month', 'One year', 'Two year'))
                paperless_billing = st.selectbox("Paperless Billing", ('Yes', 'No'))
                payment_method = st.selectbox("Payment Method", ('Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'))
                tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12)
                monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
                total_charges = st.number_input("Total Charges", min_value=0.0, value=840.0)
            
            # Submission button
            submitted = st.form_submit_button("Predict Churn")

            if submitted:
                # Create a DataFrame from the user inputs
                user_data = pd.DataFrame([{
                    'gender': gender,
                    'SeniorCitizen': senior_citizen,
                    'Partner': partner,
                    'Dependents': dependents,
                    'tenure': tenure,
                    'PhoneService': phone_service,
                    'MultipleLines': multiple_lines,
                    'InternetService': internet_service,
                    'OnlineSecurity': online_security,
                    'OnlineBackup': online_backup,
                    'DeviceProtection': device_protection,
                    'TechSupport': tech_support,
                    'StreamingTV': streaming_tv,
                    'StreamingMovies': streaming_movies,
                    'Contract': contract,
                    'PaperlessBilling': paperless_billing,
                    'PaymentMethod': payment_method,
                    'MonthlyCharges': monthly_charges,
                    'TotalCharges': total_charges
                }])

                # Make the prediction
                prediction = model_pipeline.predict(user_data)
                prediction_proba = model_pipeline.predict_proba(user_data)
                
                # Display the prediction result
                churn_probability = round(prediction_proba[0][1] * 100, 2)
                if prediction[0] == 1:
                    st.error(f"Prediction: This customer is likely to churn with a probability of {churn_probability}%.")
                else:
                    st.success(f"Prediction: This customer is not likely to churn with a probability of {100 - churn_probability}%.")

    except Exception as e:
        st.error(f"An error occurred while loading or predicting: {e}")
        print(f"An error occurred: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)

