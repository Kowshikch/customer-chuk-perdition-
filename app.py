import os
import streamlit as st
import numpy as np
import tensorflow as tf
import pandas as pd
import pickle
import json
import hashlib

# --- CONFIGURATION ---
st.set_page_config(page_title="Customer Churn Prediction", page_icon="🏦", layout="centered")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
USER_FILE = os.path.join(BASE_DIR, 'users.json')

# --- AUTHENTICATION LOGIC ---
if not os.path.exists(USER_FILE):
    with open(USER_FILE, 'w') as f:
        json.dump({}, f)

def load_users():
    with open(USER_FILE, 'r') as f:
        return json.load(f)

def save_users(users):
    with open(USER_FILE, 'w') as f:
        json.dump(users, f)

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

if 'logged_in' not in st.session_state:
    st.session_state['logged_in'] = False
    st.session_state['username'] = ''

def reset_form_variables():
    """Resets all input fields to be entirely empty."""
    keys_to_reset = [
        'geography', 'age', 'tenure', 'gender', 'balance', 
        'num_of_products', 'credit_score', 'estimated_salary', 
        'has_cr_card', 'is_active_member'
    ]
    for k in keys_to_reset:
        if k in st.session_state:
            del st.session_state[k]
    
    # Also clear login inputs if present
    if 'login_user' in st.session_state:
        del st.session_state['login_user']
    if 'login_pass' in st.session_state:
        del st.session_state['login_pass']

def login_signup_page():
    st.markdown("<h1 style='text-align: center; color: #4CAF50;'>🏦 Welcome to BankGuard</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #666; font-size: 1.2rem;'>AI-Powered Customer Churn Prediction</p>", unsafe_allow_html=True)
    st.write("---")
    
    # Center the login box slightly
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        tab1, tab2 = st.tabs(["🔒 Login", "📝 Sign Up"])
        
        with tab1:
            st.subheader("Login to your account")
            login_user = st.text_input("Username", key="login_user")
            login_pass = st.text_input("Password", type="password", key="login_pass")
            if st.button("Login", use_container_width=True, type="primary"):
                users = load_users()
                if login_user in users and users[login_user] == hash_password(login_pass):
                    st.session_state['logged_in'] = True
                    st.session_state['username'] = login_user
                    reset_form_variables() # Make sure the form starts empty
                    st.rerun()
                else:
                    st.error("Invalid username or password")
                    
        with tab2:
            st.subheader("Create a new account")
            signup_user = st.text_input("New Username", key="signup_user")
            signup_pass = st.text_input("New Password", type="password", key="signup_pass")
            signup_confirm = st.text_input("Confirm Password", type="password", key="signup_confirm")
            if st.button("Sign Up", use_container_width=True, type="primary"):
                users = load_users()
                if signup_user in users:
                    st.error("Username already exists!")
                elif signup_pass != signup_confirm:
                    st.error("Passwords do not match!")
                elif len(signup_user) < 3 or len(signup_pass) < 6:
                    st.error("Username must be >= 3 chars and password >= 6 chars.")
                else:
                    users[signup_user] = hash_password(signup_pass)
                    save_users(users)
                    st.success("Account created successfully! You can now login.")

# --- MAIN APP LOGIC ---
@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model(os.path.join(BASE_DIR, 'model.h5'))
    with open(os.path.join(BASE_DIR, 'label_encoder_gender.pkl'), 'rb') as f:
        label_encoder_gender = pickle.load(f)
    with open(os.path.join(BASE_DIR, 'onehot_encoder_geo.pkl'), 'rb') as f:
        onehot_encoder_geo = pickle.load(f)
    with open(os.path.join(BASE_DIR, 'scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)
    return model, label_encoder_gender, onehot_encoder_geo, scaler

def main_app():
    model, label_encoder_gender, onehot_encoder_geo, scaler = load_assets()
    
    # Custom CSS for better UI
    st.markdown("""
        <style>
        .stButton>button {
            border-radius: 8px;
            font-weight: bold;
        }
        div[data-testid="stMetricValue"] {
            font-size: 2.5rem;
            color: #1f77b4;
        }
        </style>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([0.85, 0.15])
    with col1:
        st.title('🏦 Customer Churn Prediction')
    with col2:
        st.write("")
        st.write("")
        if st.button("Logout", key="logout_btn", use_container_width=True):
            st.session_state['logged_in'] = False
            st.session_state['username'] = ''
            reset_form_variables()
            st.rerun()
            
    st.markdown(f"**Welcome back, {st.session_state['username']}!** Enter customer details below to predict their likelihood of leaving the bank.")
    st.write("---")

    # Layout into columns
    col_a, col_b, col_c = st.columns(3)
    
    with col_a:
        geography = st.selectbox('🌍 Geography', onehot_encoder_geo.categories_[0], index=None, placeholder="Select Geography", key='geography')
        age = st.number_input('👤 Age', min_value=18, max_value=100, value=None, placeholder="e.g. 30", key='age')
        tenure = st.number_input('⏱️ Tenure (Years)', min_value=0, max_value=10, value=None, placeholder="e.g. 5", key='tenure')
        
    with col_b:
        gender_options = list(label_encoder_gender.classes_) + ['LGBTQ']
        gender = st.selectbox('🚻 Gender', gender_options, index=None, placeholder="Select Gender", key='gender')
        balance = st.number_input('💰 Balance ($)', min_value=0.0, value=None, placeholder="e.g. 50000", step=1000.0, key='balance')
        num_of_products = st.selectbox('📦 Number of Products', [1, 2, 3, 4], index=None, placeholder="Select Number", key='num_of_products')
        
    with col_c:
        credit_score = st.number_input('💳 Credit Score', min_value=300, max_value=850, value=None, placeholder="e.g. 650", key='credit_score')
        estimated_salary = st.number_input('💵 Estimated Salary ($)', min_value=0.0, value=None, placeholder="e.g. 60000", step=1000.0, key='estimated_salary')
        has_cr_card = st.radio('Has Credit Card?', ['Yes', 'No'], index=None, horizontal=True, key='has_cr_card')
        is_active_member = st.radio('Is Active Member?', ['Yes', 'No'], index=None, horizontal=True, key='is_active_member')
    
    st.write("---")
    
    btn_col1, btn_col2 = st.columns([0.8, 0.2])
    with btn_col1:
        predict_clicked = st.button("🔮 Predict Churn Probability", use_container_width=True, type="primary")
    with btn_col2:
        if st.button("🔄 Clear Fields", use_container_width=True):
            reset_form_variables()
            st.rerun()

    if predict_clicked:
        # Validation: Check if ANY field is empty (None)
        if None in (geography, age, tenure, gender, balance, num_of_products, credit_score, estimated_salary, has_cr_card, is_active_member):
            st.warning("⚠️ Please fill out all of the fields before predicting.")
        else:
            with st.spinner("Analyzing customer profile..."):
                has_cr_card_val = 1 if has_cr_card == 'Yes' else 0
                is_active_member_val = 1 if is_active_member == 'Yes' else 0

                # Encode gender
                if gender in label_encoder_gender.classes_:
                    gender_encoded = label_encoder_gender.transform([gender])[0]
                else:
                    gender_encoded = len(label_encoder_gender.classes_)
                    st.warning('LGBTQ selected: Model was trained on Female/Male only. Prediction is approximate.')

                # Prepare the input data
                input_data = pd.DataFrame({
                    'CreditScore': [credit_score],
                    'Gender': [gender_encoded],
                    'Age': [age],
                    'Tenure': [tenure],
                    'Balance': [balance],
                    'NumOfProducts': [num_of_products],
                    'HasCrCard': [has_cr_card_val],
                    'IsActiveMember': [is_active_member_val],
                    'EstimatedSalary': [estimated_salary]
                })

                # One-hot encode 'Geography'
                geo_input = pd.DataFrame({'Geography': [geography]})
                geo_encoded = onehot_encoder_geo.transform(geo_input).toarray()
                geo_encoded_df = pd.DataFrame(geo_encoded, columns=onehot_encoder_geo.get_feature_names_out(['Geography']))

                # Combine one-hot encoded columns with input data
                input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

                # Scale the input data
                input_data_scaled = scaler.transform(input_data)

                # Predict churn
                prediction = model.predict(input_data_scaled, verbose=0)
                prediction_proba = prediction[0][0] * 100
                
                st.write("---")
                st.subheader("🔍 Prediction Results")
                
                res_col1, res_col2 = st.columns(2)
                with res_col1:
                    st.metric(label="Churn Probability", value=f"{prediction_proba:.2f}%")
                    
                with res_col2:
                    if prediction_proba > 50:
                        st.error("⚠️ HIGH RISK: The customer is likely to churn.")
                    else:
                        st.success("✅ LOW RISK: The customer is not likely to churn.")

if __name__ == "__main__":
    if st.session_state['logged_in']:
        main_app()
    else:
        login_signup_page()
