import os
import argparse
import numpy as np
import tensorflow as tf
import pandas as pd
import pickle

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def main():
    parser = argparse.ArgumentParser(description="Customer Churn Prediction CLI")
    parser.add_argument('--geography', type=str, required=True, help="Geography (e.g., France, Spain, Germany)")
    parser.add_argument('--gender', type=str, required=True, help="Gender (Male, Female, LGBTQ)")
    parser.add_argument('--age', type=int, required=True, help="Age of the customer")
    parser.add_argument('--balance', type=float, required=True, help="Account balance")
    parser.add_argument('--credit_score', type=int, required=True, help="Credit score")
    parser.add_argument('--estimated_salary', type=float, required=True, help="Estimated salary")
    parser.add_argument('--tenure', type=int, required=True, help="Tenure in years (0-10)")
    parser.add_argument('--num_of_products', type=int, required=True, help="Number of products (1-4)")
    parser.add_argument('--has_cr_card', type=int, required=True, choices=[0, 1], help="Has credit card? (0 or 1)")
    parser.add_argument('--is_active_member', type=int, required=True, choices=[0, 1], help="Is active member? (0 or 1)")
    
    args = parser.parse_args()

    # Load the trained model
    model_path = os.path.join(BASE_DIR, 'model.h5')
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return
        
    model = tf.keras.models.load_model(model_path)

    # Load the encoders and scaler
    with open(os.path.join(BASE_DIR, 'label_encoder_gender.pkl'), 'rb') as file:
        label_encoder_gender = pickle.load(file)

    with open(os.path.join(BASE_DIR, 'onehot_encoder_geo.pkl'), 'rb') as file:
        onehot_encoder_geo = pickle.load(file)

    with open(os.path.join(BASE_DIR, 'scaler.pkl'), 'rb') as file:
        scaler = pickle.load(file)

    # Encode gender
    if args.gender in label_encoder_gender.classes_:
        gender_encoded = label_encoder_gender.transform([args.gender])[0]
    else:
        gender_encoded = len(label_encoder_gender.classes_)
        print('Warning: LGBTQ or unknown gender is selected. The model was trained on Female and Male only, so this prediction is approximate.')

    # Prepare the input data
    input_data = pd.DataFrame({
        'CreditScore': [args.credit_score],
        'Gender': [gender_encoded],
        'Age': [args.age],
        'Tenure': [args.tenure],
        'Balance': [args.balance],
        'NumOfProducts': [args.num_of_products],
        'HasCrCard': [args.has_cr_card],
        'IsActiveMember': [args.is_active_member],
        'EstimatedSalary': [args.estimated_salary]
    })

    # One-hot encode 'Geography'
    geo_input = pd.DataFrame({'Geography': [args.geography]})
    
    try:
        geo_encoded = onehot_encoder_geo.transform(geo_input).toarray()
    except ValueError as e:
        print(f"Error encoding Geography: {e}")
        print(f"Valid options are: {onehot_encoder_geo.categories_[0]}")
        return
        
    geo_encoded_df = pd.DataFrame(geo_encoded, columns=onehot_encoder_geo.get_feature_names_out(['Geography']))

    # Combine one-hot encoded columns with input data
    input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

    # Scale the input data
    input_data_scaled = scaler.transform(input_data)

    # Predict churn
    prediction = model.predict(input_data_scaled, verbose=0)
    prediction_proba = prediction[0][0]

    print("\n" + "="*30)
    print(f"Churn Probability: {prediction_proba:.4f}")
    if prediction_proba > 0.5:
        print('Result: The customer is LIKELY to churn.')
    else:
        print('Result: The customer is NOT likely to churn.')
    print("="*30 + "\n")

if __name__ == '__main__':
    # Set TF cpp min log level to hide info/warning logs
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    main()
