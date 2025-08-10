import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
import joblib
import os

# Define the path for the saved model file and the dataset file
MODEL_PATH = "customer_churn_model.joblib"
DATASET_PATH = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

# --- Data Loading ---
print("Attempting to load dataset from local file...")
if not os.path.exists(DATASET_PATH):
    print(f"Error: Dataset file '{DATASET_PATH}' not found in the current directory.")
    print("Please make sure you have downloaded the file and placed it in the same folder.")
    exit()

try:
    df = pd.read_csv(DATASET_PATH)
    print("Dataset loaded successfully from local file.")
except Exception as e:
    print(f"Error loading local data file: {e}")
    print("Please ensure the file is not corrupted and is a valid CSV.")
    exit()

# --- Data Cleaning and Preprocessing ---
print("Cleaning and preprocessing data...")
# Replace ' ' with NaN and convert 'TotalCharges' to numeric
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)

# Separate features (X) and target (y)
# We now drop 'customerID' along with 'Churn'
X = df.drop(['customerID', 'Churn'], axis=1)
y = df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)  # Convert target to numeric
print("Dropped 'customerID' from the training data.")

# Identify categorical and numerical features
numerical_features = X.select_dtypes(include=['int64', 'float64']).columns
categorical_features = X.select_dtypes(include=['object']).columns

# --- Create a preprocessing and model pipeline ---
print("Creating and training the model pipeline...")
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# Create the full pipeline
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

# Train the model
model_pipeline.fit(X, y)

# --- Save the trained model ---
print("Saving the trained model to a file...")
joblib.dump(model_pipeline, MODEL_PATH)

print(f"Model successfully trained and saved to {MODEL_PATH}")
print("You can now run the Streamlit app to use the model for predictions.")
