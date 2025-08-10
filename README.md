Customer Churn Prediction Model
This project is an interactive web application designed to predict customer churn for a telecommunications company. By leveraging a machine learning model, the application helps identify customers who are likely to leave, enabling proactive retention strategies.

Project Workflow
The project is divided into two key components for a clean and efficient development process:

Model Training (train_and_save_model.py): This script is responsible for the core machine learning logic. It downloads a public dataset of customer information, preprocesses the data by cleaning it and handling categorical features, and then trains a Random Forest Classifier to predict churn. The trained model is saved to a file (customer_churn_model.joblib) for later use, so the training process only needs to be performed once.

Web Application (streamlit_app.py): This is the front-end application built with Streamlit. It loads the pre-trained model and provides an intuitive, user-friendly interface. Users can input various customer details through a form, and the application will instantly output a churn prediction and the associated probability.

Technologies Used
Python: The core programming language.

scikit-learn: A machine learning library used for building the prediction model and for data preprocessing.

Streamlit: A framework for creating interactive web applications with minimal code.

Pandas: A data analysis library essential for handling and cleaning the dataset.

Joblib: A library used for efficiently saving and loading the machine learning model.

How to Run the Application
To get the application up and running, follow these steps:

Train the Model: Run the train_and_save_model.py script from your terminal. This will create the necessary customer_churn_model.joblib file.

python train_and_save_model.py

Launch the App: After the model file has been created, start the web application by running the streamlit_app.py script.

streamlit run streamlit_app.py

The application will automatically open in your web browser, and you can begin making predictions.
