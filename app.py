import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler


st.set_page_config(page_title="customer segementation", layout="centered")
# Load models
kmeans = joblib.load('kmeans_model.pkl')
scaler = joblib.load('scaler.pkl')

# Title of the app
st.title('Customer Segmentation Dashboard')

# Create input form for new customer data
age = st.number_input('Age', min_value=18, max_value=100, value=30)
annual_income = st.number_input('Annual Income (k$)', min_value=0, max_value=200, value=50)
spending_score = st.number_input('Spending Score (1-100)', min_value=1, max_value=100, value=50)

# Load dataset with PCA-transformed data
data = pd.read_csv('customer_segmentation_with_clusters.csv')

# Predict the cluster when user submits the data
if st.button('Predict Cluster'):
    input_data = np.array([[age, annual_income, spending_score]])
    input_data_scaled = scaler.transform(input_data)
    cluster = kmeans.predict(input_data_scaled)[0]
    
    # Display result
    cluster_descriptions = {
        0: "Moderate Spending & Income Customers",
        1: "High Spending & High Income Customers",
        2: "Low Spending & Low Income Customers",
        3: "High Spending or High Income Customers",
        4: "Unique Spending Pattern Customers"
    }
    st.write(f'Predicted Cluster: **{cluster} - {cluster_descriptions[cluster]}**')

    # Visualizing Clusters with the New Customer Highlighted
    st.subheader('Customer Segments')

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(
        data=data, x='PCA1', y='PCA2', hue='Cluster', palette='viridis', alpha=0.6, s=70
    )
    
    # Add the predicted customer as a red star
    pca1_mean = data['PCA1'].mean()  # Approximate PCA1 value
    pca2_mean = data['PCA2'].mean()  # Approximate PCA2 value
    ax.scatter(pca1_mean, pca2_mean, color='red', marker='*', s=250, label='New Customer')

    ax.set_title('Customer Segmentation with Predicted Cluster')
    ax.set_xlabel('PCA Component 1')
    ax.set_ylabel('PCA Component 2')
    ax.legend()

    st.pyplot(fig)
