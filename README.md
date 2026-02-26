💳 Credit Card Fraud Detection – Machine Learning Project :

📌 Project Overview :
~~~~~~~~~~~~~~~~~~~~~~

This project focuses on building a Machine Learning model to detect fraudulent credit card transactions.

The dataset is highly imbalanced, with fraudulent transactions representing only 0.17% of total transactions.

Special techniques were applied to handle this imbalance and improve fraud detection performance.

📷 Project Screenshots :

🔹 Dataset Overview

🔹 Logistic Regression Results

🔹 Random Forest Results

🎯 Objective :

▫️Identify fraudulent transactions (Class = 1)

▫️Distinguish them from genuine transactions (Class = 0)

▫️Improve recall and precision using imbalance handling techniques

📂 Dataset Information :

🔸Total Transactions: 284,807

🔸Genuine Transactions: 284,315

🔸Fraudulent Transactions: 492

🔸Features: 30 (Time, Amount, V1–V28)

🔸Target Column: Class

🛠 Technologies Used :

💥Python

💥Pandas

💥Scikit-learn

💥Matplotlib

💥Git & GitHub

🔄 Project Workflow :

1️⃣ Data Preprocessing

🔹Loaded dataset

🔹Checked class imbalance

🔹Scaled Time and Amount using StandardScaler

🔹Split data into training and testing sets using stratified sampling

2️⃣ Handling Class Imbalance :

🔹Used class_weight="balanced" in models

🔹Ensured fair learning for minority (fraud) class

3️⃣ Model Training :

🔹Two models were trained and compared:

🔹Logistic Regression (Balanced)

🔹Random Forest Classifier (Balanced)

📊 Model Evaluation Metrics :

Since the dataset is highly imbalanced, accuracy alone is not reliable.
Used:

💠Precision

💠Recall

💠F1-score

💠Confusion Matrix

📈 Results :

🔹 Logistic Regression

 • Recall (Fraud): 0.92

 • Precision (Fraud): 0.06

 • High fraud detection but many false positives

🔹 Random Forest (Final Model)

 • Precision (Fraud): 0.96

 • Recall (Fraud): 0.74

 • F1-score (Fraud): 0.84

 • Very low false positives

✅ Random Forest provided better overall performance.

Dataset Information :

Note:
The dataset used in this project is the "Credit Card Fraud Detection" dataset available on Kaggle. Please download it separately and save it as creditcard.csv in the project directory.

🧠 Conclusion :

 • This project demonstrates:

 • Working with highly imbalanced datasets

 • Applying classification algorithms

 • Evaluating models using proper metrics

 • Comparing multiple models

 • Real-world fraud detection approach

🚀 Key Learnings :

 • Accuracy is misleading for imbalanced datasets

 • Recall is critical in fraud detection

 • Precision prevents false fraud alerts

 • Model comparison improves final results