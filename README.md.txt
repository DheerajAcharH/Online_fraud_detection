# 💳 Online Payments Fraud Detection  

A simple machine learning project that detects fraudulent online payment transactions using a **Decision Tree Classifier**.  
This project is designed to run on online compilers (like Google Colab, Jupyter, or Replit) and uses a small embedded dataset for demonstration.  

---

## 🚀 Features  
- Detects fraudulent transactions based on transaction type, amount, and balance details  
- Uses **Decision Tree Classifier** from scikit-learn  
- Small sample dataset embedded directly in the script (no external files needed)  
- Generates accuracy score, confusion matrix, and classification report  
- Can test custom transactions for fraud detection  

---

## 🛠️ Tech Stack  
- **Python 3**  
- **Libraries:**  
  - `pandas`  
  - `numpy`  
  - `scikit-learn`  

---

## 📂 Project Structure

fraud_detection.py   # Main Python script README.md            # Project documentation

---

## ▶️ How to Run  
1. Copy the code from `fraud_detection.py` into an online compiler (e.g., Google Colab, Jupyter Notebook, Replit).  
2. Run the script.  
3. You will see:  
   - Dataset load confirmation  
   - Training & testing data split  
   - Model accuracy  
   - Classification report  
   - Sample prediction for a test transaction  

---

## 📊 Sample Output

Dataset loaded successfully from string!

Data split into training and testing sets: Training samples: 12 Testing samples: 3

Training the Decision Tree model... Model training complete!

Model Accuracy: 66.67%

Classification Report: precision    recall  f1-score   support 0       1.00      0.50      0.67         2 1       0.50      1.00      0.67         1 accuracy                           0.67         3

--- Testing the model on a new transaction --- Transaction Features: [  4. 181. 181.   0.] Prediction: This transaction is likely FRAUDULENT.

---

## 🔮 Future Improvements  
- Use a **larger dataset** (e.g., Kaggle’s "Online Payments Fraud Detection" dataset)  
- Implement **Random Forest / XGBoost** for higher accuracy  
- Add **real-time transaction input** with a small UI  
- Deploy as a simple **web app** using Flask/Streamlit  

---

## 👤 Author  
**Dheeraj Achar H**  
📅 Date: 02-10-2025  

---