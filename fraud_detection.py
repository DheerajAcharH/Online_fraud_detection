# =============================================================================
# MAJOR PROJECT: ONLINE PAYMENTS FRAUD DETECTION (Online Compiler Version)
# =============================================================================
# Submitted by: Dheeraj Achar H
# Date: 02-10-2025
# Description: This script trains a machine learning model to detect
#              fraudulent online payment transactions using embedded sample data.
# =============================================================================

# STEP 1: IMPORTING NECESSARY LIBRARIES
# -----------------------------------------------------------------------------
import pandas as pd
import io  # Required to read string data as a file
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import numpy as np

# STEP 2: LOADING THE DATA FROM A TEXT STRING
# -----------------------------------------------------------------------------
# Since online compilers can't access local files, we paste a sample of the
# data directly into the script.

# A sample of the dataset is stored in this multi-line string.
csv_data = """step,type,amount,nameOrig,oldbalanceOrg,newbalanceOrig,nameDest,oldbalanceDest,newbalanceDest,isFraud,isFlaggedFraud
1,PAYMENT,9839.64,C1231006815,170136.0,160296.36,M1979787155,0.0,0.0,0,0
1,PAYMENT,1864.28,C1666544295,21249.0,19384.72,M2044282225,0.0,0.0,0,0
1,TRANSFER,181.0,C1305486145,181.0,0.0,C553264065,0.0,0.0,1,0
1,CASH_OUT,181.0,C840083671,181.0,0.0,C38997010,21182.0,0.0,1,0
1,PAYMENT,11668.14,C2048537720,41554.0,29885.86,M1230701703,0.0,0.0,0,0
1,PAYMENT,7817.71,C90045638,53860.0,46042.29,M573487274,0.0,0.0,0,0
1,TRANSFER,2806.0,C1420196421,2806.0,0.0,C972765878,0.0,0.0,1,0
1,CASH_OUT,2806.0,C2101527076,2806.0,0.0,C1007251739,26202.0,0.0,1,0
1,PAYMENT,7107.77,C154988899,183195.0,176087.23,M408069119,0.0,0.0,0,0
1,PAYMENT,7861.64,C1912850431,176087.23,168225.59,M633326333,0.0,0.0,0,0
1,PAYMENT,4024.36,C1265012928,2671.0,0.0,M1176932104,0.0,0.0,0,0
1,DEBIT,5337.77,C712410124,41720.0,36382.23,C195600860,41898.0,40348.79,0,0
1,DEBIT,9644.94,C1900366749,4465.0,0.0,C997608398,10845.0,157982.12,0,0
1,PAYMENT,3099.97,C249177573,20771.0,17671.03,M2096539129,0.0,0.0,0,0
1,PAYMENT,2560.74,C1648232591,5070.0,2509.26,M972865270,0.0,0.0,0,0
"""

# Use pandas to read the string data as if it were a file
data = pd.read_csv(io.StringIO(csv_data))

print("Dataset loaded successfully from string!")

# STEP 3: EXPLORING AND PREPARING THE DATA
# -----------------------------------------------------------------------------
# We map the transaction 'type' to numbers so the model can process it.
data['type'] = data['type'].map({
    'PAYMENT': 1,
    'CASH_IN': 2,
    'CASH_OUT': 3,
    'TRANSFER': 4,
    'DEBIT': 5
})

# STEP 4: SELECTING FEATURES AND TARGET VARIABLE
# -----------------------------------------------------------------------------
# We choose the columns (features) to train the model on.
features = ['type', 'amount', 'oldbalanceOrg', 'newbalanceOrig']
target = 'isFraud'

X = data[features]
y = data[target]

# STEP 5: SPLITTING THE DATA INTO TRAINING AND TESTING SETS
# -----------------------------------------------------------------------------
# We split the data: 80% for training the model, 20% for testing it.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f"\nData split into training and testing sets:")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# STEP 6: TRAINING THE MACHINE LEARNING MODEL
# -----------------------------------------------------------------------------
# We train a Decision Tree model on our data.
print("\nTraining the Decision Tree model...")
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)
print("Model training complete!")

# STEP 7: EVALUATING THE MODEL'S PERFORMANCE
# -----------------------------------------------------------------------------
# We check the model's accuracy on the unseen test data.
predictions = model.predict(X_test)
model_accuracy = accuracy_score(y_test, predictions)
print(f"\nModel Accuracy: {model_accuracy * 100:.2f}%")

# We print a more detailed report of the model's performance.
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# STEP 8: MAKING A PREDICTION ON A NEW TRANSACTION
# -----------------------------------------------------------------------------
# Let's test the model on a sample fraudulent transaction.
# Features: Type=TRANSFER [4], Amount=181.0, Old Balance=181.0, New Balance=0.0
print("\n--- Testing the model on a new transaction ---")
new_transaction_features = np.array([[4, 181.0, 181.0, 0.0]])

prediction_result = model.predict(new_transaction_features)

print(f"Transaction Features: {new_transaction_features[0]}")
if prediction_result[0] == 1:
    print("Prediction: This transaction is likely FRAUDULENT. 🚨")
else:
    print("Prediction: This transaction is likely NOT fraudulent. ✅")

# =============================================================================
# END OF SCRIPT
# =============================================================================
