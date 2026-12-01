import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder


# 1. Load & Clean Data
heart = pd.read_csv("2_heart_attack_prediction_indonesia_dataset.csv")
heart = heart.drop("alcohol_consumption", axis=1)
heart = heart[heart["cholesterol_ldl"] > 0]


# outliers
# Check negative and zero LDL cholesterol values
(heart['cholesterol_ldl'] < 0).sum()
(heart['cholesterol_ldl'] == 0).sum()

# Remove records with zero or negative LDL cholesterol
heart = heart[heart['cholesterol_ldl'] > 0]


# 2. Encoding
encoder = OrdinalEncoder(categories=[["Low", "Middle", "High"]])
heart["income_level"] = encoder.fit_transform(heart[["income_level"]])

for col in ["gender", "region", "EKG_results", "dietary_habits"]:
    le = LabelEncoder()
    heart[col] = le.fit_transform(heart[col])

for col in ["stress_level", "air_pollution_exposure", "physical_activity"]:
    encoder = OrdinalEncoder(categories=[["Low", "Moderate", "High"]])
    heart[col] = encoder.fit_transform(heart[[col]])

heart = pd.get_dummies(heart, columns=["smoking_status"], dtype=int)

# 3. Train Test Split
y = heart["heart_attack"].reset_index(drop=True)
x = heart[
    [
        "age",
        "hypertension",
        "diabetes",
        "cholesterol_level",
        "obesity",
        "previous_heart_disease",
        "fasting_blood_sugar",
        "smoking_status_Current",
    ]
].reset_index(drop=True)

feature_columns = x.columns.tolist()

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# 4. Random Forest (Weighted with threshold 0.58)
rf_weighted = RandomForestClassifier(
    criterion="entropy",
    n_estimators=200,
    max_depth=12,
    min_samples_leaf=10,
    class_weight={0: 1, 1: 3},
    n_jobs=-1,
    random_state=42,
)
rf_weighted.fit(x_train, y_train)
y_prob_rf = rf_weighted.predict_proba(x_test)[:, 1]
y_pred_rf_thresh = (y_prob_rf >= 0.58).astype(int)
print(confusion_matrix(y_test, y_pred_rf_thresh))
print("Accuracy :", accuracy_score(y_test, y_pred_rf_thresh))
print("Precision:", precision_score(y_test, y_pred_rf_thresh))
print("Recall   :", recall_score(y_test, y_pred_rf_thresh))
print("F1 score :", f1_score(y_test, y_pred_rf_thresh))



# 7. Save Model & Feature Columns to Pickle File
pickle.dump(rf_weighted, open('heart_model.pkl', 'wb'))
pickle.dump(feature_columns, open('feature_columns.pkl', 'wb'))

print('Model training and saving completed successfully!')
