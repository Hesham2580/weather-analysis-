import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import  RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import  accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os 
os.chdir(r'C:\Users\Ebu\Desktop\python\project_and_Hw')


df = pd.read_csv("weather_forecast_data.csv")


df_encoded = df.copy()
binary_cols = ['Rain']
df_encoded[binary_cols] = df_encoded[binary_cols].apply(lambda x: x.map({'rain': 1, 'no rain': 0}))

# -----------------------
# 🔹 Classification:
df_encoded['weather'] = df_encoded['Rain'].map({1: 'rain', 0: 'no rain'})
y_clf = df_encoded['weather']


X_clf = df_encoded.drop(['weather','Rain'], axis=1)

# Scale
scaler = MinMaxScaler()
X_clf_scaled = scaler.fit_transform(X_clf)


X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_clf_scaled, y_clf, test_size=0.35, random_state=42, stratify=y_clf
)

rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
rf_clf.fit(X_train_c, y_train_c)
y_pred_c = rf_clf.predict(X_test_c)

print("\n📊 Classification Results:")
print("Accuracy:", accuracy_score(y_test_c, y_pred_c))

# Confusion Matrix
cm = confusion_matrix(y_test_c, y_pred_c, labels=['no rain','rain'])
print(cm)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['no rain','rain'], yticklabels=['no rain','rain'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix for Rain Prediction')
plt.show()

# Feature Importance
feature_importance = pd.DataFrame({
    'feature': X_clf.columns,
    'importance': rf_clf.feature_importances_
}).sort_values('importance', ascending=False)

plt.figure(figsize=(10,6))
sns.barplot(x='importance', y='feature', data=feature_importance.head(10))
plt.title('Top 10 Features Importance for Rain Prediction')
plt.tight_layout()
plt.show()

# -----------------------

new_data = {
    'Humidity': [90],
    'Wind_Speed': [20],
    'Cloud_Cover': [80],
    'Pressure': [1014],

}

new_df = pd.DataFrame(new_data)

# to order 
new_df = new_df.reindex(columns=X_clf.columns, fill_value=0)

# Scale new data
new_scaled = scaler.transform(new_df)

prediction = rf_clf.predict(new_scaled)
print(f"\n Prediction for new data: It will {'rain' if prediction[0]=='rain' else 'not rain'} today.")


# | Humidity (%) | Wind Speed (km/h) | Cloud Cover (%) | Pressure (hPa) | Rain (True) |
# | ------------ | ----------------- | --------------- | -------------- | ----------- |
# | 27           | 12                | 20              | 1012           | No          |
# | 30           | 10                | 25              | 1010           | No          |
# | 25           | 15                | 30              | 1015           | No          |
# | 35           | 8                 | 40              | 1013           | No          |
# | 20           | 18                | 15              | 1011           | No          |
# | 40           | 10                | 50              | 1014           | No          |
# | 45           | 12                | 55              | 1012           | No          |
# | 50           | 14                | 60              | 1010           | No          |
# | 55           | 16                | 65              | 1009           | No          |
# | 60           | 18                | 70              | 1008           | No          |

# | Humidity (%) | Wind Speed (km/h) | Cloud Cover (%) | Pressure (hPa) | Rain (True) |
# | ------------ | ----------------- | --------------- | -------------- | ----------- |
# | 65           | 12                | 60              | 1012           | Yes         |
# | 70           | 14                | 65              | 1010           | Yes         |
# | 75           | 10                | 55              | 1015           | Yes         |
# | 80           | 16                | 70              | 1013           | Yes         |
# | 85           | 18                | 75              | 1011           | Yes         |
# | 90           | 20                | 80              | 1014           | Yes         |
# | 95           | 22                | 85              | 1012           | Yes         |
# | 80           | 14                | 65              | 1010           | Yes         |
# | 70           | 12                | 55              | 1008           | Yes         |
# | 60           | 10                | 45              | 1006           | Yes         |

