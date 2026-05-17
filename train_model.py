import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

df = pd.read_csv('traffic_data.csv')

X = df[['hour', 'day_type', 'weather', 'vehicle_count']]
y = df['traffic']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Model Accuracy Report:")
print(classification_report(y_test, y_pred, target_names=['Low', 'Medium', 'Heavy']))

joblib.dump(model, 'traffic_model.pkl')
print("Model saved: traffic_model.pkl")