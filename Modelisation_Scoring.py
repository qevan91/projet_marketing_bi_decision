import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

df = pd.read_csv('marketing_clustered.csv')

features_model = ['Income', 'Total_Depenses', 'Age', 'Enfants_Total', 'Recency', 'NumWebPurchases', 'NumStorePurchases']
X = df[features_model]
y = df['Response']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

modele = LogisticRegression(max_iter=2000, random_state=42)
modele.fit(X_train, y_train)

y_pred = modele.predict(X_test)
print("Précision :", round(accuracy_score(y_test, y_pred), 3))
print("\nRapport de classification :\n", classification_report(y_test, y_pred))

joblib.dump(modele, 'modele_scoring.pkl')
print("Modèle exporté")