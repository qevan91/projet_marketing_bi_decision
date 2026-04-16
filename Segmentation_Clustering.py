import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('data/marketing_cleaned.csv')

features = ['Income', 'Total_Depenses', 'Age', 'Enfants_Total', 'Recency']
X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

plt.figure(figsize=(10, 6))
sns.scatterplot(x='Income', y='Total_Depenses', hue='Cluster', palette='viridis', data=df)
plt.title('Segmentation des clients en 3 groupes (K-Means)')
plt.xlabel('Revenu')
plt.ylabel('Dépenses Totales')
plt.show()

df.to_csv('data/marketing_clustered.csv', index=False)
