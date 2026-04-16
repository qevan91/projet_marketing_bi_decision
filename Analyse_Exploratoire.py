import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Chargement et préparation des données
df = pd.read_csv('data/marketing_cleaned.csv')
df['Dt_Customer'] = pd.to_datetime(df['Dt_Customer'])
date_max = df['Dt_Customer'].max()
df['Anciennete_Jours'] = (date_max - df['Dt_Customer']).dt.days

# Dispersion des Revenus
plt.figure(figsize=(8, 5))
sns.boxplot(y=df['Income'], color='skyblue')
plt.title('Dispersion des Revenus Annuels')
plt.ylabel('Revenu (€)')
plt.show()

# Dispersion des Dépenses
plt.figure(figsize=(8, 5))
sns.boxplot(y=df['Total_Depenses'], color='lightgreen')
plt.title('Dispersion des Dépenses Totales')
plt.ylabel('Dépenses (€)')
plt.show()

# Dépenses par Éducation
plt.figure(figsize=(10, 6))
sns.barplot(x='Education', y='Total_Depenses', data=df, errorbar=None, palette='Blues_d')
plt.title("Dépenses moyennes par Niveau d'Éducation")
plt.xticks(rotation=45)
plt.ylabel('Dépenses Moyennes (€)')
plt.show()

# Dépenses par Statut Marital
plt.figure(figsize=(10, 6))
sns.barplot(x='Marital_Status', y='Total_Depenses', data=df, errorbar=None, palette='Greens_d')
plt.title('Dépenses moyennes par Statut Marital')
plt.ylabel('Dépenses Moyennes (€)')
plt.show()

#  Acceptation selon les Enfants
plt.figure(figsize=(8, 5))
sns.barplot(x='Enfants_Total', y='Response', data=df, errorbar=None, palette='magma')
plt.title("Taux d'acceptation de la campagne selon le nombre d'enfants")
plt.xlabel("Nombre d'enfants à charge")
plt.ylabel("Taux d'acceptation (Proportion)")
plt.show()

# Distribution de l'Income
plt.figure(figsize=(8, 5))
sns.kdeplot(data=df, x='Income', hue='Response', fill=True, palette='husl', alpha=0.6)
plt.title('Distribution des Revenus par Réponse')
plt.show()

# Distribution de Total_Depenses
plt.figure(figsize=(8, 5))
sns.kdeplot(data=df, x='Total_Depenses', hue='Response', fill=True, palette='husl', alpha=0.6)
plt.title('Distribution des Dépenses Totales par Réponse')
plt.show()

# Distribution de l'Ancienneté
plt.figure(figsize=(8, 5))
sns.kdeplot(data=df, x='Anciennete_Jours', hue='Response', fill=True, palette='husl', alpha=0.6)
plt.title("Distribution de l'Ancienneté par Réponse")
plt.show()

# Distribution de l'Age
plt.figure(figsize=(8, 5))
sns.kdeplot(data=df, x='Age', hue='Response', fill=True, palette='husl', alpha=0.6)
plt.title("Distribution de l'Age par Réponse")
plt.show()

# Total Depenses vs Income
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x='Income', y='Total_Depenses', hue='Response', palette='husl', alpha=0.6)
plt.title('Relation : Dépenses vs Revenus')
plt.show()

# Anciennete Jours vs Income
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x='Income', y='Anciennete_Jours', hue='Response', palette='husl', alpha=0.6)
plt.title('Relation : Ancienneté vs Revenus')
plt.show()

# Anciennete Jours vs Total Depenses
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x='Total_Depenses', y='Anciennete_Jours', hue='Response', palette='husl', alpha=0.6)
plt.title('Relation : Ancienneté vs Dépenses')
plt.show()

# Age vs Income
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x='Income', y='Age', hue='Response', palette='husl', alpha=0.6)
plt.title('Relation : Age vs Revenus')
plt.show()

# Age vs Total Depenses
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x='Total_Depenses', y='Age', hue='Response', palette='husl', alpha=0.6)
plt.title('Relation : Age vs Dépenses')
plt.show()

# Age vs Anciennete Jours
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x='Anciennete_Jours', y='Age', hue='Response', palette='husl', alpha=0.6)
plt.title('Relation : Age vs Ancienneté')
plt.show()

# Corrélation
plt.figure(figsize=(8, 6))
canaux = ['NumWebPurchases', 'NumCatalogPurchases', 'NumStorePurchases', 'Total_Depenses']
sns.heatmap(df[canaux].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Corrélation entre les Canaux d'Achat et les Dépenses")
plt.show()