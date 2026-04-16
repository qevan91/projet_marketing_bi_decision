import pandas as pd
import numpy as np

df = pd.read_csv('data/marketing_campaign.csv', sep=';')

print("Dimensions du dataset :", df.shape)
print("\nValeurs manquantes par colonne :")
print(df.isnull().sum())

df['Income'] = df['Income'].fillna(df['Income'].median())

df['Age'] = 2014 - df['Year_Birth']

df['Total_Depenses'] = df['MntWines'] + df['MntFruits'] + df['MntMeatProducts'] + \
                       df['MntFishProducts'] + df['MntSweetProducts'] + df['MntGoldProds']

df['Enfants_Total'] = df['Kidhome'] + df['Teenhome']

df['Marital_Status'] = df['Marital_Status'].replace(['Married', 'Together'], 'En couple')
df['Marital_Status'] = df['Marital_Status'].replace(['Divorced', 'Widow', 'Alone', 'YOLO', 'Absurd', 'Single'], 'Celibataire')

df = df[(df['Age'] < 90) & (df['Income'] < 200000)]

colonnes_a_supprimer = ['Z_CostContact', 'Z_Revenue', 'Year_Birth']
df = df.drop(columns=colonnes_a_supprimer)

df.to_csv('marketing_cleaned.csv', index=False)
