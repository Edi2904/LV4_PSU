import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ucitavanje ociscenih podataka
df = pd.read_csv('cars_processed.csv')

df['fuel'] = df['fuel'].map({'Diesel': 1, 'Petrol': 0})
df = df.dropna(subset=['fuel'])

print(df.info())

# razliciti prikazi
sns.pairplot(df, hue='fuel')
sns.relplot(data=df, x='km_driven', y='selling_price', hue='fuel')

df = df.drop(['name', 'mileage'], axis=1)

obj_cols = df.select_dtypes(include='str').columns.values.tolist()
num_cols = df.select_dtypes(np.number).columns.values.tolist()

fig = plt.figure(figsize=[15, 8])
for col in range(len(obj_cols)):
    plt.subplot(2, 2, col+1)
    sns.countplot(x=obj_cols[col], data=df)

df.boxplot(by='fuel', column=['selling_price'], grid=False)
df.hist(['selling_price'], grid=False)

tabcorr = df[num_cols].corr()
sns.heatmap(df[num_cols].corr(), annot=True, linewidths=2, cmap='coolwarm')

plt.show()

df = pd.read_csv('cars_processed.csv')

print('\n' + '='*50)
print('Pitanja')
print('='*50)


print(f'\n1. Broj automobila u datasetu: {len(df)}')

print('\n2. Tip pojedinog stupca:')
print(df.dtypes)

idx_max = df['selling_price'].idxmax()
idx_min = df['selling_price'].idxmin()
print(f'\n3. Automobil s najvecom cijenom: {df.loc[idx_max, "name"]} '
f'(selling_price = {df.loc[idx_max, "selling_price"]:.4f})')
print(f' Automobil s najmanjom cijenom: {df.loc[idx_min, "name"]} '
f'(selling_price = {df.loc[idx_min, "selling_price"]:.4f})')

broj_2012 = len(df[df['year'] == 2012])
print(f'\n4. Broj automobila proizvedenih 2012. godine: {broj_2012}')

idx_max_km = df['km_driven'].idxmax()
idx_min_km = df['km_driven'].idxmin()
print(f'\n5. Automobil s najvise kilometara: {df.loc[idx_max_km, "name"]} '
f'({df.loc[idx_max_km, "km_driven"]} km)')
print(f' Automobil s najmanje kilometara: {df.loc[idx_min_km, "name"]} '
f'({df.loc[idx_min_km, "km_driven"]} km)')

najcesci_broj_sjedala = df['seats'].mode()[0]
print(f'\n6. Najcesci broj sjedala: {int(najcesci_broj_sjedala)}')

df['fuel_numeric'] = df['fuel'].map({'Diesel': 1, 'Petrol': 0})

km_dizel = df[df['fuel_numeric'] == 1]['km_driven'].mean()
km_benzin = df[df['fuel_numeric'] == 0]['km_driven'].mean()
print(f'\n7. Prosjecna kilometraza - Diesel (1): {km_dizel:.2f} km')
print(f' Prosjecna kilometraza - Petrol (0): {km_benzin:.2f} km')


