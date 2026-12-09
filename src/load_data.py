import pandas as pd

df1 = pd.read_excel("data/sea_mining_2015_2019.xlsx")
df2 = pd.read_excel("data/sea_mining_2020_2025.xlsx")

print(df1.shape)
print(df2.shape)

df = pd.concat([df1, df2], ignore_index=True)

print(df.shape)

print(df.head())
print(df.columns)
print(df.info())