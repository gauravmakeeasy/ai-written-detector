import pandas as pd

print('loading with engine=python')
df = pd.read_csv('AI_Human.csv', engine='python')
print('shape', df.shape)
print('columns', list(df.columns))
print(df.iloc[:2].to_dict())
