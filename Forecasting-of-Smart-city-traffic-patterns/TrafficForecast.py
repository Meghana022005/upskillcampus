import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import holidays

dset1 = 'datasets/train_aWnotuB.csv'
dset2 = 'datasets/datasets_8494_11879_test_BdBKkAj.csv'
train_df = pd.read_csv(dset1)
test_df = pd.read_csv(dset2)

train_df['DateTime'] = pd.to_datetime(train_df['DateTime'], format='%d-%m-%Y %H:%M')
test_df['DateTime'] = pd.to_datetime(test_df['DateTime'], format='%d-%m-%Y %H:%M')

india_holidays = holidays.India()
for df in [train_df, test_df]:
    df['Is_Holiday'] = df['DateTime'].dt.date.astype('datetime64[ns]').isin(india_holidays)

for df in [train_df, test_df]:
    df['Year'] = df['DateTime'].dt.year
    df['Month'] = df['DateTime'].dt.month
    df['Day'] = df['DateTime'].dt.day
    df['Hour'] = df['DateTime'].dt.hour
    df['Weekday'] = df['DateTime'].dt.dayofweek  # Monday=0, Sunday=6

le = LabelEncoder()
train_df['Junction'] = le.fit_transform(train_df['Junction'].astype(str))
test_df['Junction'] = le.transform(test_df['Junction'].astype(str))

features = ['Year', 'Month', 'Day', 'Hour', 'Weekday', 'Junction', 'Is_Holiday']
target = 'Vehicles'

X = train_df[features]
y = train_df[target]

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

params = {
    'objective': 'regression',
    'metric': 'rmse',
    'n_estimators': 1000,
    'learning_rate': 0.05,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 1,
    'verbose': -1,
    'n_jobs': -1,
    'seed': 42
}

model = lgb.LGBMRegressor(**params)
model.fit(X_train, y_train,
          eval_set=[(X_train, y_train), (X_val, y_val)],
          eval_metric='rmse',
          callbacks=[lgb.early_stopping(100, verbose=True)])


test_predictions = model.predict(test_df[features])

submission_df = pd.DataFrame({'ID': test_df['ID'], 'Vehicles': test_predictions})

submission_df['Vehicles'] = submission_df['Vehicles'].astype(int)

submission_df.to_csv('submission.csv', index=False)

print("Submission file 'submission.csv' created successfully!")
print(submission_df.head())
