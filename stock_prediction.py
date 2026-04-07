import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("stock.csv")

print(df.head())

df['Date'] = pd.to_datetime(df['Date'])

df.set_index('Date', inplace=True)

print(df.info())

plt.figure(figsize=(10,5))

plt.plot(df['Close'])

plt.title("Stock Closing Price")

plt.xlabel("Date")

plt.ylabel("Price")

plt.show()

data = df[['Close']]

train = data[:'2022']

test = data['2023':]

from statsmodels.tsa.arima.model import ARIMA

model = ARIMA(train, order=(5,1,0))

model_fit = model.fit()

print(model_fit.summary())

predictions = model_fit.forecast(steps=len(test))

predictions = pd.DataFrame(predictions)

predictions.index = test.index

plt.figure(figsize=(10,5))

plt.plot(train['Close'], label="Train")

plt.plot(test['Close'], label="Actual")

plt.plot(predictions, label="Predicted")

plt.legend()

plt.title("Stock Price Prediction")

plt.show()

from sklearn.metrics import mean_squared_error

rmse = np.sqrt(mean_squared_error(test, predictions))

print("RMSE:", rmse)