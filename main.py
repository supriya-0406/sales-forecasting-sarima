import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX

# Load data
df = pd.read_csv("sales_data.csv")

# Convert Date column
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

print("Dataset Preview:")
print(df.head())

# Plot data
plt.plot(df['Sales'])
plt.title("Sales Data with Seasonality")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.show()

# Build SARIMA model
model = SARIMAX(
    df['Sales'],
    order=(1,1,1),           # ARIMA part
    seasonal_order=(1,1,1,7) # Seasonal part (7 = weekly)
)

model_fit = model.fit()

# Forecast next 7 days
forecast = model_fit.forecast(steps=7)

print("\nForecasted Sales:")
print(forecast)

# Plot forecast
plt.plot(df['Sales'], label="Actual")
plt.plot(forecast, label="Forecast")
plt.legend()
plt.title("Sales Forecast using SARIMA")
plt.show()
