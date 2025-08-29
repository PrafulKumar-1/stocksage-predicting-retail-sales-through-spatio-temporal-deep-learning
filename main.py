import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Generate synthetic data
np.random.seed(42)
num_locations = 3
num_products = 5
num_days = 365

dates = pd.date_range(start='2023-01-01', periods=num_days)
location_ids = [f'Location_{i}' for i in range(num_locations)]
product_ids = [f'Product_{i}' for i in range(num_products)]

data = []
for date in dates:
    for location_id in location_ids:
        for product_id in product_ids:
            # Simulate sales based on date, location, and product
            base_sales = 10 + np.sin(date.dayofyear / 365 * 2 * np.pi) * 5
            location_effect = np.random.normal(0, 2) # Location-specific variation
            product_effect = np.random.normal(0, 3) # Product-specific variation
            sales = max(0, int(base_sales + location_effect + product_effect + np.random.normal(0, 1)))
            data.append([date, location_id, product_id, sales])

df = pd.DataFrame(data, columns=['Date', 'LocationID', 'ProductID', 'Sales'])
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

# Feature Engineering
df['DayOfWeek'] = df.index.dayofweek
df['Month'] = df.index.month
df['Year'] = df.index.year

# One-hot encode categorical features
df = pd.get_dummies(df, columns=['LocationID', 'ProductID', 'DayOfWeek', 'Month'])

# Scale the data
scaler = MinMaxScaler()
sales_scaler = MinMaxScaler() # Separate scaler for sales

numerical_cols = ['Sales', 'Year'] + [col for col in df.columns if 'LocationID' in col or 'ProductID' in col or 'DayOfWeek' in col or 'Month' in col]
df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

# Prepare data for LSTM
def prepare_data(df, n_steps):
    X, y = [], []
    for i in range(n_steps, len(df)):
        X.append(df.iloc[i-n_steps:i].values)
        y.append(df['Sales'].iloc[i])
    return np.array(X), np.array(y)

n_steps = 14 # Use the past 14 days to predict the next day's sales
X, y = prepare_data(df, n_steps)

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Reshape for LSTM input (samples, time steps, features)
n_features = X.shape[2]

# Build the LSTM model
model = tf.keras.models.Sequential([
    tf.keras.layers.LSTM(50, activation='relu', input_shape=(n_steps, n_features), return_sequences=True),
    tf.keras.layers.LSTM(50, activation='relu'),
    tf.keras.layers.Dense(1)
])

model.compile(optimizer='adam', loss='mse')

# Train the model
model.fit(X_train, y_train, epochs=10, verbose=0)

# Evaluate the model
loss = model.evaluate(X_test, y_test, verbose=0)
print(f'Mean Squared Error on Test Data: {loss}')

# Make predictions
predictions = model.predict(X_test)

# Inverse transform the predictions and actual values
# Create a dummy dataframe to inverse transform 'Sales' only
dummy_array = np.zeros((len(predictions), len(numerical_cols)))
dummy_array[:, 0] = predictions[:, 0] # Fill 'Sales' column with predictions
predictions_original_scale = scaler.inverse_transform(dummy_array)[:, 0]

dummy_array = np.zeros((len(y_test), len(numerical_cols)))
dummy_array[:, 0] = y_test # Fill 'Sales' column with actual values
y_test_original_scale = scaler.inverse_transform(dummy_array)[:, 0]

# Plot predictions vs actual
plt.figure(figsize=(12, 6))
plt.plot(y_test_original_scale, label='Actual Sales')
plt.plot(predictions_original_scale, label='Predicted Sales')
plt.xlabel('Time')
plt.ylabel('Sales')
plt.title('Sales Prediction vs Actual')
plt.legend()
plt.show()