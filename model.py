import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
df = pd.read_csv('dataset.csv')

# Inputs and Output
X = df[['distance', 'traffic', 'time']]
y = df['eta']

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
pickle.dump(model, open('model.pkl', 'wb'))

print("Model trained using dataset!")