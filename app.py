from flask import Flask, request, jsonify
import pickle

app = Flask(__name__)

# Load trained model
model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return "AI Model Running"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json

    distance = data['distance']
    traffic = data['traffic']
    time = data['time']

    # Predict using trained model
    result = model.predict([[distance, traffic, time]])

    return jsonify({
        "eta": float(result[0])
    })

if __name__ == '__main__':
    app.run()