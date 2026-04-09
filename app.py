from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle

app = Flask(__name__)
CORS(app)   # ✅ THIS LINE FIXES YOUR ERROR

model = pickle.load(open('model.pkl', 'rb'))

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    
    result = model.predict([[data['distance'], data['traffic'], data['time']]])
    
    return jsonify({
        "eta": float(result[0])
    })

if __name__ == '__main__':
    app.run()