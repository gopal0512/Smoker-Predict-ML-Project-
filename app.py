from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained model
model = pickle.load(open('smoker_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get data from form
    age = int(request.form['age'])
    sex = int(0 if request.form['sex'] == 'male' else 1)
    bmi = float(request.form['bmi'])
    children = int(request.form['children'])
    region_mapping = {'southeast':0,'southwest':1,'northeast':2,'northwest':3}
    region = region_mapping[request.form['region']]

    # Create array for prediction
    input_data = np.array([age, sex, bmi, children, region]).reshape(1,-1)

    # Predict
    prediction = model.predict(input_data)
    output = 'Smoker' if prediction[0]==0 else 'Non-Smoker'

    return render_template('index.html', prediction_text=output)

if __name__ == "__main__":
    app.run(debug=True)
