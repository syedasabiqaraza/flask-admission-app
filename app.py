from flask import Flask, render_template, request, redirect, url_for
from users import users_list
import joblib
import numpy as np

app = Flask(__name__)

# Load the saved model and scaler
model = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")

@app.route('/')
def home():
    return redirect(url_for('register'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        users_list.append({'username': username, 'password': password})
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        for user in users_list:
            if user['username'] == username and user['password'] == password:
                return redirect(url_for('welcome', username=username))
        return "Invalid credentials"
    return render_template('login.html')

@app.route('/welcome/<username>', methods=['GET', 'POST'])
def welcome(username):
    prediction = None
    if request.method == 'POST':
        gre = float(request.form['gre'])
        toefl = float(request.form['toefl'])
        university_rating = int(request.form['university_rating'])
        sop = float(request.form['sop'])
        lor = float(request.form['lor'])
        cgpa = float(request.form['cgpa'])
        research = int(request.form['research'])

        features = np.array([[gre, toefl, university_rating, sop, lor, cgpa, research]])
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        prediction = round(prediction, 2)

    return render_template('welcome.html', username=username, prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
