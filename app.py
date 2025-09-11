import pandas as pd
from flask import Flask, request, render_template
import joblib

app = Flask(__name__)

model = joblib.load("car_price_model.pkl")
pipeline = joblib.load("car_price_pipeline.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        
        present_price = float(request.form["presentprice"])
        driven_kms = int(request.form["drivenkms"])
        fuel_type = request.form["fueltype"]
        selling_type = request.form["sellingtype"]
        transmission = request.form["transmission"]
        owner = int(request.form["owner"])
        car_age = int(request.form["car_age"])   

        
        input_data = pd.DataFrame([{
            "Present_Price": present_price,
            "Driven_kms": driven_kms,
            "Fuel_Type": fuel_type,
            "Selling_type": selling_type,
            "Transmission": transmission,
            "Owner": owner,
            "car_age": car_age
        }])

     
        print("Input DataFrame Columns:", input_data.columns.tolist())

       
        transformed_input = pipeline.transform(input_data)
        prediction = model.predict(transformed_input)
        output = round(prediction[0], 2)

        return render_template("index.html", prediction_text=f"Predicted Price: ₹{output} Lakhs")

    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)
