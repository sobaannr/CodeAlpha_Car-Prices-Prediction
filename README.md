# Car Price Prediction with Machine Learning  

This project predicts **used car prices** based on features such as mileage, fuel type, transmission, and ownership history. It demonstrates **data preprocessing, feature engineering, model training, and evaluation** using multiple regression algorithms.  

---

## Project Overview  
- **Objective**: Predict the selling price of used cars using machine learning.  
- **Dataset**: 301 rows × 9 columns (`car data.csv`).  
- **Target Variable**: `Selling_Price`  
- **Features**:  
  - `Year` → manufacturing Year (converted into car age)  
  - `Present_Price` → current showroom price  
  - `Driven_Kms` → kilometers driven  
  - `Fuel_Type` → petrol/diesel/CNG  
  - `Selling_Type` → individual/dealer  
  - `transmission` → manual/automatic  
  - `owner` → number of past owners  

---

## Workflow  
1. **Data Preprocessing**  
   - Converted `Year` → `car_age`  
   - Dropped unused columns (`Year`, `Car_Name`)  
   - Handled categorical features using **OneHotEncoding**  
   - Standardized numeric features  

2. **Model Training & Evaluation**  
   - Algorithms used:  
     - Linear Regression  
     - Decision Tree Regressor  
     - Random Forest Regressor  
   - Evaluation metric: **Root Mean Squared Error (RMSE)** using **10-fold Cross Validation**  

3. **Inference**  
   - `main.py` loads trained model + pipeline  
   - Takes new car data from `input.csv`  
   - Outputs predictions to `output.csv`  

---

## Results (Cross-Validation RMSE)  
| Model                | Mean RMSE | Std Dev |
|----------------------|-----------|---------|
| Linear Regression    |  1.845153 | 1.119552|
| Decision Tree        |  1.247276 | 1.273298|
| Random Forest        |  1.062171 | 1.308390|

--- 
