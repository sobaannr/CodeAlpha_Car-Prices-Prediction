# Car Price Prediction with Machine Learning  

This project predicts **used car prices** based on features such as mileage, fuel type, transmission, and ownership history.  
It demonstrates **data preprocessing, feature engineering, model training, evaluation, and visualization** using multiple regression algorithms.  

---

## 🚗 Project Overview  
- **Objective**: Predict the selling price of used cars using machine learning.  
- **Dataset**: 301 rows × 9 columns (`car data.csv`).  
- **Target Variable**: `Selling_Price`  
- **Features**:  
  - `Year` → manufacturing year (converted into `car_age`)  
  - `Present_Price` → current showroom price  
  - `Driven_Kms` → kilometers driven  
  - `Fuel_Type` → petrol/diesel/CNG  
  - `Selling_Type` → individual/dealer  
  - `Transmission` → manual/automatic  
  - `Owner` → number of past owners  

---

## 📂 Workflow  

### 1. Data Preprocessing  
- Converted `Year` → `Car_Age`  
- Dropped unused columns (`Year`, `Car_Name`)  
- Handled categorical features using **OneHotEncoding**  
- Standardized numeric features  

### 2. Model Training & Evaluation  
- Algorithms used:  
  - Linear Regression  
  - Decision Tree Regressor  
  - Random Forest Regressor  
- Evaluation metric: **Root Mean Squared Error (RMSE)** with **10-fold Cross Validation**  

### 3. Visualization & EDA (`visualization.ipynb`)  
- Correlation heatmap for numerical features  
- Boxplots for categorical features vs. Selling Price  
- Distribution plots for Selling Price & Driven Kms  
- Helps in detecting **outliers, trends, and feature relationships**  

### 4. Inference (Flask App)  
- `main.py` → trains and saves model + pipeline  
- `app.py` → Flask app for predicting car prices  
- User enters car details in a web form, app predicts price instantly  
- `templates/` → HTML frontend  
- `static/` → CSS styling  

---

## 📊 Results (Cross-Validation RMSE)  
| Model                | Mean RMSE | Std Dev |
|----------------------|-----------|---------|
| Linear Regression    |  1.845153 | 1.119552|
| Decision Tree        |  1.247276 | 1.273298|
| Random Forest        |  1.062171 | 1.308390|

---


## ▶️ Demo Video
A **demo video is available on LinkedIn**, where I showcase:
- Jupyter Notebook (`visualization.ipynb`)
- Training script (`main.py`) with **cross-validation**
- Flask backend (`app.py`)
- Frontend (`index.html` + `style.css`)
- The Flask app running on **localhost**

---

## 🛠️ How to Run  
1. Clone this repository:  
   ```bash
   git clone https://github.com/sobaannr/Car-Price-Prediction-ML.git
   cd Car-Price-Prediction-ML
2. Install dependencies:
   pip install -r requirements.txt

