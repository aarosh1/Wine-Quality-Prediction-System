# 🍷 Wine Quality Prediction System

## 📌 About the Project

This project focuses on predicting the quality of wine using machine learning techniques. The idea is to use different physicochemical properties of wine (like alcohol content, acidity, sulphates, etc.) to estimate a quality score.

Along with the model, I built an interactive dashboard using Streamlit where users can adjust input values and instantly see the predicted wine quality.

---

## 🚀 What this project includes

* A complete machine learning workflow in a Jupyter Notebook
* A trained Random Forest model for prediction
* An interactive Streamlit dashboard
* Visualisations to better understand the results

---

## 🧠 How it works

1. The dataset is first explored and cleaned
2. Features are scaled using StandardScaler
3. A Random Forest model is trained and tuned
4. The model is then used in a Streamlit app for real-time predictions

---

## 📁 Project Files

```
app.py                                  # Streamlit dashboard
wineQualityPredictionSystem.ipynb       # Full ML workflow
winequality-red.csv                    # Dataset (red wine)
winequality-white.csv                  # Dataset (white wine)
requirements.txt                       # Dependencies
README.md                              # Project documentation
```

---

## ⚙️ How to run the project

### 1. Clone the repository

```
git clone https://github.com/aarosh1/wine-quality-dashboard.git
cd wine-quality-dashboard
```

### 2. Install required libraries

```
pip install -r requirements.txt
```

### 3. Run the Streamlit app

```
streamlit run app.py
```

---

## 📊 Dashboard

The dashboard lets you:

* Adjust wine properties using sliders
* Get a predicted quality score (0–10)
* View charts like gauge and radar plots
* See which features influence the prediction most

---

## 📓 Notebook

The notebook (`wineQualityPredictionSystem.ipynb`) contains:

* Data analysis and visualisation
* Feature engineering
* Model training and evaluation

---

## ⚠️ Note on model files

The trained model files (`.pkl`) are not uploaded because of GitHub size limits.

To generate them, just run the notebook:

```
wineQualityPredictionSystem.ipynb
```

---

## 🛠️ Tools & Libraries

* Python
* Streamlit
* Scikit-learn
* Pandas, NumPy
* Plotly

---

## 👨‍💻 Author

Your Name

Roshan Poudel

## 📌 Note

This project was developed as part of an academic assignment.
