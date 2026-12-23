
# Sales Demand Forecasting

A Machine Learning project that predicts daily store sales using a Random Forest Regressor.

## Features

- Daily sales prediction for selected stores.
- Six user inputs for sales prediction.
- Automatic retrieval of store information.
- Date-based feature engineering.
- Prediction results with input details.
- Prediction history and CSV report download.

## Technologies Used

- Python
- Pandas & NumPy
- Scikit-learn
- Random Forest Regressor
- Streamlit
- Joblib

## Project Structure

```text
Sales-Demand-Forecasting/
│
├── app.py
├── train.csv
├── test.csv
├── store.csv
├── requirements.txt
├── .gitignore
│
└── model/
    ├── random_forest.pkl
    └── preprocessor.pkl
```

## How to Run Locally

1. Clone the repository:

```bash
git clone https://github.com/Nitya-Sharma-Coder/Sales-Demand-Forecasting.git
```

2. Navigate to the project folder:

```bash
cd Sales-Demand-Forecasting
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

## Machine Learning Model

**Algorithm:** Random Forest Regressor

The model predicts estimated daily sales based on store details, date, promotion and holiday information.

## Output

The application displays predicted daily sales and provides a downloadable CSV report of prediction history.

## Author

Nitya Sharma
