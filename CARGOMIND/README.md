# 🚛 CARGOMIND – Intelligent Freight Forecasting System

**Tagline:** Smarter Logistics, Intelligent Predictions

A complete college mini-project that predicts freight demand using **Random Forest Regression** on synthetic transportation data, presented through a professional Streamlit dashboard with an OpenAI-powered logistics assistant.

---

## 📌 Project Objective

Build an intelligent freight forecasting application that predicts freight demand using historical (synthetic) transportation data and machine learning.

---

## 🛠️ Technologies Used

| Technology       | Purpose                          |
|------------------|----------------------------------|
| Python           | Core language                    |
| Pandas / NumPy   | Data handling                    |
| Scikit-learn     | Random Forest Regression         |
| Streamlit        | Interactive web dashboard        |
| Plotly           | Interactive visualizations       |
| Joblib           | Model serialization              |
| NVIDIA NIM API   | AI logistics assistant           |

---

## 📁 Project Structure

```
CARGOMIND/
├── app.py                 # Main Streamlit application
├── model.py               # Training + prediction logic
├── dataset.py             # Synthetic data generator
├── ai_assistant.py        # OpenAI chatbot integration
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── freight_data.csv       # Generated on first run
└── models/                # Saved model + metrics
```

---

## 🚀 Installation & Setup

### 1. Clone / Download the project

```bash
cd CARGOMIND
```

### 2. Create virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure NVIDIA NIM (optional but recommended)

```bash
cp .env.example .env
```

Open `.env` and add your key:

```
NVIDIA_API_KEY=nvapi-your-key-here
```

> The forecasting engine works **without** NVIDIA NIM. Only the AI chatbot/explanations require the key.

### 5. Run the application

```bash
streamlit run app.py
```

The app will:
1. Automatically generate a synthetic dataset (1500 records) if missing
2. Train the Random Forest model on first launch
3. Open the dashboard in your browser

---

## 🖥️ Dashboard Modules

| Module              | Description                                      |
|---------------------|--------------------------------------------------|
| Home Dashboard      | KPIs, demand distribution, top routes            |
| Freight Prediction  | Interactive form + Random Forest prediction      |
| Dataset Explorer    | Searchable table + statistical summary           |
| Analytics           | Destination, distance, weight, weather analysis  |
| Model Performance   | MAE, MSE, R² + Actual vs Predicted chart         |
| CARGOMIND AI        | NVIDIA NIM-powered logistics chatbot              |

---

## 📊 Dataset (Synthetic)

- **1,500 shipment records**
- Features: Origin, Destination, Distance, Weight, Fuel Price, Weather, Traffic
- Target: Freight Demand
- Clearly labeled as **synthetic / educational data**

---

## 🧠 Machine Learning

- **Algorithm:** Random Forest Regressor
- **Train/Test Split:** 80 / 20
- **Metrics:** MAE, MSE, RMSE, R²
- Model is saved with Joblib and reused on subsequent runs

---

## 🔑 Important Notes

- Random Forest performs the **actual** freight demand prediction.
- NVIDIA NIM is used only for explanations and the chatbot.
- No prediction results are hardcoded.
- Core forecasting requires **no paid API**.
- API keys are loaded from environment variables only.

---

## 🧪 Demonstration Steps

1. Launch with `streamlit run app.py`
2. Explore the **Home Dashboard** KPIs and charts
3. Go to **Freight Prediction** → fill the form → click Predict
4. View the AI explanation of the result
5. Browse **Dataset Explorer** and apply filters
6. Check interactive charts under **Analytics**
7. Review model metrics on **Model Performance**
8. Chat with **CARGOMIND AI** about logistics topics

---

## 👨‍💻 Author

College Mini-Project – CARGOMIND  
Intelligent Freight Forecasting System Using Machine Learning

---

## 📄 License

This project is intended for educational / academic use.
