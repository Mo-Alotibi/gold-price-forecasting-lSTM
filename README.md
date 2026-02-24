# 📈 Gold Price Forecasting System — LSTM Neural Network

A high-accuracy Deep Learning pipeline designed to predict Gold prices. This project demonstrates advanced skills in **Time-Series Analysis**, **Feature Engineering**, and **Model Optimization**.



## 🚀 Performance Summary
The model consistently delivers strong predictive power, effectively capturing market trends despite the high volatility of financial assets.

### 🏆 Benchmark Metrics (Stable Results):
- **R² Score:** ~0.65 - 0.74 (Achieved a peak of **0.7434**)
- **Mean Absolute Error (MAE):** ~$143.00 - $166.00
- **Root Mean Squared Error (RMSE):** ~$167.00 - $187.00

> **Note on Reproducibility:** Due to the stochastic nature of LSTM initialization and Dropout layers, results may vary slightly between training sessions. This is expected behavior in Deep Learning models.

## 🛠️ Technical Highlights
- **Exploratory Data Analysis (EDA):** Built-in visualization for asset correlations and market trends.
- **Outlier Management:** Implemented **IQR Capping (Winsorization)** to filter market noise and extreme spikes.
- **Multivariate Input:** Correlated Gold prices with the **USD Index** and **Silver** for enhanced context.
- **Neural Architecture:** Dual-layer Stacked LSTM with Dropout to mitigate overfitting and improve generalization.



## 📂 Repository Structure
- `main.py`: The complete pipeline (EDA, Training, Evaluation).
- `gold_model_v1.keras`: The trained model weights.
- `scaler_x.pkl` & `scaler_y.pkl`: Preprocessing scalers.
- `requirements.txt`: Necessary libraries to run the project.

## ⚙️ Setup & Usage
1. **Clone the repo:**
   ```bash
   git clone [https://github.com/YourUsername/Gold-Prediction-LSTM.git](https://github.com/YourUsername/Gold-Prediction-LSTM.git)