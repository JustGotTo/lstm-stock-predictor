import torch as t
import pandas as pd
import math
import joblib

from Training import StockPredictor

scaler = joblib.load("scaler.pkl")

input_size = 6
hidden_size = 64
num_layers = 5
dropout = 0.2
output_size = 1

model = StockPredictor(input_size, hidden_size, num_layers, dropout, output_size)
model.load_state_dict(t.load("stock_lstm.pth", map_location="cpu"))
model.eval()

data = pd.read_csv(r"C:\Users\Vova\Downloads\MSFT.csv")
data.pop("Date")

last50 = data.tail(50).values

scaled = scaler.transform(last50)
x = t.tensor(scaled, dtype=t.float32).unsqueeze(0)

with t.no_grad():
    scaled_pred = model(x).item()

dummy = last50[-1].copy()
dummy[3] = scaled_pred

dummy_unscaled = scaler.inverse_transform([dummy])[0]
pred_price = dummy_unscaled[3]

print("Predicted next-day Close:", pred_price)

