import torch as t
from torch import nn
import pandas as pd
import math

from sklearn.preprocessing import MinMaxScaler

import LSTM

data = pd.read_csv(r"C:\Users\Vova\Downloads\MSFT.csv")
data.pop("Date")


class StockPredictor(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout, output_size):
        super().__init__()
        self.lstm_model = LSTM.MLayerLSTM(input_size, hidden_size, num_layers, dropout)
        self.head = LSTM.Prediction(hidden_size, output_size)
    def forward(self, x):
        out, (h_n, c_n) = self.lstm_model(x)

        h_last = out[:, -1, :]
        pred = self.head(h_last)
        return pred

input_size = 6
hidden_size = 64
num_layers = 5
dropout = 0.2
output_size = 1
model = StockPredictor(input_size, hidden_size, num_layers, dropout, output_size)
device = "cuda" if t.cuda.is_available() else "cpu"
model = model.to(device)

vals = data.values

scaler = MinMaxScaler()
scaled = scaler.fit_transform(vals)
scaled = t.tensor(scaled, dtype=t.float32)

def make_sequences(data, seq_len):
    xs, ys = [], []
    for i in range(len(data) - seq_len):
        xs.append(data[i:i+seq_len])
        ys.append(data[i+seq_len][3])
    return t.stack(xs), t.stack(ys)

from torch.utils.data import Dataset, DataLoader

seq_len = 50
X, y = make_sequences(scaled, seq_len)

class StockDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
if __name__ == "__main__":
    dataset = StockDataset(X, y)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    criterion = nn.MSELoss()
    optimizer = t.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 20

    for epoch in range(epochs):
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            pred = model(batch_x)
            batch_y = batch_y.unsqueeze(1)
            loss = criterion(pred, batch_y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


        print(f"Epoch {epoch+1}, Loss = {loss.item():.4f}")

    model.eval()
    t.save(model.state_dict(), "stock_lstm.pth")
    print("Model saved to stock_lstm.pth")
    import joblib
    joblib.dump(scaler, "scaler.pkl")