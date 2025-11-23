import torch as t
from torch import nn
import pandas as pd
import math

#implementing LSTM with long-term data handling feature, for Stock Predicting RNN

class ForgetGate(nn.Module):
    def __init__(self, input_size, hidden_size, dropout):
        super().__init__()

        self.weight_func = nn.Linear(input_size, hidden_size)

        self.U_func = nn.Linear(hidden_size, hidden_size, bias=False)

        self.sigmoid = nn.Sigmoid()

        self.dropout = nn.Dropout(dropout)


    def forward(self, x_t, h_t):
        x = self.weight_func(x_t)
        x = x + self.U_func(h_t)
        x = self.sigmoid(x)
        x = self.dropout(x)
        return x

class InputGate(nn.Module):
    def __init__(self, input_size, hidden_size, dropout):
        super().__init__()
        self.input_weight_func = nn.Linear(input_size, hidden_size)
        self.input_U_func = nn.Linear(hidden_size, hidden_size, bias=False)
        self.input_sigmoid = nn.Sigmoid()

        self.cand_weight_func = nn.Linear(input_size, hidden_size)
        self.cand_U_func = nn.Linear(hidden_size, hidden_size, bias=False)
        self.cand_tanh = nn.Tanh()

        self.dropout = nn.Dropout(dropout)
    def forward(self, x_t, h_t):
        i = self.input_weight_func(x_t)
        i = i + self.input_U_func(h_t)
        i = self.input_sigmoid(i)

        c = self.cand_weight_func(x_t)
        c = c + self.cand_U_func(h_t)
        c = self.cand_tanh(c)

        return i, c

class CellStateUpdate(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, f_t, i_t, c_tilde, c_prev):
        c_t = f_t * c_prev + i_t * c_tilde
        return c_t

class OutputGate(nn.Module):
    def __init__(self, input_size, hidden_size, dropout):
        super().__init__()

        self.weight_func = nn.Linear(input_size, hidden_size)
        self.U_func = nn.Linear(hidden_size, hidden_size, bias=False)

        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_t, h_t):

        x = self.weight_func(x_t)
        x = x + self.U_func(h_t)

        x = self.sigmoid(x)
        x = self.dropout(x)
        return x

class Cell(nn.Module):
    def __init__(self, input_size, hidden_size, dropout):
        super().__init__()

        self.forget_gate = ForgetGate(input_size, hidden_size, dropout)
        self.input_gate = InputGate(input_size, hidden_size, dropout)
        self.output_gate = OutputGate(input_size, hidden_size, dropout)
        self.cell_state = CellStateUpdate()

    def forward(self, x_t, h_prev, c_prev):
        f_t = self.forget_gate(x_t, h_prev)
        i_t, c_tilde = self.input_gate(x_t, h_prev)
        c_t = self.cell_state(f_t, i_t, c_tilde, c_prev=c_prev)
        output = self.output_gate(x_t, h_prev)
        hidden = output * t.tanh(c_t)
        return hidden, c_t

class LSTMlayer(nn.Module):
    def __init__(self, input_size, hidden_size, dropout):
        super().__init__()
        self.hidden_size = hidden_size
        self.lstm = Cell(input_size, hidden_size, dropout)

    def forward(self, x, h_0=None, c_0=None):
        batch_size = x.shape[0]
        seq_len = x.shape[1]

        if h_0 is None:
            h_t = t.zeros(batch_size, self.hidden_size, device=x.device)
        else:
            h_t = h_0
        if c_0 is None:
            c_t = t.zeros(batch_size, self.hidden_size, device=x.device)
        else:
            c_t = c_0

        seq_outputs = []

        for step in range(seq_len):
            x_t = x[:, step, :]
            h_t, c_t = self.lstm(x_t, h_t, c_t)
            seq_outputs.append(h_t.unsqueeze(1))

        outputs = t.cat(seq_outputs, 1)

        return outputs, (h_t, c_t)


class MLayerLSTM(nn.Module):
    def __init__(self,input_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        layers = []
        layers.append(LSTMlayer(input_size, hidden_size, dropout))

        for _ in range(1, num_layers):
            layers.append(LSTMlayer(hidden_size, hidden_size, dropout))

        self.lstm = nn.ModuleList(layers)

    def forward(self, x, h_0=None, c_0=None):
        batch_size = x.size(0)
        seq_len = x.size(1)

        if h_0 is None:
            h_0 = t.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device)
        if c_0 is None:
            c_0 = t.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device)

        h_out = []
        c_out = []
        layer_input = x

        for layer_ind, lstm_layer in enumerate(self.lstm):

            h_prev = h_0[layer_ind]
            c_prev = c_0[layer_ind]
            layer_output, (h_t, c_t) = lstm_layer(layer_input, h_prev, c_prev)
            h_out.append(h_t.unsqueeze(0))
            c_out.append(c_t.unsqueeze(0))
            layer_input = layer_output

        h_n = t.cat(h_out, dim=0)
        c_n = t.cat(c_out, dim=0)

        return layer_input, (h_n, c_n)

class Prediction(nn.Module):
    def __init__(self, hidden_size, output_size):
        super().__init__()
        self.pred = nn.Linear(hidden_size, output_size)

    def forward(self, h_l):
        return self.pred(h_l)

