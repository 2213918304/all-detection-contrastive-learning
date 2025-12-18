"""
时序建模模块：LSTM 与 Transformer 两种实现
"""

import math
import torch
import torch.nn as nn


class TemporalLSTM(nn.Module):
    """基于 LSTM 的时序建模"""

    def __init__(self, input_dim=512, hidden_dim=256, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        seq_output, (h_n, _) = self.lstm(x)
        output = self.dropout(h_n[-1])
        return output, seq_output


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TemporalTransformer(nn.Module):
    """基于 Transformer 的时序建模"""

    def __init__(self, d_model=512, nhead=8, num_layers=4, dropout=0.1):
        super().__init__()
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, T, _ = x.shape
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.pos_encoder(x)
        if mask is not None:
            cls_mask = torch.ones(B, 1, dtype=torch.bool, device=mask.device)
            mask = torch.cat([cls_mask, mask], dim=1)
            mask = ~mask
        seq_output = self.transformer(x, src_key_padding_mask=mask)
        output = self.dropout(seq_output[:, 0])
        return output, seq_output


if __name__ == "__main__":
    inp = torch.randn(2, 16, 512)
    mask = torch.ones(2, 16, dtype=torch.bool)

    lstm = TemporalLSTM()
    o, s = lstm(inp, mask)
    print("LSTM output", o.shape, s.shape)

    trans = TemporalTransformer()
    o, s = trans(inp, mask)
    print("Transformer output", o.shape, s.shape)
