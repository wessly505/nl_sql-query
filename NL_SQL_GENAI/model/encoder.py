import torch.nn as nn

from .attention import FeedForward, MultiHeadAttention


class EncoderLayer(nn.Module):

    def __init__(self, d_model, num_heads, hidden_dim, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.feed_forward = FeedForward(d_model, hidden_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        normed = self.norm1(x)
        x = x + self.dropout(self.attention(normed, normed, normed, mask))
        x = x + self.dropout(self.feed_forward(self.norm2(x)))
        return x


class Encoder(nn.Module):

    def __init__(self, num_layers, d_model, num_heads, hidden_dim, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, hidden_dim, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.final_norm(x)
