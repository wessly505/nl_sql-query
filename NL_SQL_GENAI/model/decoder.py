import torch.nn as nn

from .attention import FeedForward, MultiHeadAttention


class DecoderLayer(nn.Module):

    def __init__(self, d_model, num_heads, hidden_dim, dropout=0.1):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.feed_forward = FeedForward(d_model, hidden_dim, dropout=dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, encoder_output, target_mask, source_mask):
        norm1 = self.norm1(x)
        x = x + self.dropout(self.self_attention(norm1, norm1, norm1, target_mask))

        norm2 = self.norm2(x)
        x = x + self.dropout(
            self.cross_attention(norm2, encoder_output, encoder_output, source_mask)
        )

        x = x + self.dropout(self.feed_forward(self.norm3(x)))
        return x


class Decoder(nn.Module):

    def __init__(self, num_layers, d_model, num_heads, hidden_dim, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, hidden_dim, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x, encoder_output, target_mask, source_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, target_mask, source_mask)
        return self.final_norm(x)
