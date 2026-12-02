import math
import torch
import torch.nn as nn


class PositionalEmbedding(nn.Module):

    def __init__(self, vocab_size, d_model, max_len=256):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.position_embedding = nn.Embedding(max_len, d_model)
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=d_model ** -0.5)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.token_embedding.weight[0].zero_()
        self.scale = math.sqrt(d_model)

    def forward(self, x):
        batch_size, seq_len = x.shape
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, seq_len)
        token_emb = self.token_embedding(x) * self.scale
        position_emb = self.position_embedding(positions)
        return token_emb + position_emb
