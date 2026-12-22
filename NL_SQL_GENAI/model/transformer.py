import torch
import torch.nn as nn

from .decoder import Decoder
from .embeddings import PositionalEmbedding
from .encoder import Encoder


class Transformer(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model=128,
        num_heads=4,
        num_layers=3,
        hidden_dim=384,
        max_len=256,
        dropout=0.1,
        tie_weights=True,
    ):
        super().__init__()
        self.embedding = PositionalEmbedding(vocab_size, d_model, max_len)
        self.emb_dropout = nn.Dropout(dropout)
        self.encoder = Encoder(num_layers, d_model, num_heads, hidden_dim, dropout=dropout)
        self.decoder = Decoder(num_layers, d_model, num_heads, hidden_dim, dropout=dropout)
        self.fc_out = nn.Linear(d_model, vocab_size)
        if tie_weights:
            self.fc_out.weight = self.embedding.token_embedding.weight
        self.max_len = max_len

    def _causal_target_mask(self, target):
        target_padding_mask = (target != 0).unsqueeze(1).unsqueeze(2)
        target_len = target.size(1)
        causal_mask = torch.tril(
            torch.ones(target_len, target_len, device=target.device)
        ).bool().unsqueeze(0).unsqueeze(0)
        return target_padding_mask & causal_mask

    def forward(self, source, target):
        source_mask = (source != 0).unsqueeze(1).unsqueeze(2)
        target_mask = self._causal_target_mask(target)

        source_emb = self.emb_dropout(self.embedding(source))
        target_emb = self.emb_dropout(self.embedding(target))

        encoder_output = self.encoder(source_emb, source_mask)
        decoder_output = self.decoder(target_emb, encoder_output, target_mask, source_mask)
        return self.fc_out(decoder_output)

    @staticmethod
    def _apply_decoding_constraints(
        logits,
        seq,
        repetition_penalty=1.1,
        no_repeat_ngram_size=3,
        blocked_token_ids=None,
    ):
        """Apply repetition penalty, n-gram blocking, and schema placeholder constraints."""
        adjusted = logits.clone()
        if blocked_token_ids:
            for tid in blocked_token_ids:
                if 0 <= tid < adjusted.size(-1):
                    adjusted[0, tid] = float("-inf")

        if repetition_penalty and repetition_penalty != 1.0:
            for tid in set(seq[1:]):
                if adjusted[0, tid] > 0:
                    adjusted[0, tid] = adjusted[0, tid] / repetition_penalty
                else:
                    adjusted[0, tid] = adjusted[0, tid] * repetition_penalty

        if no_repeat_ngram_size and no_repeat_ngram_size >= 2 and len(seq) >= no_repeat_ngram_size:
            prefix = tuple(seq[-(no_repeat_ngram_size - 1):])
            for i in range(len(seq) - no_repeat_ngram_size + 1):
                if tuple(seq[i : i + no_repeat_ngram_size - 1]) == prefix:
                    banned = seq[i + no_repeat_ngram_size - 1]
                    adjusted[0, banned] = float("-inf")
        return adjusted

    @torch.no_grad()
    def generate(
        self,
        source,
        sos_id=2,
        eos_id=3,
        max_len=160,
        beam_size=3,
        repetition_penalty=1.08,
        no_repeat_ngram_size=4,
        blocked_token_ids=None,
    ):
        self.eval()
        source = source[:, : self.max_len]
        source_mask = (source != 0).unsqueeze(1).unsqueeze(2)
        encoder_output = self.encoder(self.embedding(source), source_mask)

        if beam_size <= 1:
            return self._greedy_decode(
                encoder_output,
                source_mask,
                sos_id,
                eos_id,
                max_len,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                blocked_token_ids=blocked_token_ids,
            )
        return self._beam_decode(
            encoder_output,
            source_mask,
            sos_id,
            eos_id,
            max_len,
            beam_size,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            blocked_token_ids=blocked_token_ids,
        )

    def _greedy_decode(
        self,
        encoder_output,
        source_mask,
        sos_id,
        eos_id,
        max_len,
        repetition_penalty=1.08,
        no_repeat_ngram_size=4,
        blocked_token_ids=None,
    ):
        generated = torch.tensor([[sos_id]], device=encoder_output.device)
        for _ in range(max_len):
            if generated.size(1) >= self.max_len:
                break
            target_mask = self._causal_target_mask(generated)
            decoder_output = self.decoder(
                self.embedding(generated),
                encoder_output,
                target_mask,
                source_mask,
            )
            logits = self._apply_decoding_constraints(
                self.fc_out(decoder_output[:, -1, :]),
                generated[0].tolist(),
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                blocked_token_ids=blocked_token_ids,
            )
            next_token = logits.argmax(dim=-1).unsqueeze(1)
            generated = torch.cat([generated, next_token], dim=1)
            if next_token.item() == eos_id:
                break
        return generated.squeeze(0)

    def _beam_decode(
        self,
        encoder_output,
        source_mask,
        sos_id,
        eos_id,
        max_len,
        beam_size,
        repetition_penalty=1.08,
        no_repeat_ngram_size=4,
        blocked_token_ids=None,
    ):
        device = encoder_output.device
        beams = [([sos_id], 0.0, False)]
        length_penalty = 0.6

        for _ in range(max_len):
            if all(done for _, _, done in beams):
                break

            candidates = []
            for seq, score, done in beams:
                if done or len(seq) >= self.max_len:
                    candidates.append((seq, score, True))
                    continue

                generated = torch.tensor([seq], device=device)
                target_mask = self._causal_target_mask(generated)
                decoder_output = self.decoder(
                    self.embedding(generated),
                    encoder_output,
                    target_mask,
                    source_mask,
                )
                logits = self._apply_decoding_constraints(
                    self.fc_out(decoder_output[:, -1, :]),
                    seq,
                    repetition_penalty=repetition_penalty,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    blocked_token_ids=blocked_token_ids,
                )
                log_probs = torch.log_softmax(logits, dim=-1)
                top_probs, top_ids = torch.topk(log_probs, k=beam_size, dim=-1)

                for prob, token_id in zip(top_probs[0].tolist(), top_ids[0].tolist()):
                    new_seq = seq + [token_id]
                    candidates.append((new_seq, score + prob, token_id == eos_id))

            candidates.sort(
                key=lambda item: item[1] / ((len(item[0]) ** length_penalty)),
                reverse=True,
            )
            beams = candidates[:beam_size]

        best_seq = beams[0][0]
        return torch.tensor(best_seq, device=device)
