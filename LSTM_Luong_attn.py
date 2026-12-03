import torch
import torch.nn as nn

from vocab import Vocab

class Seq2seqLSTM(nn.Module):
    def __init__(self,
                 d_model: int,
                 n_encoder: int,
                 n_decoder: int,
                 dropout: float,
                 vocab: Vocab
    ):
        super().__init__()

        self.vocab = vocab
        self.d_model = d_model
        self.n_encoder = n_encoder
        self.n_decoder = n_decoder

        self.src_embedding = nn.Embedding(
            num_embeddings=vocab.total_src_tokens,
            embedding_dim=d_model,
            padding_idx=vocab.pad_idx
        )

        self.encoder = nn.LSTM(
            input_size = d_model,
            hidden_size=d_model,
            num_layers=n_encoder,
            batch_first=True,
            dropout=dropout,
            bidirectional=True
        )

        self.tgt_embedding = nn.Embedding(
            num_embeddings=vocab.total_tgt_tokens,
            embedding_dim=2*d_model,
            padding_idx=vocab.pad_idx
        )

        self.attn_w = nn.Linear(
            in_features=2*d_model,
            out_features=2*d_model,
            bias=False
        )

        self.concat_linear = nn.Linear(
            in_features=4*d_model,
            out_features=2*d_model
        )

        self.decoder = nn.LSTM(
            input_size=2*d_model,
            hidden_size=2*d_model,
            num_layers=n_decoder,
            batch_first=True,
            dropout=dropout,
            bidirectional=False
        )

        self.output_head = nn.Linear(
            in_features=2*d_model,
            out_features=vocab.total_tgt_tokens
        )
        self.loss = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    def aligning(self, dec_out: torch.Tensor, enc_outputs: torch.Tensor) -> torch.Tensor:
        score = torch.bmm(self.attn_w(dec_out), enc_outputs.transpose(1, 2))
        attn_weights = nn.functional.softmax(score, dim=-1)
        context = torch.bmm(attn_weights, enc_outputs)
        concat_input = torch.cat([context, dec_out], dim=-1)
        attn_hidden = torch.tanh(self.concat_linear(concat_input))

        return attn_hidden

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.train()
        embedded_x = self.src_embedding(x)
        bs, _, dim = embedded_x.shape

        enc_outputs, _ = self.encoder(embedded_x)

        _, tgt_len = y.shape
        dec_h = torch.zeros((self.n_decoder, bs, 2*dim)).to(x.device)
        dec_c = torch.zeros((self.n_decoder, bs, 2*dim)).to(x.device)

        logits = []
        for ith in range(tgt_len - 1):
            y_ith = y[:, ith].unsqueeze(-1)
            embedded_y = self.tgt_embedding(y_ith)
            dec_out, (dec_h, dec_c) = self.decoder(embedded_y, (dec_h, dec_c))
            attn_hidden = self.aligning(dec_out, enc_outputs)
            logit = self.output_head(attn_hidden.squeeze(1))
            logits.append(logit.unsqueeze(1))

        logits = torch.cat(logits, dim=1)
        loss = self.loss(logits.reshape(-1, self.vocab.total_tgt_tokens), y[:, 1:].reshape(-1, ))

        return loss

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        embedded_x = self.src_embedding(x)
        bs, _, dim = embedded_x.shape

        enc_outputs, _ = self.encoder(embedded_x)
        dec_h = torch.zeros((self.n_decoder, bs, 2*dim)).to(x.device)
        dec_c = torch.zeros((self.n_decoder, bs, 2*dim)).to(x.device)

        y_ith = torch.zeros((bs, 1)).fill_(self.vocab.bos_idx).long().to(x.device)
        outputs = []
        max_len = 50
        for _ in range(max_len):
            embedded_y = self.tgt_embedding(y_ith)
            dec_out, (dec_h, dec_c) = self.decoder(embedded_y, (dec_h, dec_c))
            attn_hidden = self.aligning(dec_out, enc_outputs)
            logit = self.output_head(attn_hidden.squeeze(1))

            y_ith = logit.argmax(dim=-1, keepdim=True).long()
            mark_eos = (y_ith.squeeze(-1) == self.vocab.eos_idx)

            if all(mark_eos.tolist()):
                break

            outputs.append(y_ith)

        if len(outputs) == 0:
            return torch.zeros((bs, 1)).fill_(self.vocab.eos_idx).long().to(x.device)

        outputs = torch.cat(outputs, dim=-1)

        return outputs

