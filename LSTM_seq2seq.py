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
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_encoder,
            batch_first=True,
            dropout=dropout,
            bidirectional=False
        )

        self.tgt_embedding = nn.Embedding(
            num_embeddings=vocab.total_tgt_tokens,
            embedding_dim=d_model,
            padding_idx=vocab.pad_idx
        )

        self.decoder = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_decoder,
            batch_first=True,
            dropout=dropout,
            bidirectional=False
        )

        self.output_head = nn.Linear(
            in_features=d_model,
            out_features=vocab.total_tgt_tokens
        )
        self.loss = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.train()
        embedded_x = self.src_embedding(x)
        _, (enc_h, enc_c) = self.encoder(embedded_x)

        embedded_y = self.tgt_embedding(y[:, :-1])
        dec_out, _ = self.decoder(embedded_y, (enc_h, enc_c))
        logits = self.output_head(dec_out)

        loss = self.loss(logits.reshape(-1, self.vocab.total_tgt_tokens), y[:, 1:].reshape(-1, ))

        return loss

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        embedded_x = self.src_embedding(x)
        bs, _, _ = embedded_x.shape
        _, (dec_h, dec_c) = self.encoder(embedded_x)

        y_ith = torch.zeros((bs, 1)).fill_(self.vocab.bos_idx).long().to(x.device)
        outputs = []
        max_len = 50
        for _ in range(max_len):
            embedded_y = self.tgt_embedding(y_ith)
            dec_out, (dec_h, dec_c) = self.decoder(embedded_y, (dec_h, dec_c))
            logit = self.output_head(dec_out.squeeze(1))

            y_ith = logit.argmax(dim=-1, keepdim=True).long()
            mark_eos = (y_ith.squeeze(-1) == self.vocab.eos_idx)

            if all(mark_eos.tolist()):
                break

            outputs.append(y_ith)

        if len(outputs) == 0:
            return torch.zeros((bs, 1)).fill_(self.vocab.eos_idx).long().to(x.device)

        outputs = torch.cat(outputs, dim=-1)

        return outputs

