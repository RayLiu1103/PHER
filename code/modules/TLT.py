import torch
import torch.nn as nn
import torch.optim as optim

class TokenLevelTransformer(nn.Module):
    def __init__(self, fe, args, d_model=128, num_heads=4, num_layers=2, dim_feedforward=256, dropout=0.1):
        super(TokenLevelTransformer, self).__init__()
        self.gpu = args.gpu
        self.vocab_size = fe.vocab_size + 1
        self.embedding = nn.Embedding(self.vocab_size, d_model)
        self.positional_encoding = nn.Parameter(torch.Tensor(1, fe.ds_size, d_model))
        nn.init.xavier_uniform_(self.positional_encoding)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, num_heads, dim_feedforward, dropout),
            num_layers
        )

        self.decoder_layer = nn.TransformerDecoderLayer(d_model, num_heads, dim_feedforward, dropout)
        self.decoder = nn.TransformerDecoder(self.decoder_layer, num_layers)

        # self.fc_out = nn.Sequential(
        #         nn.Linear(d_model, self.vocab_size*8),
        #         nn.ReLU(),
        #         nn.Linear(self.vocab_size*8, self.vocab_size))
        self.fc_out = nn.Linear(d_model, self.vocab_size)

    def forward(self, src):

        src = self.embedding(src) + self.positional_encoding[:, :src.shape[1], :] # batch size, max length -> batch size, max length, embedding size

        encoder_output = self.encoder(src.permute(1, 0, 2))  # (seq_len, batch, d_model)

        seq_len = src.shape[1]
        tgt_mask = torch.zeros((seq_len, seq_len), device=src.device)     # max length, max length

        decoder_output = self.decoder(
            encoder_output, encoder_output, tgt_mask=tgt_mask
        )

        output = self.fc_out(decoder_output.permute(1, 0, 2))  # (batch, seq_len, vocab_size)
        return encoder_output.permute(1,0,2), output

    def infer(self, tgt):

        seq_len = tgt.shape[1]
        tgt_mask = torch.zeros((seq_len, seq_len), device=tgt.device)
        decoder_input = tgt.permute(1,0,2)
        decoder_output = self.decoder(decoder_input, decoder_input, tgt_mask=tgt_mask)
        output = self.fc_out(decoder_output.permute(1, 0, 2))  # (batch, seq_len, vocab_size)
        return output

    def generate_feat_emb(self, src):
        src = self.embedding(src) + self.positional_encoding[:, :src.shape[1], :]

        encoder_output = self.encoder(src.permute(1, 0, 2))  # (seq_len, batch, d_model)

        return encoder_output.permute(1, 0, 2)