import torch
import torch.nn as nn
# CLAUDE start
from forecast.model.encoder_decoder import Encoder, scale_window, unscale_output
# CLAUDE end
from output.forecasts.shared.data import CYCLICAL_FEATURES

# EmbedDecoder
class EmbedDecoder(nn.Module):
    def __init__(
        self, num_regressors, hidden_size, rnn_layers, enc_size, emb_size
    ):
        super().__init__()
        self.num_regressors = num_regressors
        self.hidden_size = hidden_size
        # self.static_feat_len = static_feat_len
        self.enc_size = enc_size
        # self.dropout = dropout
        self.rnn_layers = rnn_layers

        self.rnn_layer = nn.GRU(
            num_layers=rnn_layers,
            input_size=num_regressors + 1,
            hidden_size=hidden_size,
            batch_first=True,
            # dropout=dropout,
            dtype=torch.float64,
        )
        self.emb_layer = nn.Linear(enc_size, emb_size, bias=False, dtype=torch.float64)
        self.relu = nn.ReLU()
        self.out_layer = nn.Linear(
            hidden_size + emb_size, 1, bias=False, dtype=torch.float64
        )
        nn.init.constant_(self.emb_layer.weight, 0)
        print("EmbedDecoder initialized")

    def forward(self, y, prev_hidden, static):
        # decoder uses future regressors and hidden states
        output, hidden = self.rnn_layer(y, prev_hidden)
        # from one-hot encoded power plants, generate embeddings
        emb = self.emb_layer(static)
        output = torch.cat((output, emb.unsqueeze(1)), axis=-1)
        output = self.out_layer(output)

        return output, hidden


class EncoderEmbedDecoder(nn.Module):
    """For this EncoderDecoder, the embeddings are added after the Decoder step"""

    def __init__(self, cfg):
        super().__init__()

        self.seed = cfg.seed
        self.cfg = cfg
        torch.manual_seed(self.seed)

        for key, val in vars(self.cfg).items():
            setattr(self, key, val)

        time_feat = getattr(cfg, "time_features",[])
        regr_feat = getattr(cfg, "regr_features",[])
        peak_pred =  1 if getattr(cfg, "transform") == "peak" else 0

        time_feat_len = [2 if x in CYCLICAL_FEATURES else 1 for x in time_feat]    
        future_cov = sum(time_feat_len) + len(regr_feat)
        past_cov = 1 + peak_pred + future_cov
        enc_size = len(self.cfg.units)
  

        self.encoder = Encoder(
            rnn_layers=self.rnn_layers,
            input_feature_len=past_cov,
            sequence_len=self.in_seq_len,
            hidden_size=self.hidden_size,
            # rnn_dropout=self.enc_dropout,
        )

        self.decoder_cell = EmbedDecoder(
            num_regressors=future_cov,
            hidden_size=self.hidden_size,
            # dropout=cfg.dec_dropout,
            rnn_layers=self.rnn_layers,
            enc_size=enc_size,
            emb_size=self.emb_size,
        )

    def forward(self, x):
        enc_inp, dec_inp, static = x
        # if scaling by window, scales and returns stats: = (mean, std)
        if getattr(self, "transform", False) == "window_scaling":
            enc_inp, stats = scale_window(enc_inp)
        enc_output, enc_hidden = self.encoder(enc_inp)
        # hidden state dim: rnn_layers x batchsize x hidden size
        prev_hidden = enc_hidden
        # uncomment to null the encoder hidden state for testing
        # prev_hidden = torch.zeros(self.rnn_layers, enc_input.size(0), self.hidden_size).float()

        # y_prev = enc_inp[:, -1:, :self.out_feat_len]
        y_prev = enc_inp[:, -1:, : 1]

        # output dim: batchsize x out_seq_len x forecast features
        # dec_output = torch.zeros(enc_inp.size(0), self.out_seq_len, self.out_feat_len).double()
        dec_output = torch.zeros(
            enc_inp.size(0), self.out_seq_len, 1
        ).double()
        dec_output = dec_output.to(dec_inp.device)

        # autoregressive prediction loop of decoder
        for i in range(self.out_seq_len):
            step_decoder_input = torch.cat((y_prev, dec_inp[:, [i]]), axis=2)
            rnn_output, prev_hidden = self.decoder_cell(
                step_decoder_input, prev_hidden, static
            )
            if getattr(self, "transform", False) == "peak": 
                y_prev = torch.sigmoid(rnn_output)
            else:
                y_prev = rnn_output
            dec_output[:, i] = rnn_output.squeeze(1)

        if getattr(self, "transform", False) == "window_scaling":        
            return unscale_output(dec_output, stats)

        return dec_output

    def to_device(self, device):
        """move layers of all blocks (encoder, decoder) to device"""
        for block in self.children():
            for layer in block.children():
                try:
                    layer = layer.to(device)
                except:
                    print(
                        f"{type(block).__name__} {type(layer).__name__} could not be moved to {device}."
                    )
        return self

    def reset_weights(self):
        """reset layers of all blocks (encoder, decoder)"""
        for block in self.children():
            for layer in block.children():
                if hasattr(layer, "reset_parameters"):
                    layer.reset_parameters()
                else:
                    print(
                        f"{type(block).__name__} {type(layer).__name__} has no parameters."
                    )
