import torch
import torch.nn as nn
# CLAUDE start
from forecast.model.encoder_decoder import Decoder, scale_window, unscale_output
# CLAUDE end
from output.forecasts.shared.data import CYCLICAL_FEATURES

# EmbedEncoder
class EmbedEncoder(nn.Module):
    def __init__(
        self,
        rnn_layers,
        input_feature_len,
        sequence_len,
        hidden_size,
        enc_size,
        emb_size,
    ):
        super().__init__()
        self.sequence_len = sequence_len
        self.hidden_size = hidden_size
        self.input_feature_len = input_feature_len
        self.rnn_layers = rnn_layers
        self.enc_size = enc_size
        self.emb_size = emb_size

        self.rnn_layer = nn.GRU(
            num_layers=rnn_layers,
            input_size=input_feature_len,
            hidden_size=hidden_size,
            batch_first=True,
            # dropout=rnn_dropout,
            dtype=torch.float64,
        )
        self.emb_layer = nn.Linear(enc_size, emb_size, bias=False, dtype=torch.float64)
        nn.init.constant_(self.emb_layer.weight, 0)
        print("EmbedEncoder initialized")

    def forward(self, input_seq, static):
        h0 = torch.zeros(
            self.rnn_layers, input_seq.size(0), self.hidden_size, dtype=torch.float64
        )
        h0 = h0.to(input_seq.device)
        gru_out, hidden = self.rnn_layer(input_seq, h0)
        # from one-hot encoded power plants, generate embeddings
        emb = self.emb_layer(static)
        hidden = torch.cat((hidden, emb.expand(hidden.shape[0], *emb.shape)), axis=-1)
        return gru_out, hidden


# putting the two blocks together
class EmbedEncoderDecoder(nn.Module):
    """For this EncoderDecoder, the embeddings are added after the Encoder step"""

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
        
        self.encoder = EmbedEncoder(
            rnn_layers=self.rnn_layers,
            input_feature_len=past_cov,
            sequence_len=self.in_seq_len,
            hidden_size=self.hidden_size,
            emb_size=self.emb_size,
            enc_size=enc_size,
            # rnn_dropout=self.enc_dropout,
        )

        self.decoder_cell = Decoder(
            num_regressors=future_cov,
            hidden_size=self.hidden_size + self.emb_size,
            # dropout=cfg.dec_dropout,
            rnn_layers=self.rnn_layers,
            enc_size=0, # no encodings in the decoder
        )

    def forward(self, x):
        enc_inp, dec_inp, static = x

        # if scaling by window, scales and returns stats: = (mean, std)
        if getattr(self, "transform", False) == "window_scaling":
            enc_inp, stats = scale_window(enc_inp)
            
        enc_output, enc_hidden = self.encoder(enc_inp, static)
        # hidden state dim: rnn_layers x batchsize x (hidden size+emb size)
        prev_hidden = enc_hidden
        # uncomment to null the encoder hidden state for testing
        # prev_hidden = torch.zeros(self.rnn_layers, enc_input.size(0), self.hidden_size + self.emb_size).float()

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
            rnn_output, prev_hidden = self.decoder_cell(step_decoder_input, prev_hidden, static=None)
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
