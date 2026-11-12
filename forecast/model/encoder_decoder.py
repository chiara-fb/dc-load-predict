import torch
import torch.nn as nn
from output.forecasts.shared.data import CYCLICAL_FEATURES


def scale_window(enc_inp):
    """Scale the target (column 0) of each context window by its own mean and std, as in RevIN.
    The other columns (time features, regressors) are already on fixed scales and stay as they are.
    Parameters:
        enc_inp: batch x in_seq_len x features, target in column 0
    Returns:
        enc_inp: the input with the scaled target
        stats: (mu, sigma), each batch x 1 x 1
    """
    y = enc_inp[:, :, :1]
    mu = y.mean(dim=1, keepdim=True)
    sigma = y.std(dim=1, keepdim=True).clamp(min=0.01)  # clamping keeps nearly flat windows from being blown up by the scaling
    return torch.cat(((y - mu) / sigma, enc_inp[:, :, 1:]), dim=-1), (mu, sigma)


def unscale_output(dec_output, stats):
    """Turn the decoder output back into utilisation: sigmoid without scaling, mu + sigma * output with it."""
    if stats is None:
        return nn.Sigmoid()(dec_output)
    mu, sigma = stats
    return dec_output * sigma + mu


#Encoder
class Encoder(nn.Module):
    def __init__(self, rnn_layers, input_feature_len, sequence_len, hidden_size):
        super().__init__()
        self.sequence_len = sequence_len
        self.hidden_size = hidden_size
        self.input_feature_len = input_feature_len
        self.rnn_layers = rnn_layers
        self.rnn_layer = nn.GRU(
            num_layers=rnn_layers,
            input_size=input_feature_len,
            hidden_size=hidden_size,
            batch_first=True,
            # dropout=rnn_dropout,
            dtype=torch.float64,
        )
        print("Encoder initialized")

    def forward(self, input_seq):

        h0 = torch.zeros(
            self.rnn_layers, input_seq.size(0), self.hidden_size, dtype=torch.float64
        )
        h0 = h0.to(input_seq.device)
        gru_out, hidden = self.rnn_layer(input_seq, h0)
        return gru_out, hidden


# Decoder
class Decoder(nn.Module):
    def __init__(
        self, num_regressors, hidden_size, rnn_layers, enc_size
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

        self.relu = nn.ReLU()
        self.out_layer = nn.Linear(
            hidden_size + enc_size, 1, bias=False, dtype=torch.float64
        )
        print("Decoder initialized")

    def forward(self, y, prev_hidden, static=None):
        # decoder uses future regressors and hidden states
        output, hidden = self.rnn_layer(y, prev_hidden)
        # if encodings are provided, concatenate them to the input of the output layer
        if static is not None:
            output = torch.cat((output, static.unsqueeze(1)), axis=-1)

        output = self.out_layer(output)

        return output, hidden


class EncoderDecoder(nn.Module):
    """For this EncoderDecoder, only encodings are added after the Decoder step"""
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

        self.decoder_cell = Decoder(
            num_regressors=future_cov,
            hidden_size=self.hidden_size,
            # dropout=cfg.dec_dropout,
            rnn_layers=self.rnn_layers,
            enc_size=enc_size,
        )

    def forward(self, x):
        enc_inp, dec_inp, static = x

        # if scaling by window, scales and returns stats: = (mean, std)
        if getattr(self, "transform", False) == "window_scaling":
            enc_inp, stats = scale_window(enc_inp)

        # if no encodings are provided, set static to None
        if self.enc_size == 0:
            static = None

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
