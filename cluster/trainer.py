import torch
import torch.nn as nn
from datetime import datetime as dt
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import Dataset
from types import SimpleNamespace
import yaml
from torchmetrics.regression import MeanAbsoluteError, R2Score
from utils.train import *
from utils.data import TensorDataset, train_val_test_split
# from cluster.model.encoder_decoder import EncoderDecoder
from cluster.model.embed_encoder_decoder import EmbedEncoderDecoder
from matplotlib import pyplot as plt
import pandas as pd
import seaborn as sns


class Trainer:
    def init_writer(self, writer_dir):
        writer_dir = "//".join(
            [
                "runs",
                "train",
                (
                    writer_dir
                    if writer_dir is not None
                    else dt.today().strftime("%Y%m%d%H%M%S")
                ),
            ]
        )
        self.writer = SummaryWriter(writer_dir)
        self.writer.add_text("Model config", prettify_config(self.model.cfg.__dict__))
        self.writer.add_text("Train config", prettify_config(self.cfg.__dict__))

    def load_data(self, train_dataset, val_dataset=None):
        
        self.train_dataloader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            generator=torch.manual_seed(self.seed),
        )
        if self.val_split:

            self.val_dataloader = DataLoader(
                val_dataset,
                batch_size=self.batch_size,
                generator=torch.manual_seed(self.seed),
            )
        
    def __init__(self, 
                 model:torch.nn.Module, 
                 cfg:SimpleNamespace, 
                 device:torch.device,
                 train_dataset:Dataset, 
                 val_dataset:Dataset=None,
                 writer_dir:str=None,
                 track:bool=True):
        """Parameters:
            writer_dir: name of the TensorBoard run under runs/train/ (defaults
                to a timestamp)
            track: if False, nothing is logged to TensorBoard (no writer or
                run directory is created) and writer_dir is ignored
        """

        self.model = model
        self.track = track
        self.cfg = cfg
        self.device = device
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

        for key, val in vars(self.cfg).items():
            setattr(self, key, val)

        self.optimizer = getattr(optim, self.optimizer)(
            self.model.parameters(), lr=self.learning_rate
        )
        # Define a StepLR scheduler that decreases the learning rate by a factor of gamma every cfg.lr_step_size
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer, step_size=cfg.lr_step_size, gamma=cfg.gamma
        )
        self.criterion = getattr(nn, self.criterion)()
        self.load_data(train_dataset, val_dataset)
        self.writer_dir = writer_dir
        self.writer = None
        if self.track:
            self.init_writer(writer_dir)
        

    def iter_step(self, X, Y):
        Y_pred = self.model(X)
        loss = self.criterion(Y_pred, Y)
        output = Y_pred.flatten(), Y.flatten()                  
        mae = MeanAbsoluteError().to(self.device)
        r2_score = R2Score().to(self.device)
        
        return loss, mae(*output), r2_score(*output)


    
    def train_step(self, X, Y):
        self.model.train()
        self.optimizer.zero_grad()
        loss, mae, r2 = self.iter_step(X, Y)
        loss.backward()
        self.optimizer.step()
        (
            self.scheduler.step()
            if self.scheduler.get_last_lr()[0] > self.cfg.min_learning_rate
            else None
        )
        return loss, mae, r2

    def eval_step(self, X, Y):
        self.model.eval()
        with torch.no_grad():
            loss, mae, r2 = self.iter_step(X, Y)
        return loss, mae, r2

    def early_stopping(self, current_loss, prev_loss):
        self.early_stop_counter = (
            self.early_stop_counter + 1 if current_loss > prev_loss else 0
        )
        stop = True if self.early_stop_counter >= self.early_stop_steps else False
        return stop, current_loss

    def log_metrics(self, metrics_dict, step):
        if not self.track:
            return
        for name, val in metrics_dict.items():
            self.writer.add_scalar(name, val, step)

    def logout(self):
        if self.track:
            self.writer.flush()
        return self.model

    def train(self):
        early_stop, prev_loss, j = 0, torch.inf, 0

        for epoch in range(self.epochs):
            avg_loss, avg_mae, avg_r2 = 0, 0, 0
            iterdata = iter(self.train_dataloader)
            train_size = len(iterdata)
            pbar = tqdm(iterable=range(train_size))

            for i in pbar:
                batch = next(iterdata)
                X_batch, Y_batch = (
                    batch[:-1],
                    batch[-1],
                )  # this is needed for compatibility with pbar
                loss, mae, r2 = self.train_step(*X_batch, Y_batch)
                avg_loss += loss
                avg_mae += mae
                avg_r2 += r2
                desc = f"Epoch:{epoch} - Avg loss:{(avg_loss/(i+1)):.5f}"

                if self.val_split and i % self.val_steps == 0 and i != 0:
                    val_data = next(iter(self.val_dataloader))
                    X_val, Y_val = val_data[:-1], val_data[-1]
                    eval_loss, eval_mae, eval_r2 = self.eval_step(*X_val, Y_val)
                    self.log_metrics(
                        {"Val/loss": eval_loss,
                         "Val/MAE": eval_mae,
                         "Val/R2": eval_r2}, j)
                    early_stop, prev_loss = self.early_stopping(eval_loss, prev_loss)
                    j += 1
                    if early_stop:
                        self.logout()

                pbar.set_description(desc)
                self.log_metrics(        
                        {"Train/loss": loss,
                         "Train/MAE": mae,
                         "Train/R2": r2}, i + train_size * epoch)

            #should only add embeddings if the model contains them
            if self.track and "Embed" in str(type(self.model)):
                emb_layer = (
                    self.model.encoder.emb_layer.weight.detach().T
                    if "EmbedEncoderDecoder" in str(type(self.model))
                    else self.model.decoder_cell.emb_layer.weight.detach().T
                )

                self.writer.add_embedding(
                    emb_layer,
                    metadata=self.cfg.units,
                    global_step=epoch,
                    label_img=torch.stack(
                        [torch.tensor([1.0, 0.0, 0.0]) for unit in self.cfg.units]
                    )
                    .view(-1, 3, 1, 1)
                    .repeat(1, 1, 10, 10),
                )

            self.log_metrics({"Epoch/loss": avg_loss / train_size,
                              "Epoch/MAE": avg_mae / train_size,
                              "Epoch/R2": avg_r2 /train_size}, epoch)

            self.logout()


def main() -> None:
    """Fast smoke test for Trainer, using synthetic data instead of the full
    parquet dataset (which takes hours to train on CPU). Verifies the Trainer
    can build its dataloaders, run training/validation steps and complete an
    epoch without error. Nothing is logged to TensorBoard (track=False).
    """
    torch.set_default_dtype(torch.float64)
    device = torch.device("cpu")

    with open("data/test_config.yaml") as f:
        cfg = SimpleNamespace(**yaml.safe_load(f))
    demand = make_synthetic_demand(num_units=len(cfg.units), num_hours=400)
    train_data, val_data, _ = train_val_test_split(demand, cfg)

    train_dataset = TensorDataset(train_data, cfg, device=device)
    val_dataset = TensorDataset(val_data, cfg, device=device)
    assert len(train_dataset) > 0
    assert len(val_dataset) > 0

    model = EmbedEncoderDecoder(cfg).to_device(device)
    trainer = Trainer(
        model=model,
        cfg=cfg,
        device=device,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        track=False,
    )
    trainer.train()

    print("Trainer test finished successfully.")


if __name__ == "__main__":
    main()
