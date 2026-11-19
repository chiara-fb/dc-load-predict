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
from torchmetrics.regression import MeanSquaredError, R2Score
from torchmetrics.classification import BinaryAccuracy
from shared.train import prettify_config, generate_label_img, save_encdec_model
from shared.data import TensorDataset, train_val_split, process_data
from shared.select import load_sample_data
from pathlib import Path
# from cluster.model.encoder_decoder import EncoderDecoder
from forecast.model.embed_encoder_decoder import EmbedEncoderDecoder
import pandas as pd
import argparse
torch.set_default_dtype(torch.float64)
avail = torch.cuda.is_available()
device = torch.device('cuda' if avail else 'cpu')


def load_datasets(cfg:SimpleNamespace, val_split:float|None=None, data_path:Path|None=None, regr_path:Path|None=None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the selected units, add the time features (and optional regressors), split
    each unit's series chronologically and wrap the three parts as tensor datasets.
    Parameters:
        cfg: configuration for unit selection, time_features, regressors, splits and window lengths
        data_path: parquet file with the data centre demand; None reads cfg.data_path
        regr_path: parquet file with extra regressors indexed by timestamp, of which the
            cfg.regressors columns are kept; None uses no regressors
    Returns:
        train_dataset, val_dataset, test_dataset
    """

    if data_path is None: 
        data_path = Path(cfg.data_path)
    
    df, _ = load_sample_data(data_path, cfg)
    regr_features = getattr(cfg, "regr_features", None) 

    if regr_features is not None:     
        if regr_path is None: 
            regr_path = Path(cfg.regr_path)
            
        regr_df = pd.read_parquet(regr_path)
        regr_df = regr_df[regr_features] 

    else:
        regr_df = None
    
    df_processed = process_data(df, cfg, regr_df)
    last_year = df_processed["timestamp"].dt.year == cfg.years[-1]
    df_main, df_test = df_processed[~last_year], df_processed[last_year]
    
    if val_split is None: 
        val_split = cfg.val_split
    
    df_train, df_val = train_val_split(df_main, val_split=val_split)

    return df_train, df_val, df_test 


class Trainer:
    def init_writer(self, writer_dir):
        # if writer_dir is None:
        #     writer_dir = "//".join(["runs", dt.today().strftime("%Y%m%d_%H%M%S")])
        self.writer = SummaryWriter(writer_dir)
        self.writer.add_text("Model config", prettify_config(self.model.cfg.__dict__))
        self.writer.add_text("Train config", prettify_config(self.cfg.__dict__))

    def init_dataloaders(self, train_dataset, val_dataset=None):
        self.train_dataloader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=torch.manual_seed(self.seed),
        )
        if self.val_split:

            self.val_dataloader = DataLoader(
                val_dataset,
                batch_size=self.batch_size,
                shuffle=True,  
                generator=torch.manual_seed(self.seed),
            )
        
    def __init__(self, 
                 model:torch.nn.Module, 
                 cfg:SimpleNamespace, 
                 device:torch.device,
                 train_dataset:Dataset, 
                 val_dataset:Dataset=None,
                 metadata:dict|pd.DataFrame=None,
                 writer_dir:str="runs",
                 test:bool=False):
        """Parameters:
            writer_dir: name of the TensorBoard run under runs/train/ (defaults
                to a timestamp)
            test: if True, no TensorBoard logging is done (useful for testing the Trainer)
        """

        self.model = model
        self.test = test
        self.cfg = cfg
        self.device = device
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.metadata = metadata

        for key, val in vars(self.cfg).items():
            setattr(self, key, val)

        self.optimizer = getattr(optim, self.optimizer)(
            self.model.parameters(), lr=self.learning_rate
        )
        # Define a StepLR scheduler that decreases the learning rate by a factor of gamma every cfg.lr_step_size
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer, step_size=cfg.lr_step_size, gamma=cfg.gamma
        )
        if getattr(cfg, "transform") == "peak":
            pos_weight = torch.tensor([cfg.pos_weight], 
                                      dtype = torch.float64,
                                      device = self.device)
            self.criterion = nn.BCEWithLogitsLoss(pos_weight)
        else: 
            self.criterion = nn.L1Loss()
        self.init_dataloaders(train_dataset, val_dataset)
        self.writer_dir = writer_dir
        self.writer = None
        if not self.test:
            self.init_writer(writer_dir)
        

    def iter_step(self, X, Y):
        Y_pred = self.model(X)
        loss = self.criterion(Y_pred, Y)
  
        if getattr(self.cfg, "transform") == "peak":
            out = torch.sigmoid(Y_pred.flatten()), Y.flatten() 
            metric = BinaryAccuracy() 
        else:
            out = Y_pred.flatten(), Y.flatten() 
            metric = MeanSquaredError(squared=False)
        
        err = metric.to(self.device) 
        r2_score = R2Score().to(self.device)
        
        return loss, err(*out), r2_score(*out)

    
    def train_step(self, X, Y):
        self.model.train()
        self.optimizer.zero_grad()
        loss, err, r2 = self.iter_step(X, Y)
        loss.backward()
        self.optimizer.step()
        (
            self.scheduler.step()
            if self.scheduler.get_last_lr()[0] > self.cfg.min_learning_rate
            else None
        )
        return loss, err, r2

    def eval_step(self, X, Y):
        self.model.eval()
        with torch.no_grad():
            loss, err, r2 = self.iter_step(X, Y)
        return loss, err, r2

    def early_stopping(self, current_loss, prev_loss):
        self.early_stop_counter = (
            self.early_stop_counter + 1 if current_loss > prev_loss else 0
        )
        stop = True if self.early_stop_counter >= self.early_stop_steps else False
        return stop, current_loss

    def log_metrics(self, metrics_dict, step):
        if self.test:
            return None
        for name, val in metrics_dict.items():
            self.writer.add_scalar(name, val, step)

    def logout(self):
        if not self.test:
            self.writer.flush()
        return self.model

    def train(self):
        early_stop, prev_loss, j = 0, torch.inf, 0

        for epoch in range(self.epochs):
            avg_loss, avg_err, avg_r2 = 0, 0, 0
            iterdata = iter(self.train_dataloader)
            train_size = len(iterdata)
            pbar = tqdm(iterable=range(train_size))

            for i in pbar:
                batch = next(iterdata)
                X_batch, Y_batch = (
                    batch[:-1],
                    batch[-1],
                )  # this is needed for compatibility with pbar
                loss, err, r2 = self.train_step(*X_batch, Y_batch)
                avg_loss += loss.item()
                avg_err += err.item()
                avg_r2 += r2.item()
                desc = f"Epoch:{epoch} - Avg loss:{(avg_loss/(i+1)):.5f}"

                if self.val_split and i % self.val_steps == 0 and i != 0:
                    val_data = next(iter(self.val_dataloader))
                    X_val, Y_val = val_data[:-1], val_data[-1]
                    eval_loss, eval_err, eval_r2 = self.eval_step(*X_val, Y_val)
                    self.log_metrics(
                        {"Val/loss": eval_loss,
                         "Val/error": eval_err,
                         "Val/R2": eval_r2}, j)
                    early_stop, prev_loss = self.early_stopping(eval_loss, prev_loss)
                    j += 1
                    if early_stop:
                        return self.logout()  

                pbar.set_description(desc)
                self.log_metrics(        
                        {"Train/loss": loss,
                         "Train/error": err,
                         "Train/R2": r2}, i + train_size * epoch)

            #should only add embeddings if the model contains them
            if not self.test and "Embed" in str(type(self.model)):
                emb_layer = (
                    self.model.encoder.emb_layer.weight.detach().T
                    if "EmbedEncoderDecoder" in str(type(self.model))
                    else self.model.decoder_cell.emb_layer.weight.detach().T
                )

                self.writer.add_embedding(
                    emb_layer,
                    metadata=self.cfg.units,
                    global_step=epoch,
                    label_img=generate_label_img(self.cfg, 
                                                 metadata=self.metadata,
                                                 size=30),
                )

            self.log_metrics({"Epoch/loss": avg_loss / train_size,
                              "Epoch/error": avg_err / train_size,
                              "Epoch/R2": avg_r2 /train_size}, epoch)

            self.logout()


def main() -> None:
    """Test run of Trainer on the units picked by load_sample_data. Verifies the
    Trainer can build its dataloaders, run training/validation steps and complete
    the epochs without error. Nothing is logged to TensorBoard (test=True).
    Run from the repo root:

        python cluster/trainer.py
    """
    torch.set_default_dtype(torch.float64)
    avail = torch.cuda.is_available()
    device = torch.device("cuda" if avail else "cpu")

    parser = argparse.ArgumentParser(description="Path to files for training.")
    parser.add_argument("--config", type=str, default="input/config.yaml")
    parser.add_argument("--data_path", type=str, default="input/raw/ukpn-data-centre-demand-profiles.parquet")
    # here should use *historical forecasts* for the statistical analysis
    parser.add_argument("--regr_path", type=str, default="input/weather_fcst.parquet")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--test", action="store_true", help="If set, does not log to TensorBoard.")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = SimpleNamespace(**yaml.safe_load(f))

    if args.verbose:
        print("--- Configuration loaded succesfully ---")
    
    # only run 1 epoch for the test
    cfg.epochs = 1 if args.test else cfg.epochs
    
    train_df, val_df, _ = load_datasets(cfg, val_split=cfg.val_split,
                                        data_path=args.data_path, 
                                        regr_path=args.regr_path)
    _, metadata = load_sample_data(args.data_path, cfg)

    if args.verbose:
        print("--- Datasets loaded succesfully ---")
    
    train_dataset = TensorDataset(train_df, cfg, device)
    val_dataset = TensorDataset(val_df, cfg, device)
    model = EmbedEncoderDecoder(cfg).to_device(device)

    if args.verbose:
        print("--- Model loaded succesfully ---")

    output_dir = Path("runs") / dt.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(exist_ok=True)
    
    trainer = Trainer(
        model=model,
        cfg=cfg,
        device=device,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test=args.test,
        metadata=metadata,
        writer_dir=output_dir
    )

    if args.verbose:
        print("--- Trainer loaded succesfully ---")
    
    trainer.train()

    if args.verbose: 
        print("--- Training completed ---")
    


    # Save model, embeddings and config to output directory
    save_encdec_model(model=trainer.model, cfg=cfg, output_dir=output_dir, verbose=args.verbose)



if __name__ == "__main__":
    main()
