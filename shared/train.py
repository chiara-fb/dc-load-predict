import torch
import pandas as pd
import yaml
import matplotlib.pyplot as plt
from shared.plot import build_palette
from types import SimpleNamespace
from pathlib import Path


def save_encdec_model(model, # torch.nn.Module
                      cfg: SimpleNamespace, 
                      output_dir: Path, 
                      verbose:bool=False):
    """Saves model weights, model config and embeddings respectively to 
    a .pt, .yaml and .pkl in the given directory"""

    output_dir.mkdir(exist_ok=True)
    
    for name, param in model.named_parameters():
        if "emb_layer" in name:
            emb = param.detach().cpu().numpy()
    
    emb = pd.DataFrame(emb, columns=cfg.units)
    emb.to_pickle(output_dir / "embeddings.pkl")
    torch.save(model.state_dict(), output_dir / "weights.pth")
    with open(output_dir / "config.yaml", "w") as f:
        yaml.dump(cfg.__dict__, f)

    if verbose:
        print(f"Results saved to {output_dir}.")



def prettify_config(d: dict) -> str:
    """Transforms the config dictionary into a markdown table compatible
    with text logs in TensorBoard.
    Parameters:
        d: dictionary containing the configuration parameters
    Returns:
        table: string containing the markdown table"""

    header_row = "|Parameter|Value|"
    sep_row = "|---|---|"
    data_rows = [f"| {key} | {str(val)} |" for key, val in d.items()]
    table = "\n".join([header_row, sep_row] + data_rows)
    return table


def to_image(hex_code: str, shape: str, size: int = 10) -> torch.tensor:
    """Converts a hex code to an RGB tensor."""

    hex_code = hex_code.lstrip("#")
    rgb = tuple(int(hex_code[i : i + 2], 16) for i in (0, 2, 4))
    rgb_tensor = torch.tensor(rgb, dtype=torch.float32) / 255.0

    shape_mask = { 
        'o': lambda x,y: x**2 + y**2 <= 1,
        'd': lambda x,y: (abs(x) + abs(y)) <= 1,
        's': lambda x,y: (abs(x) <= 1) * (abs(y) <= 1)
        }

    square = torch.linspace(-1, 1, size)
    x, y = torch.meshgrid(square, square, indexing='ij')
    mask = shape_mask.get(shape, lambda x, y: torch.zeros_like(x, dtype=torch.bool))  # Default to an empty mask if shape is not recognized
    shape_tensor = mask(x, y).float().unsqueeze(0).repeat(3, 1, 1)
    rgb_tensor = rgb_tensor.view(3, 1, 1).repeat(1, size, size)
    rgb_tensor = rgb_tensor * shape_tensor + (1 - shape_tensor) # makes the background white  #CLAUDE: colour inside the shape, 1 (white) outside; was rgb_tensor * (1 - shape_tensor), which coloured the background and blacked out the shape

    return rgb_tensor

def plot_mae_loss(test_dict:dict, cfg:SimpleNamespace) -> tuple[plt.Figure, pd.Series, pd.Series]:
    avg_loss = pd.Series({k: sum(v) / len(v) for k, v in test_dict.items()})
    sample_size = pd.Series({k: len(v) for k, v in test_dict.items()})
    fig, (ax0, ax1) = plt.subplots(ncols=2)
    avg_loss.sort_values(ascending=False).plot.bar(ax=ax0)
    sample_size.sort_values(ascending=False).plot.bar(ax=ax1)
    ax0.set_title("Average MAE loss")
    ax1.set_title("Hours in the test dataset")
    return fig, avg_loss, sample_size


def generate_label_img(cfg:SimpleNamespace, metadata:pd.DataFrame|None, size:int=10) -> torch.tensor:
    """Generates a label image for TensorBoard embedding visualization.
    Parameters:
        cfg: configuration object containing unit names and visualization settings
        metadata: dictionary or DataFrame containing unit metadata
        size: size of the generated images
    Returns:
        label_img: torch.tensor of shape (len(units), 3, size, size) containing RGB images for each unit"""
    
    if metadata is None:
        label_img=torch.stack(
            [torch.tensor([1.0, 0.0, 0.0]) for u in cfg.units]).view(-1, 3, 1, 1).repeat(1, 1, size, size)

        return label_img

    hue = getattr(cfg, "hue", "Type")  # Default to "Type" if not specified
    palette = build_palette(metadata, cfg)[hue]
    mark = "Voltage" if hue == "Type" else "Type"  # Use the other attribute for shape
    unique_marks = metadata[mark].unique()
    shapes = dict(zip(unique_marks, ['o', 'd', 's']))  # Assign shapes to unique marks

    label_img = torch.zeros((len(cfg.units), 3, size, size), dtype=torch.float32)
    
    for i, unit in enumerate(cfg.units):
        hex_color = palette[metadata.loc[unit, hue]]
        shape = shapes[metadata.loc[unit, mark]]
        img = to_image(hex_color, shape, size)
        label_img[i] = img

    return label_img