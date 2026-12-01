import ast
import json
from pathlib import Path

from IPython.core.inputtransformer2 import TransformerManager

ROOT = Path(__file__).resolve().parents[1]


def test_notebook_syntax():
    for path in ROOT.glob("*.ipynb"):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for i, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                compile(TransformerManager().transform_cell(source), f"{path.name}:{i}", "exec")


def load_definitions(filename, names, namespace):
    notebook = json.loads((ROOT / filename).read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse(TransformerManager().transform_cell("".join(cell["source"])))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
                exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"), namespace)
    return namespace

def test_vae_loss_and_prior_samples():
    import torch
    from torch import nn
    from torch.nn import functional as F
    ns = load_definitions("vae.ipynb", {"VAE", "loss_function"}, {"torch": torch, "nn": nn, "F": F, "H_DIM": 128})
    model = ns["VAE"](h_dim=4).eval()
    x = torch.rand(1, 3, 256, 256)
    with torch.no_grad():
        recon, mu, logvar = model(x)
        assert recon.shape == x.shape and mu.shape == logvar.shape == (1, 4)
        loss, bce, kl = ns["loss_function"](recon, x, mu, logvar)
        assert torch.isfinite(loss) and kl >= 0
        torch.testing.assert_close(loss, bce + kl)
        assert model.sample(1).shape == x.shape
