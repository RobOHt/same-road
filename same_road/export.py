"""Write the model as ONNX files that a browser can run, one per number type.

bf16 does not exist in ONNX Runtime Web, so those files round queries, keys, values, logits and outputs
by hand. `check` compares them with PyTorch's own bf16 attention.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from .batch import make, prepare
from .evaluate import MODES, load
from .model import Config, DriveModel, Numerics

NAMES = ["pose", "feats", "cls", "prev", "valid", "mpose", "mfeats", "mvalid"]
VARIANTS = {"fp32": ("", "plain"), "bf16": ("bf16", "plain"), "bf16_recentred": ("bf16", "recentred"), "bf16_split": ("bf16", "split")}


class Wrap(torch.nn.Module):
    def __init__(self, model, num):
        super().__init__()
        self.model, self.num = model, num

    def forward(self, *x):
        return self.model(*x, num=self.num)


def export(model, x, out):
    out.mkdir(parents=True, exist_ok=True)
    A, M = torch.export.Dim("agents", min=2, max=32), torch.export.Dim("pieces", min=2, max=256)
    dyn = tuple({1: M} if k.startswith("m") else {1: A} for k in NAMES)
    for name, (fake, mode) in VARIANTS.items():
        torch.onnx.export(Wrap(model, Numerics(fake=fake, **MODES[mode])), tuple(x[k] for k in NAMES), str(out / f"{name}.onnx"),
                          input_names=NAMES, output_names=["logits"], opset_version=18, dynamic_shapes=(dyn,), dynamo=True, external_data=False, verbose=False)
        strip(str(out / f"{name}.onnx"))


def strip(path):
    """Remove the exporter's notes. They hold stack traces with the folder names of this computer."""
    import onnx
    m = onnx.load(path)
    def clean(g):
        for x in (*g.node, *g.value_info, *g.input, *g.output, *g.initializer, g):
            if hasattr(x, "metadata_props"):
                del x.metadata_props[:]
            if hasattr(x, "doc_string"):
                x.doc_string = ""
    clean(m.graph)
    for f in m.functions:
        for n in f.node:
            del n.metadata_props[:]
            n.doc_string = ""
    del m.metadata_props[:]
    onnx.save(m, path)
    assert str(Path.home()).encode() not in Path(path).read_bytes()


def check(model, d, out, scenes):
    import onnxruntime as ort
    real = {"": torch.float32, "bf16": torch.bfloat16}
    for name, (fake, mode) in VARIANTS.items():
        s = ort.InferenceSession(str(out / f"{name}.onnx"), providers=["CPUExecutionProvider"])
        agree, flips_r, flips_o, n = 0, 0, 0, 0
        for i in range(scenes):
            for shift in (0.0, 200.0):
                f = d["origin"][[i]] + np.array([[shift, 0, 0]])
                x, y = make(d, [i], frame=f)
                x0, _ = make(d, [i])
                ok = (y >= 0)
                with torch.no_grad():
                    ref = model(**x0)[:, :, :-1][ok].argmax(-1)
                    t = model(**x, num=Numerics(real[fake], **MODES[mode]))[:, :, :-1][ok].nan_to_num(-1e9).argmax(-1)
                o = torch.from_numpy(s.run(None, {k: x[k].numpy() for k in NAMES})[0])[:, :, :-1][ok].nan_to_num(-1e9).argmax(-1)
                agree += (t == o).sum().item(); flips_r += (t != ref).sum().item(); flips_o += (o != ref).sum().item(); n += len(t)
        print(f"{name:16s} same top action as PyTorch {agree / n:.4f}   changed from the reference: PyTorch {flips_r / n:.4f}, ONNX {flips_o / n:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run"); ap.add_argument("--data", default="data/dev.npz"); ap.add_argument("--out", default="web/public/models")
    ap.add_argument("--scenes", type=int, default=24)
    a = ap.parse_args()
    model, vocab, _ = load(a.run, "cpu")
    d = prepare(a.data, vocab)
    export(model, make(d, [0])[0], Path(a.out))
    check(model, d, Path(a.out), a.scenes)


if __name__ == "__main__":
    main()
