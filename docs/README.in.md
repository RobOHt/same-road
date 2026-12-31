# Same Road

**A traffic model whose predictions should not depend on the map's origin, and what half precision does to that.**

Try it in the browser: https://roboht.github.io/same-road/

![A crossing from above. Dashed grey paths are the 32-bit predictions, orange ones the same model in bf16 with the origin moved by 200 m](docs/uat/webkit-desktop-top.png)

[DriveGATr](https://arxiv.org/abs/2604.01466) (Xu et al., Waabi, CVPR 2026) predicts what road users do next. It is built so that moving or turning the whole map cannot change the answer, and it gets there with ordinary dot product attention. PyTorch's Flash attention kernel only takes fp16 and bf16. This repository has a small independent version, trained on Argoverse 2, and measures what happens when those two meet.

## What it found

{{n0 a["open"]["0|fp32|plain"]["moving"]["n"]}} next-step predictions for road users faster than 1 m/s, in {{n0 a["scenes"]}} test scenes. The table shows how many change against the same weights in fp32 with the origin at the recording car.

| Origin moved by | bf16 | bf16, recentred | bf16, recentred and split | fp16 | fp16, recentred |
| --- | --- | --- | --- | --- | --- |
{{rows}}

- **The cause is the distance term.** The squared distance is r₁² + r₂² − 2 p₁·p₂. For two points half a metre apart, 150 m from the origin, bf16 gives 184 and not 0.25. Rounding only these terms changes {{pct cause["changed"]["distance terms"]}} of the predictions at 200 m, only the values {{pct cause["changed"]["values"]}}, and only the other query and key terms {{pct cause["changed"]["other query and key terms"]}}.
- **The ego vehicle's frame helps near the ego vehicle.** That is the origin the paper uses, for numerical stability. In it, bf16 changes {{pct a["open"]["0|bf16|plain"]["moving_bands"][0]["flip"]}} of the predictions within 25 m and {{pct a["open"]["0|bf16|plain"]["moving_bands"][3]["flip"]}} at 75 to 100 m.
- **Training in bf16 helps and does not cure it.** The table is for a model trained in fp32. One trained in bf16 from the same seed changes {{pct b["open"]["0|bf16|plain"]["moving"]["flip"]}} in the ego vehicle's frame and {{pct b["open"]["200|bf16|plain"]["moving"]["flip"]}} at 200 m. It also ended with a higher test loss, {{n3 b["open"]["0|bf16|plain"]["all"]["nll"]}} against {{n3 a["open"]["0|fp32|plain"]["all"]["nll"]}}. One trained in bf16 with recentring got {{n3 c["open"]["0|bf16|recentred"]["all"]["nll"]}}. That is one seed each, so the order could be chance.
- **Kilometres away, fp32 is not enough either.** In raw city coordinates it changes {{pct a["open"]["city|fp32|plain"]["moving"]["flip"]}}, and {{pct a["open"]["city|fp32|recentred"]["moving"]["flip"]}} with recentring.
- **It costs accuracy.** With the origin moved by 200 m the test loss goes from {{n3 a["open"]["200|fp32|plain"]["all"]["nll"]}} to {{n3 a["open"]["200|bf16|plain"]["all"]["nll"]}} in bf16. Recentred it is {{n3 a["open"]["200|bf16|recentred"]["all"]["nll"]}}, and split as well {{n3 a["open"]["200|bf16|split"]["all"]["nll"]}}.

## The two repairs

Both are in `Attention.forward` in [`same_road/model.py`](same_road/model.py), and neither touches the weights.

1. **Recentre.** In exact arithmetic every origin gives the same answer, so each attention call uses the average position of its own queries, subtracted in fp32 and added back afterwards. r² × 1 is also written as r²/64 × 64, because fp16 ends at 65,504, which r² reaches at 256 m.
2. **Split.** Distance terms and values go through the same kernel as a rounded half and the remainder. Queries, keys and values become twice as wide.

## What it does not show

- **Nothing about Waabi's own model.** Their code is not public and the paper does not say which number type was used. In fp32 and near the origin this version does what the paper promises.
- The model has 1.4 million parameters and three blocks. It was trained on 23,000 scenes for about 45 minutes. The paper's have 3 and 30 million. As a driver it is weak. Its greedy 5.5 s paths miss by {{n2 a["closed"]["ade_greedy"]}} m on average, and assuming constant speed misses by {{n2 a["closed"]["ade_constant_velocity"]}} m.
- One seed per model. Only the attention kernel ran in half precision, on an Apple GPU. I had no Nvidia card, so there are no Flash kernel timings.
- fp32 attention is a repair too, at the price of the Flash kernel.
- The web page rounds by hand, because browsers have no bf16. On trained weights it changes about as many predictions as PyTorch's bf16 does (`python -m same_road.export` prints both).

What differs from the paper: 2 Hz steps on Argoverse 2 and not 10 Hz on Waymo, 512 actions per class and not 2,048, eight attention heads, and an `asinh` before the invariant adapter.

## Run it

```sh
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q
```

To repeat the study, download `val.tar` (6 GB) and the first 6.2 GB of `train.tar` from [Argoverse 2](https://www.argoverse.org/av2.html), then:

```sh
.venv/bin/python -m same_road.data val.tar data/test.npz --limit 3000
.venv/bin/python -m same_road.data train.tar data/train_all.npz --limit 24000
.venv/bin/python -m same_road.data --cut data/train_all.npz 23000
sh bench/train_all.sh        # 2.2 hours on an Apple M6
sh bench/evaluate_all.sh
```

The three trained models are in `trained/`, so scoring needs only the test scenes, for example `python -m same_road.evaluate trained/fp32 --n 32`.

The page: `cd web && npm ci && npm test && npm run build`. The trained model, its actions and the four scenes are in `web/public`.

## How it was tested

- The [protocol](bench/PROTOCOL.md) was committed before training, and changed twice after looking at development scenes and before any test scene was scored.
- The algebra table is computed and compared with the one printed in the paper. Every layer and the whole model are checked for equivariance in fp64, and a plain linear layer fails the same check.
- The page's scenes are the first four after the scored ones with at least eight moving road users.
- `web/uat/flows.mjs` drives every control in Safari's engine and Chromium, on a desktop and a phone size. Screenshots are in `docs/uat`.
- Every number above is filled in from `results/` by `bench/readme.py`, and a test compares them.

## Credits

The method is by Scott Xu, Dian Chen, Kelvin Wong, Chris Zhang, Kion Fallah and Raquel Urtasun. It builds on [GATr](https://github.com/Qualcomm-AI-research/geometric-algebra-transformer) by Qualcomm, whose code already keeps the distance features in fp32 until the attention call. [pga2d-attention](https://github.com/Mohith26/pga2d-attention) has the building blocks and their equivariance tests, without a trained model. Not affiliated with Waabi.

Code under MIT. The scenes in `web/public` and `web/test` are © 2021 Argo AI, LLC, from Argoverse 2, resampled and cropped, under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), and so are the model weights trained on them.
