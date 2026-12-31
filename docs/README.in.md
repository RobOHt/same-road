# Same Road

**A traffic model whose predictions should not depend on the map's origin, what half precision does to that, and a cheap repair.**

Try it in the browser: https://roboht.github.io/same-road/

![A crossing from above. Dashed grey paths are the 32-bit predictions, orange ones the same model in bf16 with the origin moved by 200 m](docs/uat/webkit-desktop-top.png)

[DriveGATr](https://arxiv.org/abs/2604.01466) (Xu et al., Waabi, CVPR 2026) predicts what road users do next. It is built so that moving or turning the whole map cannot change the answer, and it gets there with ordinary dot product attention. Attention often runs in fp16 or bf16 to be fast. This repository has a small independent version, trained on Argoverse 2, and measures what happens when those two meet.

## What it found

{{n0 a["open"]["0|fp32|plain"]["moving"]["n"]}} next-step predictions for road users faster than 1 m/s, in {{n0 a["scenes"]}} test scenes. The table shows how many change against the same weights in fp32 with the origin at the ego vehicle's first pose. The moved frames are also turned by a random angle.

| Origin moved by | bf16 | bf16, repaired | fp16 | fp16, repaired |
| --- | --- | --- | --- | --- |
{{rows}}

In fp16 most of these are not a number at all.

- **The main cause is the distance term.** The squared distance is r₁² + r₂² − 2 p₁·p₂. Take a point 150 m from the origin and one half a metre further out. In bf16 the sum is 22,656 + 22,528 − 2 × 150 × 150 = 184 and not 0.25, and even the same point comes out 56 m² from itself. In {{n0 cause["n"]}} scenes at 200 m, rounding only these terms changes {{pct cause["parts"]["distance terms"]}} of the predictions, only the values {{pct cause["parts"]["values"]}}, and only the other query and key terms {{pct cause["parts"]["other query and key terms"]}}.
- **The smallest attention does the most damage.** The model attends to the map, to other agents, and to each agent's own past. With only one of them in bf16, in the same scenes:

  | In bf16 | Tokens | Ego frame | Moved 200 m |
  | --- | --- | --- | --- |
  | map | up to 256 | {{pct cause["kinds"]["map"]["0"]}} | {{pct cause["kinds"]["map"]["200"]}} |
  | other agents | up to 32 | {{pct cause["kinds"]["agents"]["0"]}} | {{pct cause["kinds"]["agents"]["200"]}} |
  | own past | up to 22 | {{pct cause["kinds"]["past"]["0"]}} | {{pct cause["kinds"]["past"]["200"]}} |

- **The ego vehicle's frame helps near the ego vehicle.** The paper uses it for numerical stability. In it, bf16 everywhere changes {{pct a["open"]["0|bf16|plain"]["moving_bands"][0]["flip"]}} of the predictions within 25 m and {{pct a["open"]["0|bf16|plain"]["moving_bands"][3]["flip"]}} at 75 to 100 m.
- **Paths drift apart.** Over 5.5 s of closed loop, with the origin moved by 100 m and the map turned by 90 degrees, {{pct a["closed"]["bf16|plain"]["moving"]["over_1m"]}} of {{n0 a["closed"]["bf16|plain"]["moving"]["agents"]}} moving road users are more than 1 m apart from their other path at some point. Repaired it is {{n0 a["closed"]["bf16|mixed"]["moving"]["over_1m"] * a["closed"]["bf16|mixed"]["moving"]["agents"]}} of them, and in fp32 {{n0 a["closed"]["fp32|plain"]["moving"]["over_1m"] * a["closed"]["fp32|plain"]["moving"]["agents"]}}.
- **It costs accuracy.** At 200 m the test loss over all road users goes from {{n3 a["open"]["200|fp32|plain"]["all"]["nll"]}} to {{n3 a["open"]["200|bf16|plain"]["all"]["nll"]}}, and to {{n3 a["open"]["200|bf16|mixed"]["all"]["nll"]}} repaired.
- **Training in bf16 helps and does not cure it.** All of the above is for a model trained in fp32. One trained in bf16 from the same seed changes {{pct b["open"]["0|bf16|plain"]["moving"]["flip"]}} in the ego frame and {{pct b["open"]["200|bf16|plain"]["moving"]["flip"]}} at 200 m. It ended with a test loss of {{n3 b["open"]["0|bf16|plain"]["all"]["nll"]}}, against {{n3 a["open"]["0|fp32|plain"]["all"]["nll"]}} for fp32 and {{n3 c["open"]["0|bf16|mixed"]["all"]["nll"]}} for the repaired recipe. That is one seed each, so the order could be chance.
- **Kilometres away, fp32 is not enough either.** In raw city coordinates it changes {{pct a["open"]["city|fp32|plain"]["moving"]["flip"]}}, and {{pct a["open"]["city|fp32|recentred"]["moving"]["flip"]}} with recentring.

Intervals over scenes, 95%, at 200 m: bf16 {{pct a["open"]["200|bf16|plain"]["moving_ci"][0]}} to {{pct a["open"]["200|bf16|plain"]["moving_ci"][1]}}, repaired {{pct a["open"]["200|bf16|mixed"]["moving_ci"][0]}} to {{pct a["open"]["200|bf16|mixed"]["moving_ci"][1]}}.

## The repair

It is in `Attention.forward` and `centres` in [`same_road/model.py`](same_road/model.py). It leaves the weights alone and works on a model that is already trained.

1. **Keep the two small attentions in fp32.** They have 22 and 32 tokens here. With all agents or longer histories this costs more. Only the map attention runs in half precision.
2. **Recentre.** In exact arithmetic every origin gives the same answer, so each attention call may pick its own. The map attention uses the average position of the agents present at the first step, subtracted in fp32 before the distance features are computed and added back afterwards. For fp16, r² × 1 is also written as r²/64 × 64, because the format ends at 65,504.

In the ego frame the first step does nearly all of it, with {{pct a["open"]["0|bf16|map"]["moving"]["flip"]}} changed against {{pct a["open"]["0|bf16|mixed"]["moving"]["flip"]}} with both. At 200 m it is {{pct a["open"]["200|bf16|map"]["moving"]["flip"]}} against {{pct a["open"]["200|bf16|mixed"]["moving"]["flip"]}}.

What is left grows with distance. At 200 m it is {{pct a["open"]["200|bf16|mixed"]["moving_bands"][0]["flip"]}} within 25 m of the ego vehicle and {{pct a["open"]["200|bf16|mixed"]["moving_bands"][5]["flip"]}} beyond 150 m.

If everything has to be in bf16, recentring alone leaves {{pct a["open"]["200|bf16|recentred"]["moving"]["flip"]}}. Sending distance terms and values through the kernel as a rounded half and the remainder brings that to {{pct a["open"]["200|bf16|split"]["moving"]["flip"]}}, with queries, keys and values twice as wide.

**It needs autocast switched off in these layers.** Under `torch.autocast` over the whole model the linear layers round the positions first, and `scaled_dot_product_attention` turns the small attentions back into bf16. Plain bf16 then changes {{pct cause["autocast"]["plain"]["200"]}} at 200 m, and with the repair it is still {{pct cause["autocast"]["mixed"]["200"]}}.

## What it does not show

- **Nothing about Waabi's own model.** Their code is not public and the paper does not say which number type was used. In fp32 and near the origin this version does not depend on the origin either.
- The model has 1.4 million parameters and was trained on 23,000 scenes for about 45 minutes. As a driver it is weak. Its greedy 5.5 s paths miss by {{n2 a["closed"]["ade_greedy"]}} m on average, and assuming constant speed misses by {{n2 a["closed"]["ade_constant_velocity"]}} m.
- The 32 agents and 256 map pieces were picked as the nearest over the whole 11 s, so the inputs hold a trace of the future. Both sides of every comparison get the same ones, but the losses and path errors are a little flattering.
- The paper's realism score was not computed.
- Everything ran on an Apple GPU, so there are no timings for Nvidia kernels. PyTorch's Flash kernel takes only fp16 and bf16 and no explicit mask, and this code always passes one. The memory efficient kernel takes masks and fp32.
- The web page rounds by hand, because browsers have no bf16. It changes about as many predictions as PyTorch's bf16 and often different ones (`python -m same_road.export trained/fp32 --data data/test.npz --out /tmp/models` prints both).

What differs from the paper:

| | Paper | Here |
| --- | --- | --- |
| Data | Waymo Open Motion, 10 Hz | Argoverse 2, 2 Hz |
| Blocks, steps | 6, 250,000 | 3, 8,000 |
| Scenes, history | all of the training set, 1 s | 23,000, up to 11 s |
| Actions per class | 2,048 | 512 |
| Map | all of it | the 256 pieces nearest to the ego vehicle's path |
| Agents | all | the 32 nearest |
| Agent features | speed and box size | also forward and sideways speed, and one fixed box size per class |
| Map features | length, width, curvature, speed limit, boundary types | length, curvature, lane type, intersection, crossing, fork |
| Invariant adapter | as in equation 19 | normalisation and `asinh` first |

The ego frame here is the ego vehicle's pose 5 s before the first prediction in closed loop.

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

The three trained models are in `trained/`, so scoring needs only `data/test.npz`, for example `python -m same_road.evaluate trained/fp32 --n 32 --shifts 0,200 --rollouts 0`, which takes a few seconds. Add `--device cuda` or `--device cpu` away from a Mac.

The page: `cd web && npm ci && npm test && npm run build`. The browser models, the actions and the four scenes are in `web/public`.

## How it was tested

- The [protocol](bench/PROTOCOL.md) says what was planned, what changed and when. The test scenes were scored twice, because an independent review found a mistake in my first repair.
- The algebra table is computed and compared with the one printed in the paper. Every layer and the whole model are checked for equivariance in fp64, and a plain linear layer fails the same check. A model may not see the future, not even through its rounding errors.
- The page's scenes are the first four after the scored ones with at least eight moving road users.
- `web/uat/flows.mjs` drives every control in Safari's engine and Chromium, on a desktop and a phone size. Screenshots are in `docs/uat`.
- Every result above is filled in from `results/` by `bench/readme.py`, and a test compares them.

## Credits

The method is by Scott Xu, Dian Chen, Kelvin Wong, Chris Zhang, Kion Fallah and Raquel Urtasun. It builds on [GATr](https://github.com/Qualcomm-AI-research/geometric-algebra-transformer) by Qualcomm. [pga2d-attention](https://github.com/Mohith26/pga2d-attention) has the building blocks and their equivariance tests, without a trained model. Not affiliated with Waabi.

Code under MIT. The scenes in `web/public` and `web/test` are © 2021 Argo AI, LLC, from Argoverse 2, resampled and cropped, under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), and so are the model weights trained on them. The Overpass typeface is under the [SIL Open Font License](web/src/OFL.txt).
