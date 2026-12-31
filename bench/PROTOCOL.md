# Test protocol

Written on 2026-12-30, before the three models were trained and before any model was run on the test scenes. Earlier runs on development scenes with a model trained for 40 steps were used to find bugs in the evaluation.

**Question.** DriveGATr's attention gives the same answer wherever the origin of the map is, in exact arithmetic. Does a trained model still do so when the attention kernel works in half precision, and does moving each attention call to its own centre repair it?

**Data.** Argoverse 2 motion forecasting at 2 Hz. Train: the first 23,000 scenes in the official `train.tar`. Development: the next 1,000. Test: the first 512 of 3,000 scenes taken in order from the official `val.tar`, and the first 128 for closed loop.

**Models.** Three runs from one seed, 8,000 steps each: attention in fp32, attention in bf16, attention in bf16 and recentred. Everything outside the attention kernel stays in fp32, which is the kind case for half precision.

**Reference.** The same weights, fp32 attention, in the ego vehicle's first pose, which is the frame the paper uses.

**Measured on every test model, for fp32, bf16 and fp16, plain, recentred, and recentred and split.**

1. How often the most likely next action changes when the origin is moved by 0, 50, 100, 200, 400 and 1,000 m in a random direction and turned by a random angle, and in raw city coordinates. A result that is not a number counts as changed.
2. The same at shift 0, split by how far the road user is from the ego vehicle's start.
3. The negative log likelihood of what really happened.
4. The largest gap within 5.5 s between two greedy closed loop rollouts of one scene, one in the ego frame and one turned by 90 degrees and moved by 100 m (figure 3 of the paper).

All of it for every road user and also for those faster than 1 m/s, because a parked car's next action is easy. (Added after a look at 32 development scenes and before any test scene was used.)

**Splitting** was added on 2026-12-30 at 22:50, after development scenes showed what recentring leaves (about 9% of moving road users' predictions at 200 m) and where it comes from, and before any test scene was scored. Distance terms and values go through the same kernel as a coarse and a fine half, which doubles the width.

**Reported whatever the result.** If the bf16 model learned to cope, or if the effect is too small to change the likelihood, that goes on the page. Intervals are bootstrapped over scenes.
