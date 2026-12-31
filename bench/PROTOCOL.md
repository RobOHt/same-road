# Test protocol

**Question.** DriveGATr's attention gives the same answer wherever the origin of the map is, in exact arithmetic. Does a trained model still do so when the attention kernel works in half precision, and what repairs it?

**Data.** Argoverse 2 motion forecasting at 2 Hz. Train: the first 23,000 scenes in the official `train.tar`. Development: the next 1,000. Test: the first 512 of 3,000 scenes taken in order from the official `val.tar`, and the first 128 for closed loop.

**Models.** Three runs from one seed, 8,000 steps each: attention in fp32, attention in bf16, and mixed (bf16 and recentred in the map attention, fp32 in the two small ones). Everything outside the attention kernel stays in fp32.

**Reference.** The same weights, fp32 attention, in the ego vehicle's first pose.

**Measured on every model.**

1. How often the most likely next action changes when the origin is moved by 0, 50, 100, 200, 400 and 1,000 m in a random direction and turned by a random angle (not turned at 0 m), and in raw city coordinates. A result that is not a number counts as changed.
2. The same split by how far the road user is from the ego vehicle's start.
3. The negative log likelihood of what really happened.
4. The largest gap within 5.5 s between two greedy closed loop rollouts of one scene, one in the ego frame and one turned by 90 degrees and moved by 100 m (figure 3 of the paper).

All of it for every road user and for those faster than 1 m/s, because a parked car's next action is easy. Intervals are bootstrapped over scenes.

## What changed, and when

- **2026-12-30, 21:18.** First version, committed at 21:17. A first attempt to train had failed at once because of a shell mistake, and the real runs started a minute later. The next commit corrected a sentence that said training had already begun.
- **21:26.** Moving road users counted separately, after a look at 32 development scenes.
- **22:50.** Splitting added, after development scenes showed what recentring left.
- **23:27 to 23:46.** Test scenes scored for the first time.
- **After that.** An independent review found that my centre for recentring averaged over later time steps, so a recentred model could see the future through its rounding errors. It also found that most of the damage comes from the small attention over each agent's own past. I made the centres causal, added the settings that keep small attentions in fp32, and trained the third model again with that recipe. The recipe was chosen on 64 development scenes. **The test scenes were then scored a second time**, so the numbers for the repairs are not from a first look. A second review led to more careful wording and intervals for moving road users, not to a new method. The numbers for plain bf16 and fp16 use the same code and weights as the first time.
