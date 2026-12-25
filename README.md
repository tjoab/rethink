# rethink

**Teaching a robot when to change its mind, by teaching it to think about the finish.**

![The same robot at the same moment, following two different plans](assets/moment_38.gif)

*Same robot, same moment, two plans. Keeping the old one (orange) grazes the T slightly and knocks it out of place. The critic picks the new one (blue), and it's done 20 steps later.*

## Motivation

A [diffusion policy](https://arxiv.org/abs/2303.04137) plans a short sequence of actions, runs the first few, then plans again. How often it replans is usually a fixed number, so every moment gets treated the same.

But they aren't the same. We froze a robot at 150 moments and played out both options, replan or carry on. On average it made no clear difference. At single moments it could save or cost more than 100 steps.

So the question is whether a robot can learn to tell those moments apart.

## Results

Task: [Push-T](https://github.com/huggingface/gym-pusht), pushing a T-shaped block onto a target. Tested once on 500 starting layouts that were not used for anything else, 2 attempts each.

| When to replan | Solved within 300 steps | Median steps |
|---|---|---|
| On a timer (best of every 4, 6 or 8 steps) | 77.8% | 186 |
| When the policy is uncertain | 75.7% | 192 |
| Critic: keep the plan or take a new one | 91.3% | 150 |
| **Critic: pick the best of several plans** | **92.8%** | **145** |

It holds for a second policy too, trained separately on 186 of the 206 demonstrations and with its own critic: 80.3% to 95.4%.

Getting close is easy for all of them. The critic pays off at the end, where precision matters:

<img src="assets/finish_line.png" width="640" alt="Share of attempts solved, by how much of the target has to be covered">

## How it works

The policy only learned to copy what a person would do next. It doesn't know how things turn out, so a second small network, the critic, learns that part:

1. **Train the policy** on 206 human demonstrations
2. **Let it practise** on 8,000 other layouts and record everything, failures included
3. **Train the critic** on those recordings: *if I follow this plan, how many steps until I'm done?*
4. **Decide**: every 4 steps, compare the current plan with new ones and follow the one with the fewest predicted steps left

The policy itself is never changed.

## Usage

Needs Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/tjoab/rethink.git && cd rethink
uv sync
```

### Try it without training

Downloads the trained models from [Hugging Face](https://huggingface.co/tjoab/rethink-pusht) (70 MB) and compares the critic with a timer. Takes about 2 minutes on an M4 Pro:

```bash
uv run hf download tjoab/rethink-pusht policy.pt critic.pt --local-dir runs/main_policy

uv run python -m rethink.evaluate --policy runs/main_policy/policy.pt --critic runs/main_policy/critic.pt \
    --rules timer:replan_every=8 critic:new_plans=8
```

### Train it yourself

```bash
# 1. train the policy (~3 h on an M4 Pro)
uv run python -m rethink.policy.train --config configs/policy_all_206_demos.json

# 2. let it practise (~8 min)
uv run python -m rethink.critic.practice_data --policy runs/<run>/last.pt

# 3. train the critic (~5 min)
uv run python -m rethink.critic.train --practice runs/<run>/practice --out runs/<run>/critic.pt

# 4. compare rules on the same layouts and noise
uv run python -m rethink.evaluate --policy runs/<run>/last.pt --critic runs/<run>/critic.pt \
    --rules timer:replan_every=8 critic:new_plans=1 critic:new_plans=8
```

### Watch it

`evaluate` records every rollout, so you can turn any of them into a video:

```bash
uv run python -m rethink.rollout.render --traces <one>.npz <another>.npz \
    --labels "timer" "critic" --zoom --out comparison.mp4
```

### Add your own rule

Have another idea for when to replan? It takes one small class in [`rules.py`](src/rethink/rules.py), and `evaluate` can compare it with the rest.

## Experiments

The story in three notebooks. Their results are included, so they open and run without training anything.

| Notebook | Question |
|---|---|
| [`01_when_does_replanning_matter`](experiments/01_when_does_replanning_matter.ipynb) | Is replanning worth the same at every moment? |
| [`02_what_does_the_critic_see`](experiments/02_what_does_the_critic_see.ipynb) | Does the critic get single decisions right? |
| [`03_does_it_work`](experiments/03_does_it_work.ipynb) | Does it add up over full episodes? |

## Repo layout

```
assets/               images for this page
configs/              settings for training the policy
experiments/          the notebooks and their saved results
src/rethink/
├── policy/           diffusion policy: data, network, diffusion, training
├── critic/           practice data, network, training
├── rollout/          simulator, recordings, statistics, videos
├── rules.py          when to replan: timer, uncertainty, critic
├── evaluate.py       compares rules on the same layouts and noise
└── seeds.py          which layouts are for building, practice and testing
```

## Related work

- [Diffusion Policy](https://arxiv.org/abs/2303.04137) (Chi et al., 2023), which this reimplements from scratch for keypoint observations
- [gym-pusht](https://github.com/huggingface/gym-pusht) and [LeRobot](https://github.com/huggingface/lerobot) for the simulator and the demonstrations
- Others who let a robot decide when to replan: from the policy's own uncertainty ([DVAC](https://arxiv.org/abs/2606.03847)), or learned ([DEHP](https://dehp-chunking.github.io/), [BCP](https://arxiv.org/abs/2608.03483))

## License

[MIT](LICENSE)
