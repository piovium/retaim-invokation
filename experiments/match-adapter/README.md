# Match-local adapters: V7 research handoff

**Draft for the repository owner.** The owner decides whether to continue,
revise, port or stop this experiment. It is not a proposed default for the bot.
`results.py` reproduces the historical score comparison with just NumPy.
The runnable experiment here is the final terminal-MC variant. Earlier ExIt
and history-only runs are comparison data, not additional training modes.

## Run from the repository root

Tested on Linux x86-64, Python 3.12, PyTorch 2.7.1+cu128, Rust 1.100.1 and
Node 26.12.1. Use an environment with NumPy, safetensors and PyTorch. The
simulator and network are pinned to `ec436c70e822c9275802e5aa34f35afa55e6865c`:
V7 has 2,436 actor features, incompatible with the current 2,448-feature model.
Use a full clone containing that commit. The build creates an ignored detached
worktree under `runs/adapter-v7`, exposes V7's belief sampler there, and isolates
the historical PyO3 crate from the enclosing Cargo workspace. Reruns verify the
patch against that commit. Neither the production workspace nor vendor is patched.

```bash
exp=experiments/match-adapter
python "$exp/results.py"
python -m unittest discover -s "$exp"
bash "$exp/build.sh"
npm install --prefix "$exp" --no-save --package-lock=false @gi-tcg/core@0.23.0 @gi-tcg/data@0.23.0
gh release download weights/v7.0-gi7.3-bw-d384-l6-final-1317m \
  -R piovium/retaim-invokation -D runs/adapter-weights \
  -p pt_bw_d384_l6_v7_final.ema.safetensors -p golden_v7_final.safetensors
python "$exp/run.py" --weights runs/adapter-weights --output runs/adapter-smoke \
  --pairs 2 --worlds 8 --stride 10
python "$exp/run.py" --weights runs/adapter-weights --output runs/adapter-full \
  --pairs 64 --worlds 24 --stride 5 --seconds 15
```

The runner verifies SHA-256 and golden outputs before any games. Use a new
output directory each time. `plan.json` contains fixtures, indices and seeds;
`results.jsonl` stores one matched triple per seat order; `summary.json` reports
points (win 1, draw 0.5), changes and a stratified matchup bootstrap. CPU mode
(`--device cpu`) is intended for debugging; timeouts can change the experiment.
The handoff runner serializes matches, whereas the original campaign shared
one CUDA Graph server across five workers. Timing and numerical ties can differ.

## Information boundary and algorithm

The official 7.3 referee sends seat-specific protobuf messages. The opponent
Action request provides a timing signal only. The learner receives its own
`ShadowSession`, public evidence and an independent branch seed. It never
receives the opponent's actual request contents, response, private deck, game
seed or internal referee state. Each simulated actor sees its own observation.

1. Sample 24 worlds with the pinned Bayesian pool, public evidence and neutral
   belief logits. Advance frozen greedy V7 up to eight decisions to a nontrivial
   own Action. Fork each world, preserving RNG, for the top two legal actions
   and a uniform third action outside them when available. Finish with frozen
   greedy V7 on both sides. Reject incomplete candidate sets at 320 steps.
2. Reserve every fourth eligible world for gating. Store at most 256 training
   roots. The learner sees normalized frozen 384-dimensional actor context.
   A zero-initialized linear policy residual shares rows by token, action type
   and positional target index, clips corrections to ±1.5 and reapplies legality.
   A separate residual (±0.4) estimates the greedy terminal return, clipped
   to [-1, 1]. It weights training examples; it does not replace search values.
3. For candidate return `z` and greedy return `g`, rank with signed logistic
   loss on the candidate-minus-greedy log probability. Weight by
   `abs(z-g) * (1 + 0.5 * abs(z-stopgrad(V)))`. Add 0.5 × value MSE and
   0.8 × KL(base || adapted). Use 12 CPU SGD updates per batch at 0.35/0.05
   policy/value learning rates, clipping joint gradient norm to 1.
4. Publish policy only if held-out conditional expected return over the **tested
   candidates** improves by >1e-5 and KL <0.04. Publish value independently
   on lower held-out MSE. Roll back otherwise. Reset everything per game.

This is synchronous offline measurement. The budget is cooperative: an in-flight
inference call cannot be preempted. Late updates are rejected and a window of
25 seconds or more aborts the run. A live version would need cancellable work,
immutable published snapshots, and search-cache invalidation.

## Evaluation limits

The cold stratum uses low **configured sampling mass**, not measured training
counts or proof of novelty. The same seed is used for both seat assignments
and all three arms: frozen vs frozen, A-only adaptation and B-only adaptation.
The two comparisons share one baseline. Bootstrap whole matchups within strata.
The first four matchups informed tuning. The validation gate is a conditional
proxy on correlated worlds, not a paired full-policy test. Neither the observed
score differences nor gate acceptance rates establish playing-strength gains.
