# Build your own micrograd

Learn how neural networks learn: derivatives, autograd, backpropagation and training loops.

**13 stages · Python**

**[Start building →](https://cs-crafters.github.io/build-your-own-micrograd/)**

## What you'll build

This challenge follows Andrej Karpathy's lecture
[The spelled-out intro to neural networks and backpropagation](https://www.youtube.com/watch?v=VMj-3S1tku0).

You'll build [micrograd](https://github.com/karpathy/micrograd) from scratch: a tiny autograd
engine and a neural network library on top of it. By the last stage, your network learns to
classify data with ≥ 95% accuracy.

Each stage is checked against Karpathy's reference implementation: every value and gradient
must match.

## Stages

1. [Derivative of a function with one input](stages/01-derivative.md)
2. [Derivatives of a function with multiple inputs](stages/02-partials.md)
3. [The Value object (forward pass)](stages/03-value-forward.md)
4. [Backpropagation by hand](stages/04-manual-backprop.md)
5. [A neuron, tanh, and backprop through it by hand](stages/05-neuron-tanh.md)
6. [A `_backward` for each operation](stages/06-local-backward.md)
7. [`backward()` for a whole graph](stages/07-backward.md)
8. [The bug when a node is used more than once](stages/08-grad-accumulation.md)
9. [More operations](stages/09-more-ops.md)
10. [Neuron, Layer, MLP](stages/10-mlp.md)
11. [Loss and the training loop](stages/11-training-loop.md)
12. [ReLU and the repo's `nn.py`](stages/12-relu-module.md)
13. [Final boss: classify the moons](stages/13-moons.md)

## How it works

1. **Fork** [this repo](https://github.com/cs-crafters/build-your-own-micrograd/fork) and turn
   on GitHub Pages (Settings → Pages → branch `main`, folder `/`). Your fork gets its own
   progress page.

2. **Clone** your fork:

   ```sh
   git clone https://github.com/<you>/build-your-own-micrograd.git
   cd build-your-own-micrograd
   ```

3. **Run the tests.** Stage 01 fails until you write it:

   ```sh
   pip install -r requirements.txt
   ./grad test
   ```

4. **Build.** Each stage gives you a segment of the video and one piece to write. Read it at
   `https://<you>.github.io/build-your-own-micrograd/` or with `./grad show`. Once the tests
   pass, `./grad submit` commits, pushes and unlocks the next stage.

Finish stage 13 and your page becomes a certificate you can share.

---

Prefer offline? Skip the fork: clone this repo and run `./grad site` to open the same page
locally. All commands: `./grad help`.
