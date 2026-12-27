# Stage 13: Final boss — classify the moons

**Watch:** 2:21:10 – 2:25:20 — https://www.youtube.com/watch?v=VMj-3S1tku0&t=8470s
(real stuff: diving into PyTorch, finding their backward pass for tanh; conclusion)

Read along: [`demo.ipynb` in the micrograd repo](https://github.com/karpathy/micrograd/blob/master/demo.ipynb), the notebook Karpathy walks through at 2:19:01.

## Task

Train a classifier, with your own micrograd, that tells apart two interleaving moons.

### The moons dataset

Two interleaving half-circles in 2D, a classic toy problem (scikit-learn's `make_moons`,
which [`demo.ipynb`](https://github.com/karpathy/micrograd/blob/master/demo.ipynb) uses). Each point `[x0, x1]` has a label:

```
         ○ ○ ○ ○
      ○           ○                ○  upper moon, label -1
    ○       ● ●     ○              ●  lower moon, label +1
   ○      ●     ●    ○       ●
          ●       ●   ○     ●
                   ● ●  ○ ● ●
```

The upper arc opens downward, the lower one opens upward and is shifted right, so each moon's
tip pokes into the other's hollow. Every point is jittered with a little noise (`0.1`), so
the two moons almost touch.

### Why it's hard

- **No straight line separates them.** The best straight line still gets about one point
  in ten wrong (around 89% accuracy, short of the 95% you need). You need a curved boundary,
  which is exactly what hidden layers with a non-linearity give you (see stage 10's
  "Why a non-linearity?").
- **The test uses points you never saw.** The grader trains on 100 points, then measures
  accuracy on 200 new ones. A boundary that weaves around every training point, noise
  included, can score 100% on those and still miss new points near the gap. You need a
  boundary that follows the *shape* of the moons, not the individual points.
- **micrograd is slow.** Every number is a Python object, so one step over 100 points with a
  `[16, 16, 1]` network builds a graph of tens of thousands of nodes. About 100 steps is
  practical; thousands aren't (the test allows 5 minutes).

### What to write

In `solution/micrograd/train.py`:

```python
def train_moons(X, y):
    """X: list of [x0, x1] points (two interleaving half-moons), y: list of labels -1 / +1.
    Train a classifier with your micrograd and return it.
    The returned model is called as model([x0, x1]) -> Value; score > 0 means class +1."""
```

### An approach that works

How you train it is up to you: architecture, loss, learning rate, number of steps.
[`demo.ipynb`](https://github.com/karpathy/micrograd/blob/master/demo.ipynb)'s recipe works, and here's why each piece is there:
- **`MLP(2, [16, 16, 1], act='relu')`**: two hidden layers give enough bends for the curved
  boundary. The linear last layer outputs a score, and its sign is the class.
- **Max-margin loss `relu(1 - y*score)`, averaged over the data**: a point costs nothing once
  it's on the right side *and* at least 1 away from the boundary, so training focuses on the
  points that are wrong or too close. That margin keeps the boundary away from both moons,
  which helps on new points. Squared error against the ±1 labels with tanh also works, just
  less directly.
- **L2 regularisation `1e-4 * sum(p*p)`**: keeps the weights small, so the boundary stays
  smooth instead of wiggling around noisy points.
- **100 steps, with the learning rate decaying from 1.0 to 0.1**: big steps first to find
  the rough shape, small steps at the end to settle without bouncing.

Print the loss and training accuracy every few steps. If you're stuck below 95%, check that
the last layer is linear (stage 12), then try more steps or a smaller final learning rate.

## SGD vs gradient descent

Karpathy calls the update "stochastic gradient descent" (SGD) but never explains it.

The update rule is the same either way, `p.data -= lr * p.grad`. What changes is which examples
the loss, and so the gradient, is computed on:

| | each step uses | the gradient is |
|---|---|---|
| gradient descent | all the training examples | exact, but each step is expensive |
| SGD (mini-batch) | a random batch of examples | a noisy estimate, but each step is cheap |

With huge datasets, many cheap noisy steps beat a few exact ones. The lecture's loop and
`demo.ipynb` both train on all the data every step, so they're really full-batch gradient
descent. With 100 points, that's fine here too.

- Andrew Ng compares the two in 11 minutes: [Understanding Mini-Batch Gradient Descent](https://youtu.be/-_4Zi8fCZO4)

## Checks
- trained on 100 noisy moon points, the model must reach **≥ 95% accuracy on 200 new points**
  from the same distribution
- time limit 300 s (pure-Python autograd is slow; the demo setup takes about a minute)

<!-- Quiz: the video pauses at each `at:` and asks; `reveal:` is where Karpathy answers. -->

```quiz
at: 2:22:50
reveal: 2:23:05
q: Deep inside PyTorch's tanh backward kernel, what formula should you expect to find?
- grad · (1 − t²), where t is tanh's output (correct)
- grad · t
- grad · eᵗ
why: It's the same local derivative you wrote in stage 6. Production code just has more types and devices.
```
