import fent as nn
import numpy as np
import os
import tempfile

# finite difference check of each layer's hand derived backward pass.
# loss is L = sum(r * y) for a fixed random r, so dL/dy = r.
# input grads come from backward(r, 0.0) (lr = 0 leaves weights untouched).
# weight grads come from backward(r, 1.0): the SGD step moves theta by exactly -grad,
# and theta is read/written through Model.save/Model.load.

EPS = 1e-5
TOL = 1e-6
N_WEIGHT_SAMPLES = 20

rng = np.random.default_rng(0)
tmp_path = os.path.join(tempfile.mkdtemp(), "params.bin")
results = []


def rel_err(a, n):
    a, n = np.asarray(a), np.asarray(n)
    denom = np.linalg.norm(a) + np.linalg.norm(n)
    return 0.0 if denom == 0 else np.linalg.norm(a - n) / denom


def report(name, err):
    ok = err < TOL
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name:<40} rel err {err:.2e}")


def get_params(model):
    model.save(tmp_path)
    return np.fromfile(tmp_path, dtype=np.float64)


def set_params(model, theta):
    theta.tofile(tmp_path)
    model.load(tmp_path)


def check(name, layer, x, context=None):
    model = nn.Model()
    model.add(layer)

    def loss(x_in):
        return float(np.dot(r, model.forward(list(x_in))))

    r = rng.standard_normal(len(model.forward(list(x))))

    # input grad
    if name != "Embedding":
        loss(x)
        analytic = np.array(layer.backward(list(r), 0.0))
        numeric = np.zeros(len(x))
        for i in range(len(x)):
            xp, xm = x.copy(), x.copy()
            xp[i] += EPS
            xm[i] -= EPS
            numeric[i] = (loss(xp) - loss(xm)) / (2 * EPS)
        report(f"{name} dX", rel_err(analytic, numeric))

    # context grad (cross attention only)
    if context is not None:
        ctx, seq_len = context
        loss(x)
        layer.backward(list(r), 0.0)
        analytic = np.array(layer.get_context_gradient())
        numeric = np.zeros(len(ctx))
        for i in range(len(ctx)):
            cp, cm = ctx.copy(), ctx.copy()
            cp[i] += EPS
            layer.set_context(list(cp), seq_len)
            lp = float(np.dot(r, model.forward(list(x))))
            cm[i] -= EPS
            layer.set_context(list(cm), seq_len)
            lm = float(np.dot(r, model.forward(list(x))))
            numeric[i] = (lp - lm) / (2 * EPS)
        layer.set_context(list(ctx), seq_len)
        report(f"{name} dContext", rel_err(analytic, numeric))

    # weight grads
    theta0 = get_params(model)
    if len(theta0) == 0:
        return
    loss(x)
    model.backward(list(r), 1.0)
    analytic_all = theta0 - get_params(model)
    set_params(model, theta0)

    idx = rng.choice(len(theta0), min(N_WEIGHT_SAMPLES, len(theta0)), replace=False)
    numeric = np.zeros(len(idx))
    for k, i in enumerate(idx):
        tp, tm = theta0.copy(), theta0.copy()
        tp[i] += EPS
        tm[i] -= EPS
        set_params(model, tp)
        lp = loss(x)
        set_params(model, tm)
        lm = loss(x)
        numeric[k] = (lp - lm) / (2 * EPS)
    set_params(model, theta0)
    report(f"{name} dW ({len(idx)} sampled)", rel_err(analytic_all[idx], numeric))


def randn(n):
    return rng.standard_normal(n)


check("Linear", nn.Linear(7, 5), randn(7))
check("ReLU", nn.ReLU(), randn(10))
check("Tanh", nn.Tanh(), randn(10))
check("Conv2D", nn.Conv2D(2, 6, 6, 3, 3), randn(2 * 6 * 6))
check("MaxPool2D", nn.MaxPool2D(2, 6, 6, 2), randn(2 * 6 * 6))
check("Embedding", nn.Embedding(10, 4), np.array([3.0, 7.0, 3.0, 1.0]))

check("RNN (5 steps, last h)", nn.RNN(4, 6), randn(5 * 4))
check("RNN (5 steps, all h)", nn.RNN(4, 6, True), randn(5 * 4))
check("LSTM (5 steps, last h)", nn.LSTM(4, 6), randn(5 * 4))
check("LSTM (5 steps, all h)", nn.LSTM(4, 6, True), randn(5 * 4))

check("SelfAttention", nn.SelfAttention(6, 6, 3), randn(5 * 6))

ctx_len, ctx_dim = 4, 5
ctx = randn(ctx_len * ctx_dim)
cross = nn.CrossAttention(6, ctx_dim, 4, 3)
cross.set_context(list(ctx), ctx_len)
check("CrossAttention", cross, randn(3 * 6), context=(ctx, ctx_len))

print(f"\n{sum(results)}/{len(results)} passed")
