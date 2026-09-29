import fent as nn
import random
import time

# times forward + backward on random data, using the architectures from cnn.py, attn.py, crossattn.py

random.seed(0)
LR = 1e-6


def bench(name, step, iters):
    step()
    start = time.perf_counter()
    for _ in range(iters):
        step()
    ms = (time.perf_counter() - start) / iters * 1000
    print(f"{name:<16} {ms:9.3f} ms/iter")


cnn = nn.Model()
cnn.add(nn.Conv2D(1, 28, 28, 64, 7))
cnn.add(nn.ReLU())
cnn.add(nn.MaxPool2D(64, 22, 22, 2))
cnn.add(nn.Conv2D(64, 11, 11, 128, 3))
cnn.add(nn.ReLU())
cnn.add(nn.MaxPool2D(128, 9, 9, 2))
cnn.add(nn.Conv2D(128, 4, 4, 256, 3))
cnn.add(nn.ReLU())
cnn.add(nn.MaxPool2D(256, 2, 2, 2))
cnn.add(nn.Linear(256, 256))
cnn.add(nn.ReLU())
cnn.add(nn.Linear(256, 128))
cnn.add(nn.ReLU())
cnn.add(nn.Linear(128, 64))
cnn.add(nn.ReLU())
cnn.add(nn.Linear(64, 10))
img = [random.random() for _ in range(28 * 28)]
target = [0.0] * 10
target[3] = 1.0


def cnn_step():
    logits = cnn.forward(img)
    cnn.backward(nn.Loss.cross_entropy_gradient(logits, target), LR)


seq_len, emb_dim, head_dim, rank_dim = 8, 64, 64, 16
attn = nn.SelfAttention(emb_dim, head_dim, rank_dim)
x_emb = [random.gauss(0, 1) for _ in range(seq_len * emb_dim)]
g_attn = [random.gauss(0, 1) for _ in range(seq_len * head_dim)]


def attn_step():
    attn.forward(x_emb)
    attn.backward(g_attn, LR)


ctx_len, ctx_dim = 49, 256
cross = nn.CrossAttention(emb_dim, ctx_dim, head_dim, rank_dim)
ctx = [random.uniform(-0.1, 0.1) for _ in range(ctx_len * ctx_dim)]


def cross_step():
    cross.set_context(ctx, ctx_len)
    cross.forward(x_emb)
    cross.backward(g_attn, LR)


rnn = nn.RNN(16, 64)
rnn_x = [random.gauss(0, 1) for _ in range(16)]
rnn_g = [random.gauss(0, 1) for _ in range(64)]


def rnn_step():
    rnn.reset_states()
    for _ in range(8):
        rnn.forward(rnn_x)
    rnn.backward(rnn_g, LR)


bench("cnn (cnn.py)", cnn_step, 20)
bench("SelfAttention", attn_step, 500)
bench("CrossAttention", cross_step, 200)
bench("RNN (8 steps)", rnn_step, 500)
