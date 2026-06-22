"""
The most atomic way to train and run inference for a Mamba-2 in pure, dependency-free Python.
This file is the complete algorithm.
Everything else is just efficiency.

Inspired by @karpathy's microgpt.py. Same scaffold (Value autograd, Adam, names dataset),
but the Transformer is replaced by the Mamba-2 selective state space model (SSD form):

  - no attention, no KV cache  -> a linear recurrence over a fixed-size hidden state
  - no position embeddings      -> order is carried by the recurrence itself
  - scalar A per head           -> the Mamba-2 "state space duality" simplification
  - input-dependent B, C, dt    -> selectivity (the model chooses what to remember)
  - a causal depthwise conv      -> Mamba's signature local mixing, with a streaming conv cache

The recurrence (per head, hidden state H of shape [head_dim, d_state]):
  a_t      = exp(dt_t * A)                          # scalar decay, A < 0
  H_t      = a_t * H_{t-1} + (dt_t * x_t) (x) B_t   # outer product writes input into state
  y_t      = H_t @ C_t  +  D * x_t                  # read out of state + skip
"""

import os       # os.path.exists
import sys       # sys.setrecursionlimit (the recurrence makes a long, deep graph)
import math     # math.log, math.exp
import random   # random.seed, random.choices, random.gauss, random.shuffle, random.uniform
random.seed(42) # Let there be order among chaos
sys.setrecursionlimit(1_000_000) # the backward topo-sort recurses along the whole sequence

# Let there be a Dataset `docs`: list[str] of documents (e.g. a list of names)
if not os.path.exists('input.txt'):
    import urllib.request
    names_url = 'https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt'
    urllib.request.urlretrieve(names_url, 'input.txt')
docs = [line.strip() for line in open('input.txt') if line.strip()]
random.shuffle(docs)
print(f"num docs: {len(docs)}")

# Let there be a Tokenizer to translate strings to sequences of integers ("tokens") and back
uchars = sorted(set(''.join(docs))) # unique characters in the dataset become token ids 0..n-1
BOS = len(uchars) # token id for a special Beginning of Sequence (BOS) token
vocab_size = len(uchars) + 1 # total number of unique tokens, +1 is for BOS
print(f"vocab size: {vocab_size}")

# Let there be Autograd to recursively apply the chain rule through a computation graph
class Value:
    __slots__ = ('data', 'grad', '_children', '_local_grads') # Python optimization for memory usage

    def __init__(self, data, children=(), local_grads=()):
        self.data = data                # scalar value of this node calculated during forward pass
        self.grad = 0                   # derivative of the loss w.r.t. this node, calculated in backward pass
        self._children = children       # children of this node in the computation graph
        self._local_grads = local_grads # local derivative of this node w.r.t. its children

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, other): return Value(self.data**other, (self,), (other * self.data**(other-1),))
    def log(self): return Value(math.log(self.data), (self,), (1/self.data,))
    def exp(self): return Value(math.exp(self.data), (self,), (math.exp(self.data),))
    def relu(self): return Value(max(0, self.data), (self,), (float(self.data > 0),))
    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * other**-1
    def __rtruediv__(self, other): return other * self**-1

    def backward(self):
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad = 1
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad

# A few smooth nonlinearities Mamba needs, composed from the primitives above
def sigmoid(x): return (1 + (-x).exp()) ** -1   # 1 / (1 + e^-x)
def silu(x):    return x * sigmoid(x)            # x * sigmoid(x), the "swish" gate
def softplus(x): return (1 + x.exp()).log()      # log(1 + e^x), keeps dt positive

# Initialize the parameters, to store the knowledge of the model
n_layer = 2      # depth of the network (number of Mamba blocks)
n_embd = 24      # width of the network (model/residual-stream dimension)
expand = 2       # inner expansion factor; the SSM operates in this wider space
d_inner = expand * n_embd # width inside the block
n_head = 6       # number of SSM heads (each head is an independent little state machine)
head_dim = d_inner // n_head # channels handled by each head
d_state = 12     # size of each head's hidden state (the "memory")
d_conv = 4       # kernel size of the short causal depthwise conv

conv_channels = d_inner + 2 * d_state  # the conv mixes x, B and C over time
d_in_proj = 2 * d_inner + 2 * d_state + n_head # produces [z, x, B, C, dt] in one matmul

matrix = lambda nout, nin, std=0.08: [[Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)]
def inv_softplus(y): return math.log(math.exp(y) - 1) # init dt_bias so softplus(dt_bias) ~ desired dt

state_dict = {'wte': matrix(vocab_size, n_embd), 'lm_head': matrix(vocab_size, n_embd)}
for i in range(n_layer):
    state_dict[f'layer{i}.in_proj']   = matrix(d_in_proj, n_embd)
    state_dict[f'layer{i}.out_proj']  = matrix(n_embd, d_inner)
    state_dict[f'layer{i}.conv_w']    = matrix(conv_channels, d_conv) # depthwise: one length-d_conv filter per channel
    state_dict[f'layer{i}.conv_b']    = [[Value(0.0) for _ in range(conv_channels)]]
    # A is one scalar per head; we store log of its magnitude so A = -exp(A_log) stays negative (stable decay)
    state_dict[f'layer{i}.A_log']     = [[Value(math.log(random.uniform(1, 16))) for _ in range(n_head)]]
    state_dict[f'layer{i}.D']         = [[Value(1.0) for _ in range(n_head)]] # per-head skip connection
    state_dict[f'layer{i}.dt_bias']   = [[Value(inv_softplus(random.uniform(0.001, 0.1))) for _ in range(n_head)]]
params = [p for mat in state_dict.values() for row in mat for p in row] # flatten params into a single list[Value]
print(f"num params: {len(params)}")

# Define the model architecture: a function mapping a token (and the running state) to logits over what comes next
def linear(x, w):
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]

def softmax(logits):
    max_val = max(val.data for val in logits)
    exps = [(val - max_val).exp() for val in logits]
    total = sum(exps)
    return [e / total for e in exps]

def rmsnorm(x):
    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    return [xi * scale for xi in x]

# `ssm_states[li][h]` is a head's hidden state H (head_dim x d_state); `conv_states[li]` is the recent conv window.
# Both are fixed-size and carried across time steps -- this is the whole point of an SSM: O(1) state, not a cache.
def mamba(token_id, ssm_states, conv_states):
    x = state_dict['wte'][token_id]  # token embedding -- note: NO position embedding, the recurrence handles order

    for li in range(n_layer):
        x_residual = x
        x = rmsnorm(x)
        proj = linear(x, state_dict[f'layer{li}.in_proj'])
        z   = proj[:d_inner]                                    # gate branch (SiLU later)
        xBC = proj[d_inner:d_inner + conv_channels]             # goes through the conv, then splits into x, B, C
        dt  = proj[d_inner + conv_channels:]                    # per-head step size (selectivity)

        # 1) Short causal depthwise convolution over (x, B, C), left-padded with zeros so it can only see the past
        recent = conv_states[li][-(d_conv - 1):] if d_conv > 1 else []
        window = [[0.0] * conv_channels] * (d_conv - 1 - len(recent)) + recent + [xBC]
        conv_w, conv_b = state_dict[f'layer{li}.conv_w'], state_dict[f'layer{li}.conv_b'][0]
        xBC = [silu(conv_b[c] + sum(conv_w[c][k] * window[k][c] for k in range(d_conv))) for c in range(conv_channels)]
        conv_states[li] = (conv_states[li] + [proj[d_inner:d_inner + conv_channels]])[-(d_conv - 1):]

        xs = xBC[:d_inner]                       # the SSM input (split across heads)
        B  = xBC[d_inner:d_inner + d_state]      # input gate, shared across heads
        C  = xBC[d_inner + d_state:]             # output gate, shared across heads

        # 2) Selective state space recurrence, independently per head
        A_log, D, dt_bias = (state_dict[f'layer{li}.A_log'][0], state_dict[f'layer{li}.D'][0], state_dict[f'layer{li}.dt_bias'][0])
        y = [None] * d_inner
        for h in range(n_head):
            dt_h = softplus(dt[h] + dt_bias[h])              # positive step size
            a_h = (dt_h * (-A_log[h].exp())).exp()           # scalar decay a = exp(dt * A), A = -exp(A_log)
            H = ssm_states[li][h]                            # this head's memory, head_dim x d_state
            for p in range(head_dim):
                xp = xs[h * head_dim + p]
                H[p] = [a_h * H[p][n] + (dt_h * xp) * B[n] for n in range(d_state)]   # decay old + write new
                y[h * head_dim + p] = sum(H[p][n] * C[n] for n in range(d_state)) + D[h] * xp  # read + skip

        # 3) Gate, normalize, project back down, and add the residual
        y = rmsnorm([yi * silu(zi) for yi, zi in zip(y, z)])
        x = [a + b for a, b in zip(linear(y, state_dict[f'layer{li}.out_proj']), x_residual)]

    logits = linear(rmsnorm(x), state_dict['lm_head'])
    return logits

# fresh, zeroed state for one sequence: a hidden state per (layer, head) and an empty conv window per layer
def init_state():
    ssm = [[[[0.0] * d_state for _ in range(head_dim)] for _ in range(n_head)] for _ in range(n_layer)]
    conv = [[] for _ in range(n_layer)]
    return ssm, conv

# Let there be Adam, the blessed optimizer and its buffers
learning_rate, beta1, beta2, eps_adam = 0.01, 0.85, 0.99, 1e-8
m = [0.0] * len(params) # first moment buffer
v = [0.0] * len(params) # second moment buffer

# Repeat in sequence
num_steps = 1000 # number of training steps
for step in range(num_steps):

    # Take single document, tokenize it, surround it with BOS special token on both sides
    doc = docs[step % len(docs)]
    tokens = [BOS] + [uchars.index(ch) for ch in doc] + [BOS]
    n = len(tokens) - 1 # no context window: the recurrence remembers everything

    # Forward the token sequence through the model, threading the state and building the computation graph to the loss
    ssm_states, conv_states = init_state()
    losses = []
    for pos_id in range(n):
        token_id, target_id = tokens[pos_id], tokens[pos_id + 1]
        logits = mamba(token_id, ssm_states, conv_states)
        probs = softmax(logits)
        loss_t = -probs[target_id].log()
        losses.append(loss_t)
    loss = (1 / n) * sum(losses) # final average loss over the document sequence. May yours be low.

    # Backward the loss, calculating the gradients with respect to all model parameters
    loss.backward()

    # Adam optimizer update: update the model parameters based on the corresponding gradients
    lr_t = learning_rate * (1 - step / num_steps) # linear learning rate decay
    for i, p in enumerate(params):
        m[i] = beta1 * m[i] + (1 - beta1) * p.grad
        v[i] = beta2 * v[i] + (1 - beta2) * p.grad ** 2
        m_hat = m[i] / (1 - beta1 ** (step + 1))
        v_hat = v[i] / (1 - beta2 ** (step + 1))
        p.data -= lr_t * m_hat / (v_hat ** 0.5 + eps_adam)
        p.grad = 0

    print(f"step {step+1:4d} / {num_steps:4d} | loss {loss.data:.4f}", end='\r')

# Inference: may the model babble back to us
max_new_tokens = 16 # no hard context limit; we just stop generating after this many characters
temperature = 0.5   # in (0, 1], control the "creativity" of generated text, low to high
print("\n--- inference (new, hallucinated names) ---")
for sample_idx in range(20):
    ssm_states, conv_states = init_state()
    token_id = BOS
    sample = []
    for _ in range(max_new_tokens):
        logits = mamba(token_id, ssm_states, conv_states)
        probs = softmax([l / temperature for l in logits])
        token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]
        if token_id == BOS:
            break
        sample.append(uchars[token_id])
    print(f"sample {sample_idx+1:2d}: {''.join(sample)}")
