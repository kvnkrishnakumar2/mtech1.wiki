```
[ESA_Model_Question_Paper_DL_RL_solved.html](https://github.com/user-attachments/files/35212157/ESA_Model_Question_Paper_DL_RL_solved.html)
[DLRL Exam Q&A – Sections A, B, C.html](https://github.com/user-attachments/files/35212160/DLRL.Exam.Q.A.Sections.A.B.C.html)
```

```
# DLRL - all coding answers in ONE cell (Keras/TensorFlow)
# Run the question you need; each section is independent. Re-run imports if a section fails.

# ======================================================================
# B1. DNN on MNIST (Dense only, ≥3 hidden layers, Adam)
# ======================================================================
import numpy as np, matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical

# 1. Load, flatten, normalise, one-hot (5)
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train.reshape(-1, 784).astype('float32') / 255.0
x_test  = x_test.reshape(-1, 784).astype('float32') / 255.0
y_train_oh = to_categorical(y_train, 10); y_test_oh = to_categorical(y_test, 10)

# 2. Build DNN (5)
model = Sequential([Input(shape=(784,)),
    Dense(256, activation='relu'), Dense(128, activation='relu'),
    Dense(64, activation='relu'),  Dense(10, activation='softmax')])
model.summary()

# 3. Compile and fit (5)
model.compile(optimizer=Adam(), loss='categorical_crossentropy', metrics=['accuracy'])
hist = model.fit(x_train, y_train_oh, epochs=10, batch_size=64, validation_split=0.2)

# 4. Evaluate, plot, predict 3 random images (5)
loss, acc = model.evaluate(x_test, y_test_oh, verbose=0); print("Test accuracy:", acc)
plt.plot(hist.history['accuracy'], label='train'); plt.plot(hist.history['val_accuracy'], label='val')
plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.legend(); plt.show()
for i, idx in enumerate(np.random.choice(len(x_test), 3, replace=False)):
    pred = np.argmax(model.predict(x_test[idx:idx+1], verbose=0))
    plt.subplot(1, 3, i+1); plt.imshow(x_test[idx].reshape(28, 28), cmap='gray')
    plt.title(f"True {y_test[idx]} / Pred {pred}"); plt.axis('off')
plt.show()

# ======================================================================
# B2. Regularisation and tuning: Dropout, BatchNorm, learning rate, EarlyStopping
# ======================================================================
from tensorflow.keras.layers import Dropout, BatchNormalization, Activation
from tensorflow.keras.callbacks import EarlyStopping

def build(dropout=0.0, bn=False, lr=0.001):
    m = Sequential([Input(shape=(784,))])
    for units in (256, 128, 64):
        if bn:                                   # BN before activation
            m.add(Dense(units)); m.add(BatchNormalization()); m.add(Activation('relu'))
        else:
            m.add(Dense(units, activation='relu'))
        if dropout: m.add(Dropout(dropout))
    m.add(Dense(10, activation='softmax'))
    m.compile(Adam(lr), 'categorical_crossentropy', metrics=['accuracy'])
    return m

def run(name, model, epochs=10, cb=None):
    h = model.fit(x_train, y_train_oh, epochs=epochs, batch_size=64,
                  validation_split=0.2, callbacks=cb, verbose=0)
    acc = model.evaluate(x_test, y_test_oh, verbose=0)[1]
    print(f"{name}: val={h.history['val_accuracy'][-1]:.4f} test={acc:.4f}"); return h, acc

# 1. Dropout 0.3 vs baseline (5)    2. BatchNorm (5)
run("Baseline", build());  run("Dropout 0.3", build(dropout=0.3));  run("BatchNorm", build(bn=True))
# 3. Learning-rate experiment (5)
for lr in (0.01, 0.001, 0.0001): run(f"lr={lr}", build(bn=True, lr=lr))
# 4. EarlyStopping with best config (5)
es = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
best = build(dropout=0.3, bn=True, lr=0.001)
h, acc = run("Best+ES", best, epochs=30, cb=[es]); print("Final test accuracy:", acc)

# ======================================================================
# BX1. MLP on Iris/Titanic-style tabular data (syllabus hands-on)
# ======================================================================
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
X, y = load_iris(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
m = Sequential([Input(shape=(4,)), Dense(16, activation='relu'), Dense(8, activation='relu'), Dense(3, activation='softmax')])
m.compile('adam', 'sparse_categorical_crossentropy', metrics=['accuracy'])
m.fit(Xtr, ytr, epochs=100, validation_split=0.2, verbose=0)
print(m.evaluate(Xte, yte))

# ======================================================================
# BX2. MNIST DNN with L2 regularisation, confusion matrix, classification report
# ======================================================================
from tensorflow.keras import regularizers
from sklearn.metrics import confusion_matrix, classification_report
m = Sequential([Input(shape=(784,)),
    Dense(256, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
    Dense(128, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
    Dense(64, activation='relu'), Dense(10, activation='softmax')])
m.compile('adam', 'categorical_crossentropy', metrics=['accuracy'])
m.fit(x_train, y_train_oh, epochs=10, batch_size=64, validation_split=0.2)
y_pred = np.argmax(m.predict(x_test), axis=1)
print(confusion_matrix(y_test, y_pred)); print(classification_report(y_test, y_pred))

# ======================================================================
# BX3. LSTM time-series forecasting (sliding window)
# ======================================================================
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.layers import LSTM, GRU, SimpleRNN
series = np.sin(np.linspace(0, 100, 1000)).reshape(-1, 1)      # replace with your data
split = int(0.8 * len(series)); sc = MinMaxScaler().fit(series[:split]); s = sc.transform(series)
def windows(a, n=30):
    return np.array([a[i:i+n] for i in range(len(a)-n)]), np.array([a[i+n] for i in range(len(a)-n)])
Xw, yw = windows(s); k = split - 30
Xtr, ytr, Xte, yte = Xw[:k], yw[:k], Xw[k:], yw[k:]
m = Sequential([Input(shape=(30, 1)), LSTM(50), Dense(1)])      # swap LSTM for GRU/SimpleRNN to compare
m.compile('adam', 'mse'); m.fit(Xtr, ytr, epochs=20, batch_size=32, validation_split=0.1, verbose=0)
pred = sc.inverse_transform(m.predict(Xte)); true = sc.inverse_transform(yte)
print('RMSE:', np.sqrt(np.mean((pred - true)**2)))
plt.plot(true, label='actual'); plt.plot(pred, label='pred'); plt.legend(); plt.show()

# ======================================================================
# BX4. Save/load model, plot loss curves, EarlyStopping options
# ======================================================================
model.save('model.keras'); model = tf.keras.models.load_model('model.keras')
plt.plot(h.history['loss'], label='train'); plt.plot(h.history['val_loss'], label='val'); plt.legend()
EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True, min_delta=1e-4)
ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2)
ModelCheckpoint('best.keras', monitor='val_accuracy', save_best_only=True, mode='max')

# ======================================================================
# BX5. DNN/CNN on Fashion-MNIST or CIFAR-10; compare activations, optimisers, batch sizes
# ======================================================================
from tensorflow.keras.datasets import fashion_mnist   # or cifar10
(xtr, ytr), (xte, yte) = fashion_mnist.load_data()
xtr = xtr.reshape(-1, 784) / 255.0; xte = xte.reshape(-1, 784) / 255.0
def make(act='relu', opt='adam'):
    m = Sequential([Input(shape=(784,)), Dense(256, activation=act), Dense(128, activation=act), Dense(64, activation=act), Dense(10, activation='softmax')])
    m.compile(opt, 'sparse_categorical_crossentropy', metrics=['accuracy']); return m
for act in ('sigmoid', 'relu', 'tanh'):
    h = make(act).fit(xtr, ytr, epochs=5, batch_size=64, validation_split=0.2, verbose=0); print(act, h.history['val_accuracy'][-1])
for opt in ('sgd', 'rmsprop', 'adam'):
    h = make('relu', opt).fit(xtr, ytr, epochs=5, validation_split=0.2, verbose=0); print(opt, h.history['val_accuracy'][-1])
for bs in (16, 64, 256):
    h = make().fit(xtr, ytr, epochs=5, batch_size=bs, validation_split=0.2, verbose=0); print(bs, h.history['val_accuracy'][-1])
# Expect: ReLU/Adam fastest; sigmoid/SGD slowest; very small batch noisy but accurate

# ======================================================================
# BX6. Transfer learning with MobileNetV2 (feature extraction then fine-tuning)
# ======================================================================
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(96, 96, 3)); base.trainable = False
m = Sequential([base, GlobalAveragePooling2D(), Dropout(0.3), Dense(n_cls, activation='softmax')])
m.compile(Adam(1e-3), 'categorical_crossentropy', metrics=['accuracy'])
m.fit(X_train, y_train, validation_split=0.2, epochs=5)            # stage 1: frozen
base.trainable = True
for layer in base.layers[:-30]: layer.trainable = False             # unfreeze only the top 30 layers
m.compile(Adam(1e-5), 'categorical_crossentropy', metrics=['accuracy'])
m.fit(X_train, y_train, validation_split=0.2, epochs=5)            # stage 2: fine-tune at a tiny lr
# Recompile after changing trainable; images must be 3-channel and preprocessed with preprocess_input

# ======================================================================
# BX7. Siamese network with contrastive and triplet loss
# ======================================================================
from tensorflow.keras import Model, layers
import tensorflow.keras.backend as K
def embedding(shape):
    i = Input(shape); x = layers.Conv2D(32, 3, activation='relu')(i); x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, activation='relu')(x); x = layers.GlobalAveragePooling2D()(x)
    return Model(i, layers.Dense(64)(x))
emb = embedding((28, 28, 1))                       # ONE shared model = weight sharing
a, b = Input((28, 28, 1)), Input((28, 28, 1))
dist = layers.Lambda(lambda t: K.sqrt(K.maximum(K.sum(K.square(t[0] - t[1]), axis=1, keepdims=True), 1e-9)))([emb(a), emb(b)])
siamese = Model([a, b], dist)
def contrastive_loss(y, d, margin=1.0):           # y=0 similar, 1 dissimilar
    y = K.cast(y, d.dtype); return K.mean((1 - y) * K.square(d) + y * K.square(K.maximum(margin - d, 0)))
siamese.compile(Adam(1e-3), contrastive_loss)
def triplet_loss(a_e, p_e, n_e, alpha=0.2):
    return K.mean(K.maximum(K.sum(K.square(a_e - p_e), -1) - K.sum(K.square(a_e - n_e), -1) + alpha, 0))

# ======================================================================
# BX8. IoU function, NMS idea and ResNet residual block
# ======================================================================
def iou(b1, b2):                       # boxes as (x1, y1, x2, y2)
    xa, ya, xb, yb = max(b1[0], b2[0]), max(b1[1], b2[1]), min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area(b1) + area(b2) - inter)
print(iou((2, 2, 8, 8), (4, 4, 10, 10)))   # 0.2857

def res_block(x, f):
    s = x
    y = layers.Conv2D(f, 3, padding='same')(x); y = layers.BatchNormalization()(y); y = layers.Activation('relu')(y)
    y = layers.Conv2D(f, 3, padding='same')(y); y = layers.BatchNormalization()(y)
    if s.shape[-1] != f: s = layers.Conv2D(f, 1)(s)        # match channels for the skip
    return layers.Activation('relu')(layers.Add()([y, s]))   # y = F(x) + x

# ======================================================================
# BX9. Mini U-Net (skip connections via Concatenate)
# ======================================================================
inp = Input((128, 128, 1))
c1 = layers.Conv2D(16, 3, padding='same', activation='relu')(inp); p1 = layers.MaxPooling2D()(c1)
c2 = layers.Conv2D(32, 3, padding='same', activation='relu')(p1);  p2 = layers.MaxPooling2D()(c2)
b  = layers.Conv2D(64, 3, padding='same', activation='relu')(p2)          # bottleneck
u2 = layers.Conv2DTranspose(32, 2, strides=2, padding='same')(b); u2 = layers.Concatenate()([u2, c2])   # skip
c3 = layers.Conv2D(32, 3, padding='same', activation='relu')(u2)
u1 = layers.Conv2DTranspose(16, 2, strides=2, padding='same')(c3); u1 = layers.Concatenate()([u1, c1])   # skip
c4 = layers.Conv2D(16, 3, padding='same', activation='relu')(u1)
out = layers.Conv2D(1, 1, activation='sigmoid')(c4)                       # per-pixel mask
unet = Model(inp, out); unet.compile('adam', 'binary_crossentropy', metrics=['accuracy'])

# ======================================================================
# C1. Q-Learning on FrozenLake-v1 (4×4, is_slippery=False)
# ======================================================================
import gymnasium as gym, numpy as np, matplotlib.pyplot as plt

# 1. Environment (3)
env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=False)
n_states, n_actions = env.observation_space.n, env.action_space.n   # 16, 4
print(n_states, n_actions)

# 2. Q-table and epsilon-greedy (5)
def eps_greedy(Q, s, eps):
    if np.random.rand() < eps: return env.action_space.sample()
    return int(np.argmax(Q[s]))

# 3. Training loop (5)
def train(gamma=0.99, alpha=0.1, eps=1.0, decay=0.995, eps_min=0.01, episodes=1000):
    Q = np.zeros((n_states, n_actions)); rewards = []
    for ep in range(episodes):
        s, _ = env.reset(); done = False; total = 0
        while not done:
            a = eps_greedy(Q, s, eps)
            s2, r, term, trunc, _ = env.step(a); done = term or trunc
            Q[s, a] += alpha * (r + gamma * np.max(Q[s2]) * (not term) - Q[s, a])
            s = s2; total += r
        eps = max(eps_min, eps * decay); rewards.append(total)
    return Q, rewards

Q, rew = train(gamma=0.99)

# 4. Plot + policy grid (4)
ma = np.convolve(rew, np.ones(100)/100, mode='valid'); plt.plot(ma); plt.title("Moving avg reward (100)"); plt.show()
arrows = ['L', 'D', 'R', 'U']                    # FrozenLake: 0=Left 1=Down 2=Right 3=Up
policy = np.argmax(Q, axis=1)
print(np.array([arrows[a] for a in policy]).reshape(4, 4))

# 5. Gamma = 0.5 comparison (3)
Q2, rew2 = train(gamma=0.5)
plt.plot(ma, label='γ=0.99'); plt.plot(np.convolve(rew2, np.ones(100)/100, mode='valid'), label='γ=0.5'); plt.legend(); plt.show()
print(np.array([arrows[a] for a in np.argmax(Q2, axis=1)]).reshape(4, 4))

# ======================================================================
# C2. DQN on CartPole-v1 (TensorFlow/Keras)
# ======================================================================
import gymnasium as gym, numpy as np, random, matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam
from collections import deque

env = gym.make("CartPole-v1"); state_size, action_size = 4, 2

# 1. Q-network (5)
def build_model():
    m = Sequential([Input(shape=(state_size,)), Dense(32, activation='relu'), Dense(action_size, activation='linear')])
    m.compile(optimizer=Adam(0.001), loss='mse'); return m
model = build_model()

# 2. Replay buffer (5)
replay_buffer = deque(maxlen=1000)
def sample_batch(buffer, batch_size=32):
    return random.sample(buffer, batch_size) if len(buffer) >= batch_size else None

# 3. Training (5)
gamma, eps, eps_decay, eps_min, batch_size = 0.99, 1.0, 0.995, 0.01, 32
ep_rewards = []
for ep in range(100):
    s, _ = env.reset(); s = s.reshape(1, -1); total, done = 0, False
    while not done:
        if np.random.rand() < eps: a = env.action_space.sample()
        else: a = int(np.argmax(model.predict(s, verbose=0)[0]))
        s2, r, term, trunc, _ = env.step(a); done = term or trunc
        s2 = s2.reshape(1, -1)
        replay_buffer.append((s, a, r, s2, term)); s = s2; total += r
        batch = sample_batch(replay_buffer, batch_size)
        if batch:
            S  = np.vstack([b[0] for b in batch]); A = np.array([b[1] for b in batch])
            R  = np.array([b[2] for b in batch]);  S2 = np.vstack([b[3] for b in batch])
            D  = np.array([b[4] for b in batch], dtype=float)
            target = model.predict(S, verbose=0)
            target[np.arange(batch_size), A] = R + gamma * np.max(model.predict(S2, verbose=0), axis=1) * (1 - D)
            model.fit(S, target, epochs=1, verbose=0)       # core Q-update
    eps = max(eps_min, eps * eps_decay); ep_rewards.append(total)
    print(f"Episode {ep+1}: reward={total}, eps={eps:.3f}")

# 4. Evaluation, 10 greedy episodes (5)
test = []
for _ in range(10):
    s, _ = env.reset(); done, tot = False, 0
    while not done:
        a = int(np.argmax(model.predict(s.reshape(1, -1), verbose=0)[0]))
        s, r, term, trunc, _ = env.step(a); done = term or trunc; tot += r
    test.append(tot)
print("Average test reward:", np.mean(test))
plt.plot(ep_rewards); plt.xlabel('Episode'); plt.ylabel('Reward'); plt.title('DQN training'); plt.show()

# ======================================================================
# CX1. Value Iteration on a simple GridWorld
# ======================================================================
n, gamma = 4, 0.9; goal = (3, 3); V = np.zeros((n, n))
moves = [(-1,0), (1,0), (0,-1), (0,1)]
def step(s, a):
    r, c = s[0]+a[0], s[1]+a[1]
    return (r, c) if 0 <= r < n and 0 <= c < n else s
for it in range(100):
    newV = V.copy()
    for r in range(n):
        for c in range(n):
            if (r, c) == goal: continue
            newV[r, c] = max(-1 + gamma * V[step((r, c), a)] for a in moves)   # reward -1 per step
    if np.max(np.abs(newV - V)) < 1e-4: break
    V = newV
print(np.round(V, 2))

# ======================================================================
# CX2. FrozenLake variants: SARSA, slippery ice, ε comparison
# ======================================================================
# SARSA: change the update inside the loop (choose a2 first, then use Q[s2, a2] instead of max)
a = eps_greedy(Q, s, eps)
while not done:
    s2, r, term, trunc, _ = env.step(a); done = term or trunc
    a2 = eps_greedy(Q, s2, eps)
    Q[s, a] += alpha * (r + gamma * Q[s2, a2] * (not term) - Q[s, a])
    s, a = s2, a2
# Slippery: gym.make("FrozenLake-v1", is_slippery=True) - success rate stays about 70-75% max,
# needs more episodes (5000+) and lower alpha, because transitions are stochastic.
# Compare fixed eps=0.1 vs decay: plot the 100-episode moving averages of both.
# Evaluate the final policy greedily over 100 episodes: success_rate = wins / 100.

# ======================================================================
# CX3. DQN improvements: target network, test-time rendering, tracking loss
# ======================================================================
target_model = build_model(); target_model.set_weights(model.get_weights())
# in the loop: use target_model.predict(S2) for the max term
if ep % 5 == 0: target_model.set_weights(model.get_weights())   # sync every few episodes
# Solved CartPole = average reward of 195+ (v0) / 475+ (v1) over 100 episodes; max per episode is 500.
# For a visual run: env = gym.make('CartPole-v1', render_mode='human')

# ======================================================================
# CX4. CartPole basics: random policy, heuristic policy, tabular Q-learning with discretisation (syllabus hands-on)
# ======================================================================
env = gym.make('CartPole-v1'); print(env.observation_space, env.action_space)
def run(policy, n=20):
    scores = []
    for _ in range(n):
        s, _ = env.reset(); done, tot = False, 0
        while not done:
            s, r, te, tr, _ = env.step(policy(s)); done = te or tr; tot += r
        scores.append(tot)
    return np.mean(scores)
print('random', run(lambda s: env.action_space.sample()))          # about 20
print('heuristic', run(lambda s: 1 if s[2] > 0 else 0))            # push toward the lean, about 40+

# Tabular Q-learning: discretise the 4 continuous values into bins
bins = [np.linspace(-2.4, 2.4, 6), np.linspace(-3, 3, 6), np.linspace(-0.21, 0.21, 12), np.linspace(-3.5, 3.5, 12)]
disc = lambda s: tuple(int(np.digitize(v, b)) for v, b in zip(s, bins))
Q = {}
q = lambda s: Q.setdefault(s, np.zeros(2))
alpha, gamma, eps = 0.1, 0.99, 1.0
for ep in range(3000):
    s, _ = env.reset(); s = disc(s); done = False
    while not done:
        a = env.action_space.sample() if np.random.rand() < eps else int(np.argmax(q(s)))
        s2, r, te, tr, _ = env.step(a); s2 = disc(s2); done = te or tr
        q(s)[a] += alpha * (r + gamma * np.max(q(s2)) * (not te) - q(s)[a]); s = s2
    eps = max(0.01, eps * 0.999)

# ======================================================================
# CX5. Q-learning variants: Taxi-v3, effect of alpha and epsilon decay, evaluating the policy
# ======================================================================
env = gym.make('Taxi-v3')                         # 500 states, 6 actions, reward -1/step, +20 deliver, -10 illegal
# reuse the same train() with episodes=5000, alpha=0.1, gamma=0.99, decay=0.999
# Compare alpha in (0.01, 0.1, 0.5) and plot moving-average rewards: small alpha = slow, large alpha = unstable
def evaluate(Q, n=100):
    wins = 0
    for _ in range(n):
        s, _ = env.reset(); done = False
        while not done:
            s, r, te, tr, _ = env.step(int(np.argmax(Q[s]))); done = te or tr
        wins += r > 0
    return wins / n                                   # FrozenLake success rate, expect 1.0 when not slippery
# Also asked: print Q-table with np.round(Q, 2); show arrows policy; say which states have all-zero Q (holes/unreached)
```