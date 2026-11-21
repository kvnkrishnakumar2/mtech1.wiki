
[DLRL_Section_A (1).txt](https://github.com/user-attachments/files/35212947/DLRL_Section_A.1.txt)
[DLRL_all_code_one_cell (1).html](https://github.com/user-attachments/files/35212948/DLRL_all_code_one_cell.1.html)
[ESA_Model_Question_Paper_DL_RL_solved (1).html](https://github.com/user-attachments/files/35212981/ESA_Model_Question_Paper_DL_RL_solved.1.html)

```
DLRL EXAM - SECTION A (THEORY, 20 MARKS) - QUESTIONS & ANSWERS
(CNN topics removed)
================================================================


################################################################
A-I · Model question paper
################################################################

1. Sigmoid vs ReLU; when to prefer which? [MQP 2]
----------------------------------------
Sigmoid: σ(x)=1/(1+e^−x), output (0,1), smooth but saturates for large |x| (gradient→0), not zero-centred, costly exp. ReLU: max(0,x), output [0,∞), gradient is 1 for x>0 so no saturation, cheap, sparse activations; downside is “dying ReLU” (x≤0 gives zero gradient).

Prefer: ReLU in hidden layers of deep nets (fast, avoids vanishing gradient). Sigmoid in the output layer for binary classification (probability) and in LSTM/GRU gates.


2. Vanishing gradient problem and how Batch Norm helps [MQP 2]
----------------------------------------
During backprop gradients are products of many derivatives. With sigmoid/tanh (derivative ≤0.25 / ≤1) the product shrinks exponentially, so early layers get almost zero updates and learn very slowly.

BatchNorm normalises each layer’s pre-activations to zero mean and unit variance (then scales by γ, shifts by β). This keeps inputs in the non-saturating region of the activation, stabilises gradient magnitudes, allows higher learning rates and reduces sensitivity to weight initialisation. Other fixes: ReLU, He/Xavier init, residual connections, LSTM/GRU.


3. Three gates of an LSTM [MQP 2]
----------------------------------------
- Forget gate f_t=σ(W_f[h_t−1,x_t]+b): decides what part of the old cell state to discard.
  - Input gate i_t: decides how much of the new candidate values C̃_t=tanh(…) is written to the cell state.
  - Output gate o_t: decides how much of the cell state (through tanh) is exposed as hidden state h_t=o_t·tanh(C_t).

Cell update: C_t=f_t·C_t−1+i_t·C̃_t. GRU is simpler: update + reset gates, no separate cell state.


4. Bellman optimality equation for Q*(s,a) [MQP 2]
----------------------------------------
Q*(s,a) = Σ_s′ P(s′|s,a) [ R(s,a,s′) + γ · max_a′ Q*(s′,a′) ]

Equivalent expectation form: Q*(s,a)=E[ r + γ max_a′ Q*(s′,a′) | s,a ]. Q-learning update derived from it: Q(s,a) ← Q(s,a)+α[r+γ max Q(s′,a′)−Q(s,a)].


5. Exploration vs exploitation with a real-world analogy [MQP 2]
----------------------------------------
Exploitation = choose the action currently believed best; exploration = try other actions to gain information. Too much exploitation can lock you into a sub-optimal policy; too much exploration wastes reward.

Analogy: choosing a restaurant. Going to your favourite every time is exploitation; trying a new place may find something better (exploration) or a bad meal. Handled by ε-greedy (random action with prob. ε, decayed over time), softmax, UCB.



################################################################
A-II · Sept 2026 paper
################################################################

6. Dropout and BatchNorm: how they reduce overfitting; training vs inference [Sep 4]
----------------------------------------
| Dropout | BatchNorm |

How it helps | Randomly zeroes neurons (rate p), preventing co-adaptation; acts like averaging an ensemble of sub-networks | Normalises activations per mini-batch; the batch noise acts as mild regularisation; stabilises and speeds training |

Training | Random mask applied; surviving activations scaled by 1/(1−p) | Uses current mini-batch mean and variance; updates running averages |

Inference | Switched off; all neurons used, no randomness | Uses stored running (moving) mean/variance, with learned γ, β; deterministic |


7. Siamese network architecture, weight sharing, one-shot learning [Sep 3]
----------------------------------------
Architecture: two identical CNN branches take inputs x₁ and x₂ and produce embeddings f(x₁), f(x₂); a distance layer (e.g. |f(x₁)−f(x₂)| or Euclidean) feeds a similarity score / loss.

Weight sharing: both branches use the same weights, so both inputs are mapped into the same embedding space by the same function; it halves parameters, makes the output symmetric, and ensures distance is meaningful.

One-shot: it learns “similarity” rather than class-specific features, so a new class can be recognised from a single example by comparing embeddings, with no retraining (e.g. face verification, signature matching).


8. Contrastive loss and Triplet loss (margin α) [Sep 4]
----------------------------------------
Contrastive loss (2): for pair label Y (0 = similar, 1 = dissimilar) and distance D:

L = (1−Y)·½D² + Y·½·max(0, m−D)². Similar pairs are pulled together; dissimilar pairs are pushed apart until distance exceeds margin m.

Triplet loss (2): uses anchor A, positive P, negative N:

L = max( ‖f(A)−f(P)‖² − ‖f(A)−f(N)‖² + α , 0 ). The margin α forces the negative to be at least α farther from the anchor than the positive; it prevents the trivial collapse where all embeddings are equal and sets the separation between classes. Too small → weak separation; too large → hard to satisfy/slow training. Hard-triplet mining is used.


9. Transfer learning and two situations to prefer it [Sep 3]
----------------------------------------
Definition: reusing a model trained on a large source task (e.g. ImageNet) as the starting point for a new, related target task.

Prefer when: (1) small labelled dataset (e.g. few hundred medical images); (2) limited compute/time; (3) target domain is similar to the source domain, so low-level features (edges, textures) transfer.


10. Frozen feature extractor vs fine-tuning [Sep 3]
----------------------------------------
| Feature extractor | Fine-tuning |

Layers trained | Base frozen (trainable=False); only new classifier head trained | Head trained first, then top (or all) base layers unfrozen and trained |

Learning rate | Normal (e.g. 1e-3) for the head | Very small (e.g. 1e-5 to 1e-4) to avoid destroying pretrained weights |

Best when | Very small data, similar domain | More data or domain differs somewhat |


11. Vanishing gradient in deep nets and ResNet skip connections [Sep 4]
----------------------------------------
In very deep plain networks, gradients are repeated products of small terms, so they shrink toward the early layers; accuracy even degrades as depth grows (degradation problem).

ResNet uses residual blocks: y = F(x) + x. The identity shortcut gives gradients a direct path: ∂y/∂x = ∂F/∂x + 1, so the gradient never vanishes to zero. The block only has to learn the residual F(x); if the identity is optimal, F→0 is easy. This enables training of 50–152+ layers.


12. Object localization vs object detection [Sep 2]
----------------------------------------
Localization: classify and locate one (main) object, outputting class + one bounding box. Detection: find all objects of possibly multiple classes in the image, each with a class label, bounding box and confidence score (variable number of outputs).


13. Evaluation metrics in object detection [Sep 2]
----------------------------------------
IoU (Intersection over Union); Precision, Recall, F1; Precision–Recall curve; Average Precision (AP) per class; mAP (mean AP, e.g. mAP@0.5 and mAP@[0.5:0.95], COCO); also FPS/inference time.


14. IoU of B1 (2,2,8,8) and B2 (4,4,10,10) [Sep 3]
----------------------------------------
Area B1 = 6×6 = 36; Area B2 = 6×6 = 36.

Intersection: x from 4 to 8, y from 4 to 8 → 4×4 = 16.

Union = 36+36−16 = 56.

IoU = 16/56 ≈ 0.286.

0.286 < 0.5, so it is not a True Positive; it counts as a False Positive (and the ground truth is a False Negative).


15. Semantic vs instance segmentation; UNet and skip connections [Sep 5]
----------------------------------------
Semantic: labels every pixel with a class, with no distinction between objects of the same class (e.g. all “car” pixels share one label). Instance: also separates individual objects of the same class (car 1, car 2) – e.g. Mask R-CNN.

UNet: U-shaped encoder–decoder. Encoder (contracting): repeated conv+ReLU and max-pooling, which captures context and reduces resolution. Bottleneck. Decoder (expanding): up-convolutions (transpose conv) restore resolution. A final 1×1 conv gives per-pixel class scores.

Skip connections concatenate encoder feature maps with decoder maps at the same level, restoring fine spatial detail lost by pooling, giving accurate boundaries, and improving gradient flow. Works well with small data (medical imaging).



################################################################
A-III · Additional likely questions (theory, numericals, comparisons)
################################################################

Extra likely theory questions [Likely]
----------------------------------------
- Softmax & cross-entropy: softmax(z_i)=e^z_i/Σe^z_j; categorical CE = −Σy_ilog ŷ_i.
  - Gradient descent variants: batch (all data), stochastic (1 sample), mini-batch (most common); Adam = momentum + RMSProp with adaptive learning rates.
  - Learning rate: too high → diverges/oscillates; too low → slow, gets stuck.
  - Exploding gradients: fix via gradient clipping, proper init, BN.
  - LSTM vs GRU vs RNN: RNN suffers vanishing gradients (short memory); LSTM 3 gates + cell state (best for long dependencies, more parameters); GRU 2 gates (faster, fewer parameters, similar accuracy).
  - MDP: tuple (S,A,P,R,γ); Markov property: future depends only on current state. Discount γ: weights future rewards; γ→0 short-sighted.
  - V(s) vs Q(s,a): V = expected return from state; Q = expected return from taking action a in s then following policy.
  - Q-learning is off-policy because it updates with max over next actions (greedy target) while behaving ε-greedily.
  - DQN: replaces the Q-table with a neural net; replay buffer breaks correlation between samples; target network stabilises targets.
  - Policy gradient: directly optimise policy parameters by gradient ascent on expected return (REINFORCE); works for continuous actions, but high variance.
  - Why tabular fails: curse of dimensionality, continuous states, scalability.
  - RL applications: games (Atari, AlphaGo), robotics, RLHF, trading, autonomous vehicles.


Activations: Tanh, Leaky ReLU, Softmax; which for output layers? [Likely]
----------------------------------------
Tanh: output (−1,1), zero-centred, still saturates. Leaky ReLU: f(x)=x if x>0 else 0.01x, fixes dying ReLU. Softmax: converts scores to probabilities summing to 1 (multi-class). Output layer: softmax for multi-class, sigmoid for binary/multi-label, linear for regression (and Q-values in DQN).


MSE vs cross-entropy: when to use each? [Likely]
----------------------------------------
MSE = mean (y−ŷ)², for regression (and DQN). Binary CE = −[y log ŷ+(1−y)log(1−ŷ)]; categorical CE = −Σy log ŷ for classification; it gives strong gradients when predictions are confidently wrong. Use sparse_categorical_crossentropy for integer labels, categorical_crossentropy for one-hot.


Overfitting vs underfitting: causes and remedies [Likely]
----------------------------------------
| Underfitting | Overfitting |
Symptom | High train and val error | Low train error, high val error |
Cause | Model too simple, too few epochs | Model too complex, little data, too many epochs |
Fix | Bigger model, train longer, better features, lower regularisation | More data/augmentation, Dropout, BN, L1/L2, EarlyStopping, smaller model |


L1 vs L2 regularisation [Likely]
----------------------------------------
L2 (weight decay): adds λΣw² – shrinks weights smoothly. L1: adds λΣ|w| – drives some weights exactly to zero (sparsity/feature selection). Keras: Dense(64, kernel_regularizer=regularizers.l2(0.001)).


Weight initialisation (Xavier, He); why not zeros? [Likely]
----------------------------------------
Zero (or equal) weights make all neurons in a layer compute and learn the same thing (symmetry). Poor scale causes vanishing/exploding gradients. Xavier/Glorot (variance 2/(n_in+n_out)) suits sigmoid/tanh; He (variance 2/n_in) suits ReLU. Keras default for Dense is Glorot uniform.


Optimisers: SGD, Momentum, RMSProp, Adam; batch, epoch, iteration [Likely]
----------------------------------------
SGD: w←w−η∇L. Momentum: adds a velocity term to damp oscillations. RMSProp: divides by running RMS of gradients (adaptive rate). Adam: momentum + RMSProp with bias correction (default lr 0.001).

Epoch = one pass over all training data; batch size = samples per update; iterations per epoch = N/batch size (e.g. 48,000/64 = 750).


Backpropagation and the chain rule (short note) [Likely]
----------------------------------------
Forward pass computes outputs and loss; backward pass applies the chain rule layer by layer: ∂L/∂w = ∂L/∂a · ∂a/∂z · ∂z/∂w, propagating error from the output to the input. Gradients then update weights by gradient descent: w ← w − η·∂L/∂w.


Data augmentation: what and why (with examples) [Likely]
----------------------------------------
Creates modified copies of training images on the fly (rotation, shift, zoom, flip, shear, brightness) to increase data variety and reduce overfitting; applied only to training data, never to validation/test. Avoid transformations that change the label (e.g. flipping digits 6/9).


Steps to use a pretrained model (Keras) [Likely]
----------------------------------------
Load base (MobileNetV2(weights='imagenet', include_top=False)) → freeze (base.trainable=False) → add GlobalAveragePooling + Dense head → train head → optionally unfreeze top layers and fine-tune at a very low lr (1e-5) → use the model's preprocess_input.


Object detection: anchors, NMS, YOLO vs Faster R-CNN [Likely]
----------------------------------------
- Anchor boxes: predefined boxes of various scales/aspect ratios; the network predicts offsets and confidence for each.
  - NMS (Non-Max Suppression): keep the highest-score box and remove other boxes overlapping it by IoU above a threshold, so each object gets one box.
  - Two-stage (R-CNN family): region proposals then classify; more accurate, slower. One-stage (YOLO, SSD): predict boxes and classes in one pass; faster, real-time.
  - Loss: classification + box regression (+ objectness).


Segmentation metrics: Dice and pixel accuracy; segmentation loss [Likely]
----------------------------------------
Dice = 2|A∩B|/(|A|+|B|); IoU (Jaccard) = |A∩B|/|A∪B|. Pixel accuracy can be misleading with class imbalance. Loss: pixel-wise cross-entropy, Dice loss, or a combination.


RNN: equations, BPTT, problems; why LSTM/GRU [Likely]
----------------------------------------
h_t=tanh(W_xhx_t+W_hhh_t−1+b), y_t=W_hyh_t+b_y; the same weights are shared across time steps. BPTT unrolls the network over time and backpropagates through each step; repeated multiplication by W_hh causes vanishing/exploding gradients. LSTM/GRU gates control information flow so long-range dependencies survive. GRU: update gate z and reset gate r, merged cell/hidden state.


Time-series preparation: sliding window, split, scaling [Likely]
----------------------------------------
Convert series into (window of past n values → next value) pairs; reshape to (samples, timesteps, features); split chronologically (no shuffling); fit the scaler (MinMax) on training data only; inverse-transform predictions; evaluate with RMSE/MAE.


RL: model-free vs model-based; on-policy vs off-policy; SARSA vs Q-learning [Likely]
----------------------------------------
- Model-based uses/learns P and R (e.g. value iteration); model-free learns from experience only (Q-learning, policy gradient).
  - SARSA (on-policy): Q(s,a)←Q+α[r+γQ(s′,a′)−Q] using the action actually taken next. Q-learning (off-policy): uses max_a′Q(s′,a′). Q-learning is more aggressive; SARSA is safer when exploration is risky.
  - Value iteration: V(s)←max_aΣ P[r+γV(s′)] repeated until convergence; the policy is the greedy action from V.
  - Q-learning convergence: guaranteed (tabular) if every state-action is visited infinitely often and α decays appropriately.


DQN: replay buffer, target network, why needed; policy gradient advantages [Likely]
----------------------------------------
Replay buffer: stores (s,a,r,s′,done) and samples random mini-batches → breaks correlation between consecutive samples and reuses data. Target network: a periodically copied network used to compute y=r+γmax Q_target(s′,·), so targets don't move every step → stable training. Policy gradient (REINFORCE): ∇J=E[∇log π(a|s)·G_t]; handles continuous actions and stochastic policies; high variance (use baselines/actor-critic).


Exploration strategies and ε decay effects [Likely]
----------------------------------------
ε-greedy, decaying ε (explore early, exploit later), softmax/Boltzmann, UCB. Fixed high ε never settles on the best policy; fixed low ε may get stuck early; decay balances both. FrozenLake: ε=1.0×0.995^episode reaches ≈0.01 after about 920 episodes.


Neural network basics: perceptron, XOR, hidden layers, hyperparameters [Likely]
----------------------------------------
- Perceptron: y=f(Σw_ix_i+b) with a step/activation function; a single layer can only solve linearly separable problems.
  - XOR problem: not linearly separable, so a single perceptron fails; an MLP with one hidden layer (non-linear activation) solves it.
  - Why non-linear activations? Without them, stacked layers collapse into one linear map. Universal approximation: a network with one hidden layer and enough neurons can approximate any continuous function.
  - Parameters vs hyperparameters: weights/biases are learned; learning rate, layers, neurons, batch size, epochs, dropout rate, optimiser are set by us.
  - Tuning methods: grid search, random search, Bayesian optimisation, Keras Tuner; also manual tuning with validation curves.
  - Parameter vs weight vs bias: bias shifts the activation; each neuron has n_in weights and 1 bias.


Numericals: forward pass, gradient step, softmax, cross-entropy, return, Q-update [Likely]
----------------------------------------
- Forward pass: x=[1,2], w=[0.5,−1], b=0.5 → z=0.5−2+0.5=−1; ReLU(z)=0; sigmoid(z)=1/(1+e^1)=0.269.
  - Gradient step: w=0.8, ∂L/∂w=0.4, η=0.1 → w=0.8−0.04=0.76.
  - Softmax of [2,1,0]: e^2=7.389, e^1=2.718, 1 → sum 11.107 → [0.665, 0.245, 0.090].
  - Cross-entropy if the true class is the first: −ln 0.665 = 0.408.
  - MSE: y=[3,5], ŷ=[2,7] → ((1)²+(−2)²)/2 = 2.5.
  - Discounted return: rewards 1,2,3, γ=0.5 → G=1+0.5·2+0.25·3 = 2.75.
  - Q-update: Q=0.5, α=0.1, r=1, γ=0.9, max Q(s′)=2 → target=1+1.8=2.8; Q=0.5+0.1(2.8−0.5)=0.73.
  - Parameters: BatchNorm after Dense(256) has 4·256=1024 params (512 trainable, 512 non-trainable moving stats).
  - LSTM(50) with 1 input: 4·[(1+50)·50+50] = 10,400; GRU(50): 3·[…] = 7,800; SimpleRNN(50): (1+50)·50+50 = 2,600. General LSTM: 4·(n_in·n+n²+n).
  - Receptive field: two stacked 3×3 convs (stride 1) see 5×5; three see 7×7 – why small stacked filters are preferred (fewer params).
  - Iterations: 60,000 samples, 20% validation, batch 64 → 48,000/64 = 750 steps per epoch.


Regularisation, normalisation and training tricks [Likely]
----------------------------------------
- BatchNorm equations: μ=mean(batch), σ²=var(batch), x̂=(x−μ)/√(σ²+ε), y=γx̂+β (γ, β learnable).
  - Inverted dropout: mask applied during training and surviving units scaled by 1/(1−p) so no scaling is needed at inference.
  - Early stopping: monitor val_loss and stop after patience epochs without improvement; restore best weights.
  - Gradient clipping: limits gradient norm to stop exploding gradients (Adam(clipnorm=1.0)), common in RNNs.
  - Learning-rate schedules: step decay, exponential decay, ReduceLROnPlateau, warm-up.
  - Why normalise inputs to [0,1]? Keeps scale uniform, speeds convergence, avoids saturation.
  - Batch size effect: small → noisy gradients, better generalisation, slow; large → stable, fast per epoch, may generalise worse.
  - Dropout vs BN together: allowed; BN gives faster training, Dropout reduces overfitting; avoid very high dropout with BN.


Transfer learning, Siamese: additional theory [Likely]
----------------------------------------
  - Feature hierarchy: early layers detect edges/colours, middle layers textures/parts, deep layers objects – why early layers transfer well.
  - Negative transfer: when source and target domains differ so much that pretrained features hurt; remedy: fine-tune more layers or train from scratch.
  - Siamese vs ordinary classifier: a classifier needs many examples per fixed class; a Siamese net learns a similarity metric, works with new classes and few examples (face verification, signature, product matching).
  - Triplet mining: easy (loss 0), semi-hard, hard triplets; training with semi-hard is the most useful.
  - One-shot vs few-shot: one example per class vs a handful per class.
  - Binary cross-entropy for Siamese: output sigmoid(|f(x₁)−f(x₂)|·w) as the same/different probability.
  - Why ResNet beats plain deep nets: degradation problem; identity mapping easy to learn; gradient highway.


Detection and segmentation: more theory [Likely]
----------------------------------------
- Sliding window vs region proposals vs one-stage: sliding window is exhaustive and slow; R-CNN uses selective search proposals; Fast/Faster R-CNN share conv features (Faster uses a Region Proposal Network); YOLO divides the image into an S×S grid with each cell predicting boxes, confidence and classes.
  - Bounding box output: (x, y, w, h) or (x1, y1, x2, y2) + objectness + class probabilities.
  - AP/mAP steps: sort detections by confidence → mark TP/FP using IoU≥threshold → compute precision/recall at each rank → AP = area under the PR curve → mAP = mean of AP across classes.
  - Mask R-CNN: Faster R-CNN plus a mask branch (instance segmentation); FCN/UNet: fully convolutional with upsampling (transpose conv) for semantic segmentation.
  - Upsampling in decoder: transpose convolution, bilinear/nearest upsampling + conv.
  - Localization loss: classification loss + bounding-box regression (L1/smooth-L1/MSE).
  - UNet vs FCN: UNet concatenates skip features and is symmetric; works with small datasets (medical imaging).


RNN family: more theory [Likely]
----------------------------------------
- Sequence types: one-to-many (image captioning), many-to-one (sentiment, forecasting next value), many-to-many (translation, tagging).
  - Why feedforward fails on sequences: fixed-size input, no memory, no weight sharing across time, order ignored.
  - return_sequences=True returns the output at every step (needed to stack LSTMs); Bidirectional reads the sequence both ways (needs the full sequence); stacked LSTM = deeper temporal features.
  - Stationarity/trend: stationary series have constant mean and variance; remove trend/seasonality by differencing or scaling; check with plots or ADF test.
  - Cell state vs hidden state: cell state is the long-term memory (additive updates → gradient flows); hidden state is the short-term output.
  - Why LSTM solves vanishing gradients: additive cell-state update with a forget gate near 1 gives a near-constant error carousel.
  - Overfitting in RNNs: use dropout/recurrent_dropout, early stopping, fewer units, more data.


Reinforcement learning: more theory [Likely]
----------------------------------------
- RL vs supervised vs unsupervised: RL learns from reward signals through trial and error (delayed, no labels); supervised from labelled data; unsupervised finds structure without labels.
  - Components: agent, environment, state, action, reward, policy π(a|s), value function, (model). Episode: sequence from start to terminal state.
  - Markov property: P(s_t+1|s_t,a_t) is independent of earlier history.
  - MDP tuple: (S, A, P, R, γ). Policy: deterministic (a=π(s)) or stochastic (probabilities). Optimal policy: π*(s)=argmax_aQ*(s,a).
  - Bellman for V*: V*(s)=max_aΣ P(s′|s,a)[R+γV*(s′)].
  - Discount factor: γ near 0 = short-sighted, near 1 = far-sighted; γ<1 keeps returns finite.
  - Credit assignment / sparse reward: hard to know which action caused a delayed reward (FrozenLake); reward shaping helps.
  - Temporal difference: TD error δ=r+γV(s′)−V(s); bootstraps from estimates, learns online, lower variance than Monte Carlo.
  - Learning rate α: large → fast but unstable; small → slow. Limitation of Q-table: memory grows with |S|×|A|; cannot handle continuous states (CartPole) without discretisation or function approximation.
  - Actor-critic: actor = policy, critic = value function; reduces policy-gradient variance.
  - CartPole: state = (position, velocity, angle, angular velocity), actions = left/right, reward +1 per step, ends if pole falls or cart leaves the track or 500 steps.
  - Applications and case studies: game playing (Atari, AlphaGo/AlphaZero), robotics (manipulation, navigation, drones), RLHF for LLMs, autonomous driving, trading, energy management, resource allocation.


Comparison tables often asked [Likely]
----------------------------------------
Topic | A | B |

Batch vs mini-batch vs SGD | Batch: all data per update, stable, slow | SGD: 1 sample, noisy, fast; mini-batch: compromise |

LSTM vs GRU | 3 gates + cell state, more params | 2 gates, fewer params, faster |

Value-based vs policy-based | Learn Q/V, derive policy (Q-learning, DQN) | Learn policy directly (REINFORCE); continuous actions |

Q-table vs DQN | Discrete small spaces, exact | Large/continuous states, approximation, replay + target net |

Monte Carlo vs TD | Wait for episode end, unbiased, high variance | Update each step, bootstrap, lower variance |

Localization vs detection vs segmentation | One object + box / many objects + boxes | Pixel-level labels (semantic / instance) |

Training vs inference (BN, Dropout) | Batch stats / random masks | Running stats / no dropout |


Deployment and business applications of deep learning [Likely]
----------------------------------------
Course outcome includes deploying models. Steps: train and validate → save (model.save('m.keras')) → convert (TF Lite for mobile, TF.js for browser, SavedModel for TF Serving) → expose via an API (Flask/FastAPI/TF Serving) → monitor for data drift and retrain. Business uses: fraud detection, recommendation, demand forecasting (LSTM), quality inspection, chatbots, predictive maintenance, medical imaging.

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


# ESA MODEL PAPER - DEEP LEARNING AND REINFORCEMENT LEARNING
# M.Tech Data Science and AI - Semester II | Sections B and C (80 marks) in ONE cell

########################################################################
# SECTION B: DNN on MNIST (40 marks)
########################################################################
# Dataset: MNIST (tf.keras.datasets.mnist), 10 classes, 28x28 images flattened to 784-d.


########################################################################
# SECTION B - QUESTION 1 (20 marks)
########################################################################
# Build a Deep Neural Network (DNN) using only Dense layers to classify MNIST digits.
# Conditions: Dense layers only (no Conv2D/pooling); minimum 3 hidden layers; use Adam.
# 1. Load MNIST, flatten to 784-d, normalize to [0,1], one-hot encode labels (5 marks)
# 2. Build DNN: 3 hidden layers (256, 128, 64, ReLU) + output (10, softmax). Print summary (5 marks)
# 3. Compile with categorical_crossentropy + Adam, fit 10 epochs with validation split (5 marks)
# 4. Report test accuracy, plot training vs validation accuracy, predict 3 random test images (5 marks)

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

########################################################################
# SECTION B - QUESTION 2 (20 marks)
########################################################################
# Improve the baseline DNN using regularization and hyperparameter tuning.
# 1. Add Dropout (0.3) after each hidden layer and retrain. Compare with baseline (5 marks)
# 2. Add Batch Normalization before each activation and retrain. Compare with baseline and Dropout model (5 marks)
# 3. Try learning rate 0.01, 0.001, 0.0001. Report which works best and why (5 marks)
# 4. Use EarlyStopping (patience=3). Train the best configuration for up to 30 epochs. Report final test
#    accuracy and justify which regularization technique helped the most (5 marks)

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

# Discussion (Q2): Dropout narrows the train-val gap; BatchNorm speeds convergence and stabilises training;
# lr=0.01 is too high (noisy), lr=0.0001 too slow in 10 epochs, lr=0.001 is best; EarlyStopping stops after 3
# epochs without val_loss improvement and restores the best weights. Justify "most helpful" from YOUR printed numbers.

########################################################################
# SECTION C: REINFORCEMENT LEARNING (40 marks)
########################################################################



########################################################################
# SECTION C - QUESTION 1 (20 marks)
########################################################################
# Implement Q-Learning on FrozenLake-v1 (4x4 grid, is_slippery=False).
# 1. Set up environment, define state/action spaces (3 marks)
# 2. Initialize Q-table, implement epsilon-greedy policy (5 marks)
# 3. Q-learning update loop for 1000 episodes (alpha=0.1, gamma=0.99, eps=1.0, decay=0.995, min=0.01) (5 marks)
# 4. Plot cumulative rewards, extract and display optimal policy grid (4 marks)
# 5. What happens when gamma changes from 0.99 to 0.5? Run both and compare (3 marks)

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

# Discussion (C1 step 5): gamma=0.99 values the distant goal reward, so Q-values propagate back along the whole path
# and the policy is correct; gamma=0.5 shrinks the reward by 0.5^steps, so values far from the goal become tiny and
# learning is slower/weaker, though the greedy policy can still reach the goal in this deterministic 4x4 map.

########################################################################
# SECTION C - QUESTION 2 (20 marks)
########################################################################
# Implement a simple Deep Q-Network (DQN) on CartPole-v1 using TensorFlow/Keras.
# 1. Q-Network: 1 hidden layer (32 neurons, ReLU) + output layer (2 neurons, linear). Adam(0.001), MSE (5 marks)
# 2. Replay buffer using deque(maxlen=1000) plus a helper to sample a random batch (5 marks)
# 3. Train 100 episodes: epsilon-greedy (start 1.0, decay 0.995, min 0.01), batch_size=32, gamma=0.99,
#    store experiences, train on random batches (5 marks)
# 4. Evaluate over 10 greedy test episodes. Report average reward. Plot training reward curve (5 marks)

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

# Import required libraries
import numpy as np
import os
import matplotlib.pyplot as plt

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

from sklearn.model_selection import train_test_split


# 1. Load and inspect all arrays
dataset_path = r"C:\Users\bhoom\Downloads\dataset.npz (2)"

X = np.load(os.path.join(dataset_path, "X.npy"), allow_pickle=False)
y = np.load(os.path.join(dataset_path, "y.npy"), allow_pickle=False)

print("Available keys: X.npy, y.npy")

print(f"X: shape={X.shape}, dtype={X.dtype}, ndim={X.ndim}")
print(f"y: shape={y.shape}, dtype={y.dtype}, ndim={y.ndim}")

print("Sample labels:", y.reshape(-1)[:12])


# 2. Assign input and target data
X_KEY = "X.npy"
Y_KEY = "y.npy"

print("Input key:", X_KEY)
print("Target key:", Y_KEY)


# 3. Inspect label format and dimensions
print("X shape:", X.shape, "y shape:", y.shape)

print("Unique labels:", np.unique(y)[:30])

if X.ndim == 4:
    print("Image height, width, channels:", X.shape[1:])
elif X.ndim == 3:
    print("3D input detected")
else:
    print("Non-image or flattened input detected")


# 4. Basic image preprocessing
X = X.astype("float32")

if X.ndim == 3:
    X = X[..., np.newaxis]

if X.ndim == 4 and X.max() > 1.0:
    X /= 255.0


# 5. Label encoding
if y.ndim == 2 and y.shape[1] > 1:
    y_encoded = y.astype("float32")
    num_classes = y.shape[1]
    classes = np.arange(num_classes)
else:
    y = y.reshape(-1)
    classes, y_integer = np.unique(y, return_inverse=True)
    num_classes = len(classes)

    y_encoded = to_categorical(
        y_integer,
        num_classes=num_classes
    )

print("Prepared X:", X.shape)
print("Prepared y:", y_encoded.shape)
print("Number of classes:", num_classes)


# 6. Train-test split
class_ids = np.argmax(y_encoded, axis=1)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=class_ids
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# 7. Build and train the model
model = Sequential([
    Input(shape=X_train.shape[1:]),
    Flatten(),
    Dense(256, activation="relu"),
    Dropout(0.3),
    Dense(128, activation="relu"),
    Dense(num_classes, activation="softmax")
])

model.summary()

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)


# 8. Evaluate model
test_loss, test_accuracy = model.evaluate(
    X_test, y_test, verbose=0
)

print("Test loss:", test_loss)
print("Test accuracy:", test_accuracy)


# 9. Predict results
pred = model.predict(X_test[:5], verbose=0)

print("Predicted classes:",
      classes[np.argmax(pred, axis=1)])

print("Actual classes:",
      classes[np.argmax(y_test[:5], axis=1)])


# 10. Plot accuracy and loss
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.show()

============
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    Input,
    MaxPooling2D,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

model = Sequential([
    Input(shape=X_train.shape[1:]),  # (96, 96, 3)

    Conv2D(32, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D((2, 2)),

    Conv2D(64, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D((2, 2)),

    Conv2D(128, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D((2, 2)),

    GlobalAveragePooling2D(),
    Dense(128, activation="relu"),
    Dropout(0.4),
    Dense(num_classes, activation="softmax"),
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks = [
    EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
]

history = model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.2,
    callbacks=callbacks,
    verbose=1,
)

test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")

================
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Flatten, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2

model = Sequential([
    Input(shape=X_train.shape[1:]),  # (96, 96, 3)
    Flatten(),

    Dense(256, activation="relu", kernel_regularizer=l2(1e-4)),
    BatchNormalization(),
    Dropout(0.5),

    Dense(128, activation="relu", kernel_regularizer=l2(1e-4)),
    BatchNormalization(),
    Dropout(0.4),

    Dense(num_classes, activation="softmax"),
])

model.compile(
    optimizer=Adam(learning_rate=5e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks = [
    EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
]

history = model.fit(
    X_train,
    y_train,
    epochs=40,
    batch_size=32,
    validation_split=0.2,
    callbacks=callbacks,
    verbose=1,
)

test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"DNN Test accuracy: {test_accuracy:.4f}")

```