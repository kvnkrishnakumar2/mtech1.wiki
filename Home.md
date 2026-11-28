
[GenAI_Question_Paper_Mad_Complete_Solved.html](https://github.com/user-attachments/files/35553034/GenAI_Question_Paper_Mad_Complete_Solved.html)



# Q1 :

## 1.a

### i.
Explain the fundamental difference between Discriminative and Generative models with examples. What makes a Generative model suitable for tasks like text generation?

[3 marks]

#####
### Discriminative Models

- Discriminative models learn the relationship between input data (X) and output labels (Y).
- They predict or classify the given input.
- They learn the conditional probability:

$$P(Y|X)$$

**Examples:**
- Logistic Regression
- Decision Trees
- Support Vector Machines (SVM)
- Spam email classification

**Example:** A spam classifier receives an email and predicts whether it is Spam or Not Spam.

### Generative Models

- Generative models learn the underlying data distribution.
- They can generate new data similar to the training data.
- They learn the probability distribution:

$$P(X) \quad \text{or} \quad P(X,Y)$$

**Examples:**
- GPT
- LLaMA
- DALL-E
- Stable Diffusion

**Example:** GPT can generate a new paragraph based on a user's prompt.

### Difference Between Discriminative and Generative Models

| Discriminative Models | Generative Models |
|---|---|
| Classify or predict data. | Generate new data. |
| Learn the relationship between input and output. | Learn the underlying data distribution. |
| Learn P(Y\|X). | Learn P(X) or P(X,Y). |
| Example: Logistic Regression. | Example: GPT. |

### Why are Generative Models Suitable for Text Generation?

Generative models learn language patterns, grammar, context and relationships between words from large amounts of text. They predict the next token based on previous tokens and generate meaningful sentences and paragraphs.

Therefore, generative models are suitable for text generation, summarization, translation and question answering.

---

### ii.
Describe the role of the Transformer architecture in modern LLMs.
Why is the self-attention mechanism critical for LLMs like GPT-4 and LLaMA?

[4 marks]

######

### Transformer Architecture

A Transformer is a deep learning architecture mainly used in modern Large Language Models (LLMs).

It processes text using attention mechanisms instead of depending only on sequential processing like traditional RNNs.

### Main Components of a Transformer

1. **Input Embedding:** Converts input words or tokens into numerical vectors.
2. **Positional Encoding:** Provides information about the position and order of tokens.
3. **Multi-Head Self-Attention:** Identifies relationships between different tokens in a sentence.
4. **Feed Forward Network:** Processes the attention output and learns complex patterns.
5. **Residual Connections & Layer Normalization:** Stabilize training in deep networks.
6. **Output Layer:** Produces the final token predictions.

### Transformer Architecture Flow

```text
        Input Text
            |
            v
      Tokenization
            |
            v
     Input Embedding
            |
            v
    Positional Information
            |
            v
      Self-Attention
            |
            v
    Feed Forward Network
            |
            v
      Output Layer
            |
            v
     Next Token Prediction
```

### Role of the Transformer Architecture in Modern LLMs

- **Core Backbone of LLMs:** Modern generative LLMs such as GPT-4 and LLaMA are built on a **Decoder-Only Transformer** architecture trained via self-supervised learning for autoregressive (token-by-token) text generation.
- **Parallel Processing and Faster Training:** Unlike RNNs and LSTMs that process tokens one at a time, Transformers process sequence tokens in parallel, enabling much faster training on massive datasets.
- **Handling Long-Range Dependencies:** Transformers retain context across long sequences without the severe memory decay seen in recurrent networks.
- **Better Contextual Understanding:** Combining embeddings, positional encodings, attention layers, and feed-forward networks enables LLMs to learn grammar, factual associations, and reasoning across billions of parameters.

### Why Is the Self-Attention Mechanism Critical for LLMs like GPT-4 and LLaMA?

1. **Context-Aware Token Weighting:** Self-attention compares each token against other tokens in the context window and assigns dynamic weights based on relevance, allowing the model to focus on the most important words when predicting the next token.
2. **Long-Range Dependencies and Reference Resolution:** It links related words even when separated by many tokens (for example, associating pronouns like *"it"* or *"its"* back to *"robot"* earlier in the text).
3. **Multi-Head Representation:** Using multiple attention heads in parallel allows the model to capture diverse linguistic patterns simultaneously—such as syntax, semantic similarity, and discourse structure.
4. **Hardware Scalability:** Because self-attention operates via parallel matrix computations rather than sequential recurrence, models like GPT-4 and LLaMA can scale efficiently to billions of parameters and long prompts.

**Conclusion:** The Transformer architecture provides the scalable, parallelizable foundation of modern LLMs, while self-attention is critical because it enables models like GPT-4 and LLaMA to model long-range context accurately and generate coherent text.

## 1.b

Identify suitable models for each of the following modalities:
i) Text-to-Text, ii) Image-to-Vector , iii) Audio-to-Text

[6 marks]

#####
Different AI models are designed to process different types of data.

### 1. Text-to-Text Models

- These models take text as input and generate text as output.
- They are used for summarization, translation, question answering and text generation.

**Suitable Models:**
- T5
- FLAN-T5
- BART
- GPT

**Example:**

Input: "Translate Hello into French."

Output: "Bonjour."

### 2. Image-to-Vector Models

- These models convert images into numerical vector representations called embeddings.
- These vectors capture visual features such as shapes, objects, colours and patterns.
- They are useful for image similarity search and image retrieval.

**Suitable Models:**
- ResNet
- Vision Transformer (ViT)
- CLIP

**Example:**

Input: A photograph of a dog.

Output: A numerical vector representing the image.

### 3. Audio-to-Text Models

- These models convert spoken audio into written text.
- They are also known as Automatic Speech Recognition (ASR) models.
- They are used in voice assistants, transcription and speech-to-text applications.

**Suitable Models:**
- Whisper
- Wav2Vec2
- DeepSpeech

**Example:**

Input: Audio containing "What is Artificial Intelligence?"

Output: "What is Artificial Intelligence?"

### Summary Table

| Modality | Input | Output | Suitable Models |
|---|---|---|---|
| Text-to-Text | Text | Text | T5, BART, GPT |
| Image-to-Vector | Image | Numerical vector | CLIP, ResNet, ViT |
| Audio-to-Text | Audio | Text | Whisper, Wav2Vec2 |

---

## 1.c

You are designing a chatbot for customer support.

The initial prompts are vague, leading to irrelevant responses.

Demonstrate with examples how you would improve this using:  

(i) Zero-shot prompting with better instruction clarity

[3 marks]


(ii) Few-shot learning with 2-3 examples to guide the model

[3 marks].


What trade-off do you observe?


#####

### (i) Zero-shot prompting with better instruction clarity [3 Marks]

### Zero-Shot Prompting

Zero-shot prompting means giving the model a clear instruction without providing any examples.

The model uses its pre-trained knowledge to generate the response.

**Vague Prompt:**

"Help the customer."

This prompt is unclear because it does not explain the role, task or expected response.

**Improved Zero-Shot Prompt:**

"You are a polite customer-support assistant for an online shopping website. Answer customer questions about orders, delivery and returns. Provide clear and short answers. If you do not know the answer, politely ask the customer to contact support."

**Example:**

Customer: "Where is my order?"

Chatbot: "I'd be happy to help you track your order. Please share your order ID."

**Advantages:**

1. Easy to implement.
2. Does not require example inputs and outputs.
3. Saves prompt space.

---

### (ii) Few-shot learning with 2–3 examples to guide the model. What trade-off do you observe? [3 Marks]

### Few-Shot Prompting

Few-shot prompting means providing a few input-output examples in the prompt so that the model understands the expected response pattern.

**Example Prompt:**

"You are a polite customer-support assistant. Follow the response style shown below.

Example 1:

Customer: Where is my order?

Assistant: Please share your order ID so I can help you track your delivery.

Example 2:

Customer: How can I return a product?

Assistant: You can request a return through the Orders section of your account. Please check the return eligibility of the product.

Example 3:

Customer: I received a damaged product.

Assistant: I am sorry for the inconvenience. Please share your order ID and a photograph of the damaged product so we can assist you.

Now answer:

Customer: My product has not arrived."

**Expected Response:**

"I'm sorry for the delay. Please share your order ID so I can check the delivery status."

### Trade-off Between Zero-Shot and Few-Shot Prompting

| Zero-Shot Prompting | Few-Shot Prompting |
|---|---|
| Does not require examples. | Requires examples. |
| Uses less prompt space. | Uses more prompt space. |
| Quick and simple. | Provides better guidance on response style. |
| May produce inconsistent responses. | Can produce more consistent responses. |

**Conclusion:** Zero-shot prompting is simpler and faster, whereas few-shot prompting provides better control over the response format and behaviour. However, few-shot prompting uses more tokens and prompt space.

---

## 1.d

Scenario: Your organization is choosing between API-based LLMs and self-hosted.

Discuss the latency, scalability, and update strategy implications for:  

(i) A real-time customer-support chatbot that generates responses to customer queries

[3 marks]

(ii) A batch-processing pipeline that summarizes a large collection of business documents

[3 marks].

#####
### (i) A real-time customer-support chatbot that generates responses to customer queries [3 Marks]

### API-Based LLM

- The organization sends customer queries to an external LLM provider through an API.
- The provider manages the model infrastructure and updates.
- It is easy to integrate and maintain.
- However, network latency and API response time may affect real-time performance.
- Scalability is generally easier because the provider manages the infrastructure.

### Self-Hosted LLM

- The organization deploys and manages the LLM on its own servers or cloud infrastructure.
- It provides greater control over model configuration and customer data.
- It can reduce external network dependency.
- However, the organization must manage GPUs, servers and maintenance.
- Scaling requires additional infrastructure.

### Comparison for a Real-Time Chatbot

| Factor | API-Based LLM | Self-Hosted LLM |
|---|---|---|
| Latency | Depends on network and API response time. | Can provide lower network latency when deployed near the application. |
| Scalability | Easier through provider infrastructure and usage limits. | Requires additional computing resources. |
| Updates | Provider manages model updates. | Organization manages model updates. |

**Conclusion:** An API-based LLM is suitable when quick deployment and easy scalability are important. A self-hosted LLM is useful when greater control over data, infrastructure and model behaviour is required.

---

### (ii) A batch-processing pipeline that summarizes a large collection of business documents [3 Marks]

A batch-processing pipeline processes a large number of documents together rather than responding to each user immediately.

### API-Based LLM

- Documents are sent to the external LLM API in batches.
- It avoids the need to maintain GPU infrastructure.
- Processing can be scaled using multiple API requests, subject to provider rate limits.
- The organization must consider API costs, rate limits and network delays.
- Model updates are managed by the provider.

### Self-Hosted LLM

- The organization deploys the model on its own infrastructure.
- Large numbers of documents can be processed using available GPU resources.
- It provides greater control over data and processing.
- The organization must manage hardware, memory and maintenance.
- Model updates and version control are handled internally.

### Comparison for Batch Processing

| Factor | API-Based LLM | Self-Hosted LLM |
|---|---|---|
| Latency | Depends on API response time and rate limits. | Can be optimized for large batch workloads. |
| Scalability | Easy to scale, subject to API quotas. | Depends on available hardware and GPU resources. |
| Updates | Provider manages updates. | Organization manages updates. |

**Conclusion:** API-based LLMs are suitable for organizations that want to avoid infrastructure management. Self-hosted LLMs are suitable when data privacy, infrastructure control and predictable large-scale processing are important.

# Q2 : 25 Marks

## 2.a

### i.
Explain what Parameter-Efficient Fine-Tuning (PEFT) solves compared to traditional full fine-tuning.

Why is this critical for tuning large models like LLaMA?

[3 marks]

#####
**Parameter-Efficient Fine-Tuning (PEFT)** is a technique used to adapt a pre-trained language model to a specific task by training only a small number of additional or selected parameters instead of updating all the model weights.

### Full Fine-Tuning vs PEFT

| Full Fine-Tuning | Parameter-Efficient Fine-Tuning (PEFT) |
|---|---|
| Updates all model parameters. | Updates only a small number of parameters. |
| Requires high GPU memory and computational resources. | Requires less GPU memory and computation. |
| Training and storage costs are high. | Training and storage costs are lower. |
| A separate complete model may need to be stored for each task. | Small task-specific adapters can be stored separately. |

### Why is PEFT important for large models like LLaMA?

1. LLaMA contains billions of parameters, making full fine-tuning computationally expensive.
2. PEFT reduces GPU memory requirements and training time.
3. It allows fine-tuning on limited hardware.
4. It makes it easier to maintain different task-specific versions of a model.

**Example:** A pre-trained LLaMA model can be adapted for customer support by training only a small set of additional parameters instead of updating the entire model.

### ii.

Explain the principle behind LoRA. Why does LoRA train small adapter matrices instead of updating all model weights?

[2 Marks]

#####
**LoRA (Low-Rank Adaptation)** is a PEFT technique that freezes the original pre-trained model weights and introduces small trainable matrices to learn task-specific changes.

Instead of updating the original weight matrix, LoRA represents the weight update using two smaller matrices.

The updated weight matrix is:

$$
W' = W + \Delta W
$$

Where:

$$
\Delta W = BA
$$

Therefore:

$$
W' = W + BA
$$

- $W$ = Original pre-trained weight matrix (frozen).
- $A$ and $B$ = Small trainable low-rank matrices.
- $BA$ = Learned weight update.

### Why are small adapter matrices used?

1. They contain fewer trainable parameters than the original weight matrix.
2. They reduce GPU memory requirements and computational cost.
3. They preserve the knowledge stored in the original pre-trained model.
4. They allow efficient task-specific fine-tuning.

**Example:** Instead of updating a large weight matrix of size $1000 \times 1000$, LoRA can represent the update using two smaller matrices with rank 8.

## 2.b

### i.

What is QLoRA and how does it differ from standard LoRA?

[3 marks]

#####

**QLoRA (Quantized Low-Rank Adaptation)** is a parameter-efficient fine-tuning technique that combines model quantization with LoRA.

It loads the pre-trained model in low-bit precision, generally 4-bit, while training small LoRA adapter matrices.

### LoRA vs QLoRA

| LoRA | QLoRA |
|---|---|
| Uses the pre-trained model in its original or higher precision. | Loads the pre-trained model in quantized 4-bit precision. |
| Freezes original model weights and trains LoRA adapters. | Freezes quantized base-model weights and trains LoRA adapters. |
| Requires comparatively more GPU memory. | Requires significantly less GPU memory. |
| Suitable when sufficient GPU memory is available. | Suitable when GPU memory is limited. |

### Key point

- **LoRA:** Reduces the number of trainable parameters.
- **QLoRA:** Reduces memory usage further by quantizing the base model and training LoRA adapters.

### ii.

Under what scenarios would you choose QLoRA over LoRA, and what quantization techniques does QLoRA employ?

[4 marks]

#####

QLoRA is preferred in the following situations:

1. **Limited GPU memory:** When the available GPU memory is insufficient to load a large model in full precision.
2. **Large language models:** When fine-tuning models containing billions of parameters, such as 7B or 13B models.
3. **Cost reduction:** When training needs to be performed using limited or low-cost GPU resources.
4. **Efficient fine-tuning:** When we want to adapt a large pre-trained model without updating all its parameters.

### Quantization techniques used in QLoRA

**1. 4-bit NormalFloat (NF4)**

- NF4 is a 4-bit quantization format designed for normally distributed model weights.
- It reduces the memory required to store model parameters.

**2. Double Quantization**

- It quantizes the quantization constants themselves.
- This further reduces memory consumption.

**3. Paged Optimizers**

- Paged optimizers use memory paging to manage optimizer memory.
- They help handle memory spikes during training.

### Conclusion

QLoRA makes it possible to fine-tune large language models using limited GPU memory while retaining the benefits of LoRA.

## 2.c

Scenario: You are planning to fine-tune a 13B-parameter LLaMA model using LoRA for an instruction following task.

You have two constraints:

  (i) limited GPU memory (16 GB VRAM), and

  (ii) faster training convergence.

Your initial hyperparameters are learning_rate = 1e-4, rank = 16, alpha = 32, and epochs = 3.
    
Suggest three appropriate hyperparameter adjustments.

For each adjustment, specify the new value and explain how it helps address either the GPU-memory constraint or faster convergence.

[7 marks]

#####

You have two constraints:

1. Limited GPU memory (16 GB VRAM).
2. Faster training convergence.

Initial hyperparameters:

- Learning rate = $1 \times 10^{-4}$
- Rank = 16
- Alpha = 32
- Epochs = 3

Suggest three appropriate hyperparameter adjustments. For each adjustment, specify the new value and explain how it helps address either the GPU-memory constraint or faster convergence. [7 Marks]

### Suggested hyperparameter adjustments

**Adjustment 1: Reduce LoRA Rank**

- Original rank = 16
- New rank = 8

**Explanation:**

- LoRA rank controls the size of the trainable adapter matrices.
- Reducing the rank from 16 to 8 decreases the number of trainable parameters.
- This reduces memory consumption and computational requirements.
- It helps fine-tune the model using limited GPU memory.

To maintain the same alpha-to-rank ratio:

- Original alpha = 32
- New alpha = 16

$$
\frac{\alpha}{r} = \frac{32}{16} = 2
$$

$$
\frac{\alpha}{r} = \frac{16}{8} = 2
$$

**Adjustment 2: Increase Learning Rate**

- Original learning rate = $1 \times 10^{-4}$
- New learning rate = $2 \times 10^{-4}$

**Explanation:**

- Learning rate controls the size of parameter updates during training.
- A moderately higher learning rate can help the model reach a useful solution in fewer training steps.
- It may improve convergence speed.
- However, the learning rate should be monitored to avoid unstable training or overshooting.

**Adjustment 3: Reduce Per-Device Batch Size**

- New per-device batch size = 1

**Explanation:**

- Batch size determines the number of training examples processed at a time.
- Reducing the batch size decreases the GPU memory required for each training step.
- It helps prevent GPU out-of-memory errors when working with a 13B model and 16 GB VRAM.
- Gradient accumulation can be used to maintain a larger effective batch size without increasing the memory required for each step.

For example:

$$
\text{Effective Batch Size}
=
\text{Batch Size} \times \text{Gradient Accumulation Steps}
$$

With batch size 1 and gradient accumulation steps 4:

$$
1 \times 4 = 4
$$

### Summary of adjusted hyperparameters

| Hyperparameter | Initial Value | Suggested Value | Benefit |
|---|---:|---:|---|
| LoRA Rank | 16 | 8 | Reduces trainable parameters and memory |
| LoRA Alpha | 32 | 16 | Maintains the same alpha-to-rank ratio |
| Learning Rate | 0.0001 | 0.0002 | May improve convergence speed |
| Per-device Batch Size | Not specified | 1 | Reduces GPU memory usage |

**Additional practical consideration:** For a 13B model with only 16 GB VRAM, use QLoRA with 4-bit NF4 quantization, gradient checkpointing, and memory-efficient optimizers where supported. These techniques help make fine-tuning feasible. The suggested learning rate should be validated during training.

## 2.d

Explain the workflow: Supervised Fine-Tuning (SFT) → Reward Modeling → PPO (Reinforcement Learning).
    
Why is alignment through this multi-stage process necessary for models like ChatGPT and Claude, and what role do human preferences play?

[6 marks]


#####

**Alignment** is the process of training a language model to generate responses that are helpful, honest, and harmless (HHH), consistent with human values and expectations.

A common approach to alignment is Reinforcement Learning from Human Feedback (RLHF).

It involves three major stages:

### 1. Supervised Fine-Tuning (SFT)

- The pre-trained language model is trained using high-quality, human-written instruction-response examples (demonstrations).
- The model learns how to follow instructions and generate useful responses.
- It provides the initial instruction-following capability.

**Example:**

Input: "Explain Artificial Intelligence in simple words."

Expected response: A clear and simple explanation of Artificial Intelligence.

### 2. Reward Modeling

- The SFT model generates multiple responses for the same prompt.
- Human evaluators compare and rank these responses based on quality (accepted vs. rejected generations).
- The human preference data is used to train a Reward Model (created by replacing the LLM's language-modeling head with a quality-scoring head).
- The Reward Model learns to assign higher scalar scores to preferred responses than to rejected ones.

**Example:**

For the same question:

- Response A: Clear, accurate, and helpful.
- Response B: Irrelevant and confusing.

A human evaluator prefers Response A, so the Reward Model learns to give it a higher reward score.

### 3. Proximal Policy Optimization (PPO)

- PPO is a reinforcement learning (policy gradient) algorithm used to optimize the language model policy using reward scores.
- The model generates responses and receives rewards from the frozen Reward Model.
- The model is updated using a clipped objective to maximize expected rewards while preventing overly large, unstable parameter shifts.
- A **KL-divergence penalty** against a frozen copy of the reference SFT model is included:

$$\text{Objective}(x, y) = r_\phi(x, y) - \beta D_{KL}(\pi_\theta(y|x) \parallel \pi_{SFT}(y|x))$$

This prevents reward hacking and keeps outputs coherent and close to natural instruction-following behavior.

### Overall RLHF Workflow

```text
       Pre-trained Language Model
                   |
                   v
       Supervised Fine-Tuning (SFT)
                   |
                   v
        Generate Multiple Responses
                   |
                   v
          Human Preference Ranking
                   |
                   v
             Reward Model
                   |
                   v
          PPO Reinforcement Learning
                   |
                   v
          Aligned Language Model
                   |
                   v
       Helpful, Safe and Relevant Output
```

### Why Is Multi-Stage Alignment Necessary for Models like ChatGPT and Claude?

1. **Limitations of Pre-Training Alone:**
   - Pre-training only optimizes next-token prediction on large internet datasets. It does not teach what responses are useful, truthful, or safe.
   - Without alignment, models suffer from hallucinations, biased or harmful outputs, sycophancy, poor adherence to complex constraints, and vulnerability to adversarial prompts.

2. **Limitations of SFT Alone:**
   - SFT relies on static human-written demonstration datasets, which are expensive to scale and cover only a tiny portion of the vast prompt space.
   - Implicit behaviors such as neutrality, safety boundaries, and relative response quality are difficult to teach through fixed demonstrations alone.

3. **Real-World Alignment in ChatGPT and Claude:**
   - **ChatGPT** combines SFT, Reward Modeling, and PPO (RLHF) to turn raw language modeling capability into a safe, helpful conversational assistant.
   - **Claude** uses **Constitutional AI**, where the model critiques and refines its outputs according to an explicit set of ethical principles (a constitution) alongside preference-based optimization, emphasizing safety and controllability.

### Role of Human Preferences in Alignment

- **Capturing Nuanced Quality:** Human evaluators compare and rank multiple candidate responses for the same prompt (which is much easier and more scalable than writing ideal answers from scratch for every possible prompt).
- **Encoding Human Values into the Reward Signal:** These pairwise rankings train the Reward Model to quantify helpfulness, honesty, safety, and relevance as a scalar reward score.
- **Guiding Policy Optimization:** During PPO, this learned preference signal encourages preferred outputs and penalizes poor or unsafe ones, leading to higher response quality, improved safety, better alignment with user intent, and more natural communication.

**Conclusion:** Multi-stage alignment bridges the gap between raw predictive capability and desired human-aligned behavior, with human preferences serving as the core signal that shapes models like ChatGPT and Claude to be helpful, honest, and harmless.

# Q3 : 25 Marks

## 3.a

### i.

Explain what embeddings are and how they transform text into vector representations suitable for retrieval.

[3 marks]

#####

**Embeddings** are numerical vector representations of text, words, sentences, or documents. They capture the semantic meaning and contextual information of the text.

An embedding model converts text into a fixed-length numerical vector that can be stored and compared in a vector database.

### How are text embeddings generated?

1. **Input Text:** A user provides a sentence or document.
2. **Tokenization:** The text is divided into smaller units called tokens.
3. **Embedding Generation:** An embedding model converts the text into a numerical vector.
4. **Vector Storage:** The generated vector is stored in a vector database for efficient retrieval.

**Example:**

Text 1: "The patient has a headache."

Text 2: "The person is suffering from head pain."

Although the words are different, their meanings are similar. An embedding model generates vectors that are likely to be close to each other in vector space.

Mathematically, a text embedding can be represented as:

$$
E(x) = [v_1, v_2, v_3, \ldots, v_n]
$$

Where:
- $E(x)$ = Embedding of the input text.
- $v_1, v_2, \ldots, v_n$ = Numerical vector values.
- $n$ = Dimension of the embedding vector.

**Conclusion:** Embeddings convert text into numerical vectors that allow systems to retrieve information based on meaning rather than exact word matching.

### ii.

Why is semantic similarity (via embeddings) preferable to keyword-based retrieval in a Retrieval Augmented Generation (RAG) pipeline?

[4 marks]

#####

In Retrieval-Augmented Generation (RAG), embeddings are used to retrieve documents that are semantically related to a user's query.

### Keyword-Based Retrieval vs Semantic Retrieval

| Keyword-Based Retrieval | Semantic Retrieval |
|---|---|
| Searches using exact or matching keywords. | Searches based on meaning and context. |
| May fail when different words express the same meaning. | Can identify similar meanings even when words differ. |
| Does not always understand the context of a query. | Captures semantic relationships between words and sentences. |
| May return irrelevant documents containing matching keywords. | Can retrieve more contextually relevant documents. |

### Why are embeddings better?

1. **Understands Meaning:** Embeddings identify the meaning of a sentence rather than simply matching individual words.

2. **Handles Synonyms:** They can retrieve relevant information even when the query uses different words from the document.

3. **Context Awareness:** They capture relationships between words and sentences, improving retrieval relevance.

4. **Improved RAG Accuracy:** Relevant documents provide better context to the LLM, helping it generate more accurate and meaningful responses.

### Example

User Query: "What are the symptoms of a heart attack?"

A keyword-based system may search only for documents containing the exact phrase "heart attack symptoms."

An embedding-based system may also retrieve documents containing phrases such as:
- Signs of myocardial infarction.
- Chest pain and shortness of breath.
- Warning signs of a cardiac emergency.

**Conclusion:** Semantic retrieval improves the quality of RAG systems by finding relevant information based on meaning, even when the query and documents use different words.

## 3.b

What is HNSW (Hierarchical Navigable Small World) in a vector database?

Briefly explain how HNSW based search differs from general/exhaustive vector search in terms of how the relevant vectors are identified.

[6 marks]

#####

**HNSW (Hierarchical Navigable Small World)** is an approximate nearest-neighbor (ANN) search algorithm used in vector databases to find similar vectors efficiently.

It organizes vectors into multiple hierarchical graph layers. Each vector is represented as a node, and connections between similar vectors are represented as edges.

### Structure of HNSW

HNSW consists of multiple graph layers:

1. **Upper Layers:** Contain fewer nodes and longer-range connections. They help the search move quickly across the vector space.
2. **Lower Layers:** Contain more nodes and denser connections, allowing detailed searching.
3. **Base Layer:** Contains all indexed vectors and provides detailed nearest-neighbor searching.

### How does HNSW search work?

1. The query is first converted into an embedding vector.
2. The search starts from an entry point in the uppermost graph layer.
3. It moves through connected nodes to find vectors closer to the query vector.
4. It moves down through the hierarchy to lower layers.
5. At the base layer, it explores nearby candidate vectors.
6. It returns the top-k most relevant vectors.

### HNSW vs General (Exhaustive) Vector Search

| Exhaustive Vector Search | HNSW Search |
|---|---|
| Compares the query with every stored vector. | Navigates through a hierarchical graph of connected vectors. |
| Finds exact nearest neighbors. | Finds approximate nearest neighbors. |
| Computationally expensive for large datasets. | Faster for large datasets in many practical situations. |
| Search time increases significantly as the dataset grows. | Avoids comparing against every vector. |
| Suitable for smaller datasets or exact search requirements. | Suitable for large-scale vector databases. |

### Technical Concept

A common similarity measure is cosine similarity:

$$
\text{Cosine Similarity}(A,B) =
\frac{A \cdot B}{\|A\|\|B\|}
$$

Where:
- $A$ = Query embedding.
- $B$ = Stored document embedding.
- $A \cdot B$ = Dot product of the vectors.
- $\|A\|$ and $\|B\|$ = Vector magnitudes.

A higher cosine similarity generally indicates greater semantic similarity.

### Advantages of HNSW

- Faster nearest-neighbor retrieval.
- Efficient for large vector datasets.
- Reduces the need to compare every stored vector.
- Provides a useful balance between search speed and retrieval accuracy.

**Limitation:** HNSW is an approximate search method, so it may not always return the exact nearest neighbors. It also requires additional memory to store graph connections.

**Conclusion:** HNSW improves vector search efficiency by using hierarchical graph navigation instead of comparing the query against every stored vector.

## 3.c

Scenario: You are building an end-to-end RAG pipeline for a medical knowledge base.

A user asks: “What are the contraindications for Aspirin?”

(i) Outline the main steps from the user query to the final LLM response, including document chunking, embedding, retrieval, and answer generation.

[4 marks]


(ii) Identify one possible failure in the retrieval stage and suggest one suitable solution.

[3 marks]

#####

### (i) Main Steps in the End-to-End Medical RAG Pipeline [4 Marks]

A **Retrieval-Augmented Generation (RAG)** system combines external information retrieval with a Large Language Model (LLM) so that answers are grounded in verified medical sources rather than relying solely on the LLM's static training weights.

#### Offline / Indexing Phase (Knowledge Base Preparation)

1. **Document Collection and Chunking:**
   - Medical documents, clinical guidelines, drug monographs, and peer-reviewed journals are collected.
   - Because Transformer models have finite context windows and long documents cover multiple subtopics, each document is split into smaller, semantically focused chunks (e.g., paragraphs or overlapping sentence windows) along with metadata (such as drug name and section heading).
   - *Example:* An Aspirin monograph is split into distinct chunks covering indications/uses, dosage, side effects, drug interactions, and **contraindications**.

2. **Embedding Generation and Vector Database Storage:**
   - Each document chunk is passed through an embedding model to convert its text into a dense numerical vector capturing its semantic meaning.
   - These vectors, along with the original chunk text and metadata, are indexed and stored in a **Vector Database** (e.g., using HNSW indexing for fast similarity search).

#### Online / Query Processing Phase

3. **Query Embedding and Retrieval:**
   - The user's query — *"What are the contraindications for Aspirin?"* — is transformed into a query embedding vector using the same embedding model.
   - The vector database performs a **similarity search** (e.g., Cosine Similarity or Euclidean Distance) to retrieve the top-$k$ document chunks closest in vector space to the query (such as chunks detailing Aspirin contraindications like active gastrointestinal bleeding, peptic ulcers, aspirin-exacerbated respiratory disease, or Reye's syndrome in children).
   - Optionally, a **reranking model** (such as a cross-encoder) re-scores these candidate chunks against the query to place the most relevant contraindication passages at the top.

4. **Prompt Augmentation and Answer Generation:**
   - The retrieved medical chunks are injected into the LLM prompt alongside the user's original question as grounding context (**Augment**).
   - The LLM reads both the query and the retrieved context to **Generate** an accurate, clear, and source-grounded response listing the contraindications for Aspirin (with citations to the retrieved clinical sources).

```text
             DOCUMENT INDEXING (OFFLINE)
                          |
                          v
               Medical Knowledge Base
                          |
                          v
                 Document Chunking
                          |
                          v
                  Embedding Model
                          |
                          v
                  Vector Database
                          |
                          v
              QUERY PROCESSING (ONLINE)
                          |
                          v
     User Query ("Contraindications for Aspirin?")
                          |
                          v
                  Query Embedding
                          |
                          v
            Similarity Search (Vector DB)
                          |
                          v
         Retrieve Top-k Relevant Chunks
           (Optional: Reranking Stage)
                          |
                          v
         Augment Prompt (Query + Context)
                          |
                          v
                  LLM Generation
                          |
                          v
          Grounded Final Medical Answer
```

---

### (ii) Possible Retrieval Failure and Suitable Solution [3 Marks]

#### Possible Retrieval Failure: Irrelevant or Low-Precision Chunks (Semantic Drift / Domain Vocabulary Mismatch)

- **What goes wrong:** Dense embedding retrieval may retrieve chunks that are broadly about *"Aspirin"* (such as dosage, history, or general benefits) or about *"contraindications"* of a different NSAID (like Ibuprofen), while missing or ranking lower the exact chunk detailing **Aspirin's contraindications**.
- **Why it happens:**
  - General-purpose embedding models can experience performance drops in specialized unseen domains (like clinical pharmacology) and struggle with exact entity/drug-name matching.
  - Poor chunking (e.g., splitting a contraindications section without attaching the drug name *"Aspirin"* as a title or overlapping context) causes chunks to lose critical context, so their embeddings do not match the query well.
  - Because top-$k$ search always returns $k$ neighbors even if no strong match exists, irrelevant or low-similarity passages can enter the LLM's prompt, leading to incomplete answers or hallucinations.

#### Suitable Solution: Two-Stage Retrieval with Re-Ranking (and/or Hybrid Search with Similarity Thresholding)

1. **Add a Re-Ranking Stage (Cross-Encoder Reranker):**
   - Retrieve a slightly broader initial set of candidate chunks in Stage 1 (using dense retrieval or **hybrid search** combining dense embeddings with keyword search like BM25 so the exact drug name *"Aspirin"* and clinical terms are preserved).
   - Pass the query and initial candidates to a **second-stage reranking model** (e.g., a cross-encoder), which scores each query-chunk pair deeply for exact relevance and reorders them so only the highest-relevance *Aspirin contraindications* chunks reach the LLM.
2. **Supporting Controls (Context-Aware Chunking & Similarity Thresholds):**
   - Prepend document/section titles (e.g., *"Aspirin — Contraindications"*) to each chunk and use overlapping chunks so clinical context is never lost across boundaries.
   - Apply a **minimum similarity threshold** and **metadata filtering** (e.g., filtering by drug name) so low-relevance chunks are rejected rather than passed to the LLM.

**Conclusion:** Combining hybrid retrieval with a cross-encoder reranker (alongside metadata/title-enriched chunks and similarity thresholds) directly prevents irrelevant medical passages from reaching the LLM and ensures safe, accurate clinical responses.

## 3.d

Explain the role of chunking in a RAG system.

Compare the “one vector per document” and “multiple vectors per document” approaches, and explain why chunking generally improves retrieval quality.

[5 marks]

#####

### Role of Chunking in a RAG System

**Chunking** is the process of splitting long documents into smaller, manageable text segments (such as sentences, paragraphs, or overlapping windows of 3–8 sentences) before converting them into embeddings and indexing them in a vector database.

Chunking serves three essential roles in a RAG pipeline:
1. **Overcoming Context Window Limits:** Transformer-based embedding models and LLMs have fixed maximum token limits; full documents often exceed what an embedding model can process without truncating content.
2. **Focused Semantic Representation:** Long documents typically discuss many distinct topics. Breaking them into smaller chunks ensures each embedding vector represents a specific, coherent concept rather than a diluted mixture of unrelated ideas.
3. **Precise Context Injection:** Retrieving only the specific relevant chunks keeps the LLM's prompt concise, lowers token cost and latency, and reduces noise that could distract the model during answer generation.

---

### Comparison: "One Vector per Document" vs. "Multiple Vectors per Document"

| Aspect | One Vector per Document | Multiple Vectors per Document (Chunking) |
|---|---|---|
| **How It Works** | Represents an entire document as a single embedding—either by embedding only a portion (e.g., title/introduction) or by averaging embeddings of parts into one vector. | Splits the document into smaller chunks (paragraphs, sections, or overlapping windows) and generates a separate embedding vector for each chunk. |
| **Information Coverage** | **Poor:** Truncating ignores most of the document, while averaging compresses multiple topics together, causing severe information loss. | **High:** Every section and concept across the entire document is explicitly represented and searchable. |
| **Semantic Precision** | **Low:** A single vector blurs diverse topics together, making it hard to match specific, fine-grained user queries. | **High:** Each vector captures an individual concept cleanly, enabling accurate matching against targeted queries. |
| **Retrieval Granularity** | Returns the entire document, which may flood or exceed the LLM's context window with irrelevant text. | Returns only the most relevant passages, giving the LLM clean, focused grounding context. |
| **Storage & Index Size** | Fewer vectors to store and index (lower storage overhead). | More vectors to store and index (higher storage and indexing overhead, effectively handled by ANN indexes like HNSW). |

---

### Why Chunking Generally Improves Retrieval Quality

1. **Prevents Information Loss and Semantic Dilution:** Instead of compressing an entire multi-page document into one averaged vector (where specific facts get drowned out), chunking preserves fine-grained meanings in dedicated vectors.
2. **Captures Individual Concepts for an Expressive Search Index:** Each chunk aligns closely with specific subtopics (for example, a single section of a Wikipedia article or clinical guideline), producing higher similarity scores when a user asks a targeted question.
3. **Preserves Surrounding Context via Smart Chunking Strategies:**
   - Purely sentence-level chunking can be too granular and miss context, whereas paragraph-level or 3–8 sentence chunks maintain complete ideas.
   - Using **overlapping windows** (including adjacent sentences before and after each chunk) and **prepending the document title** prevents important context from being severed at chunk boundaries.
4. **Improves Downstream LLM Generation:** Passing concise, highly relevant chunks rather than bloated full documents reduces noise and hallucinations, improving faithfulness and answer accuracy.

**Conclusion:** While "one vector per document" suffers from truncation and compression loss, the "multiple vectors per document" chunking approach builds a far more expressive search index and delivers focused, accurate context—significantly improving overall RAG retrieval and generation quality.

# Q4 : 25 Marks

## 4.a

### i.

Define an AI agent and explain how it differs from a traditional LLM.

[3 marks]

#####
An **AI Agent** is an intelligent system that can perceive its environment, understand user goals, plan actions, use external tools, and execute tasks autonomously to achieve a specific objective.

An AI agent can interact with external systems such as databases, APIs, search engines, and other software applications.

### Difference Between an AI Agent and a Traditional LLM

| Traditional LLM | AI Agent |
|---|---|
| Generates responses based on user prompts. | Performs actions to achieve a given goal. |
| Mainly produces text-based outputs. | Can use tools such as APIs, databases, and search engines. |
| Usually responds to one prompt at a time. | Can perform multiple steps to complete a task. |
| Does not necessarily interact with external systems. | Can interact with external systems and retrieve real-time information. |
| Limited autonomous decision-making. | Can plan, execute, observe results, and modify actions. |

### Example

**Traditional LLM:**

User: "Find the latest research papers on Artificial Intelligence."

The LLM may provide an answer based on its existing knowledge.

**AI Agent:**

The agent can:
1. Understand the user's request.
2. Search research databases.
3. Retrieve the latest research papers.
4. Evaluate and select relevant papers.
5. Summarize the selected papers.
6. Present the results to the user.

**Conclusion:** A traditional LLM primarily generates responses, whereas an AI agent uses an LLM along with tools, planning, and execution capabilities to complete multi-step tasks.

### ii.

Explain the roles of the Planner, Executor, Memory, and Feedback Loop in an Agentic AI system.

[4 marks]

#####


An Agentic AI system consists of different components that work together to complete complex tasks.

### 1. Planner

- Understands the user's objective.
- Breaks a complex task into smaller steps.
- Decides the sequence of actions required.
- Selects suitable tools for completing the task.

**Example:** For finding research papers, the planner decides to search databases, filter papers, and summarize the top results.

### 2. Executor

- Performs the actions decided by the planner.
- Interacts with external tools, APIs, and databases.
- Collects information and executes the planned steps.

**Example:** The executor uses a search API to retrieve research papers.

### 3. Memory

- Stores previous interactions, observations, and useful information.
- Helps the agent maintain context across multiple steps.
- Avoids repeating previously completed actions unnecessarily.

**Types of Memory:**
- **Short-term memory:** Stores information related to the current task or conversation.
- **Long-term memory:** Stores useful information that can be reused in future tasks.

### 4. Feedback Loop

- Evaluates the results obtained after executing an action.
- Checks whether the result satisfies the user's objective.
- If the result is incorrect or incomplete, the agent modifies its plan and tries again.

**Example:** If the search results are irrelevant, the agent changes the search keywords and performs another search.

### Overall Workflow

```text
          User Goal
              |
              v
            Planner
              |
              v
           Executor
              |
              v
       External Tools / APIs
              |
              v
          Observation
              |
              v
       Feedback and Evaluation
              |
        +-----+------+
        |            |
      Good         Poor
     Result       Result
        |            |
        v            v
    Final Answer   Re-plan
                     |
                     v
                  Executor

       Memory supports the process
       by storing useful information.
```

**Conclusion:** Together, these four components create a continuous iterative cycle (**Planner → Executor → Result → Feedback → Updated Plan**), backed by short-term and long-term memory, allowing Agentic AI systems to decompose goals, act via tools, and adapt dynamically.

## 4.b

An agent receives the query: "Find the top 3 research papers on Graph Neural Networks and summarize them."

Explain how the Planner and Executor would work together to accomplish this task.

Identify the sequence of actions the agent should perform and explain how the feedback loop can help if the retrieved results are poor.

[6 marks]

#####

### 1. How the Planner and Executor Work Together

In a single-agent (or Plan-and-Execute) architecture, the **Planner** and **Executor** collaborate in an iterative back-and-forth cycle supported by memory:

- **Planner (Reasoning & Decomposition):** Powered by the LLM core, the Planner interprets the high-level user goal (*"Find the top 3 research papers on Graph Neural Networks and summarize them"*), decomposes it into an ordered roadmap of subtasks, and decides which external tools from the tool inventory (e.g., academic search API, document/abstract retriever, summarization module) are needed at each step.
- **Executor (Tool Invocation & Action):** The Executor takes each planned step and carries out the concrete external actions—querying academic search engines or databases (such as arXiv or Semantic Scholar), fetching metadata and abstracts, and returning the raw observations back to the LLM/Planner.
- **Collaboration via Memory:** Short-term memory stores the running history of completed steps and retrieved papers so the Planner knows what has already been fetched and can coordinate the next step without duplicating effort.

---

### 2. Sequence of Actions the Agent Should Perform

1. **Goal Interpretation & Plan Formulation (Planner):** Analyze the query and outline a structured 4-step workflow: search → rank/select → retrieve content → summarize.
2. **Search for Papers (Executor):** Invoke an academic search tool/API with a targeted query (e.g., *"Graph Neural Networks"* sorted by relevance or citations) to gather candidate research papers.
3. **Evaluate & Select Top 3 Papers (Planner):** Inspect the returned titles, citation counts, publication venues, and relevance to Graph Neural Networks, then select the top 3 most authoritative or relevant papers.
4. **Retrieve Abstracts / Paper Content (Executor):** Use a document-fetching or database tool to retrieve the abstracts and key sections of the 3 selected papers.
5. **Generate Structured Summaries (Planner / LLM):** Synthesize each paper's core objective, methodology, and key findings into clear, concise summaries grounded in the retrieved text, and present the final output to the user.

```text
User Query ("Top 3 GNN papers + summaries")
                    |
                    v
       [Planner] Break task into steps
                    |
                    v
    [Executor] Search academic database/API
                    |
                    v
      [Planner] Select top 3 GNN papers
                    |
                    v
  [Executor] Retrieve abstracts / full text
                    |
                    v
     [Feedback Loop] Evaluate result quality
         |                        |
       Good                     Poor
         |                        |
         v                        v
 [LLM] Summarize 3       Refine search query /
  papers -> Final        switch sources -> Re-run
      Answer                    Executor
```

---

### 3. How the Feedback Loop Helps When Retrieved Results Are Poor

After the Executor returns search results or abstracts, the **Feedback Loop** evaluates the intermediate output by internally checking:
- *Did the tool call succeed?*
- *Are the retrieved papers actually relevant, recent/authoritative, and focused on Graph Neural Networks?*
- *Is there enough information in the retrieved text to produce accurate summaries?*

If the retrieved results are poor (e.g., irrelevant blog posts, off-topic neural network papers, outdated papers, or empty/incomplete abstracts), the Feedback Loop triggers corrective adaptation rather than passing bad data to the final summary:
1. **Refine the Search Query:** Rewrite or narrow the search terms (e.g., specifying *"Graph Neural Networks survey OR GCN OR GAT"* or adding citation/date filters).
2. **Switch Tools or Data Sources:** Query an alternative academic repository or API if the first source returned weak or incomplete results.
3. **Re-plan and Retry:** Feed the updated plan back to the Executor (`Planner → Executor → Result → Feedback → Updated Plan`) and repeat until high-quality papers and complete abstracts are obtained.

**Conclusion:** The Planner provides structured multi-step reasoning, the Executor performs real-world tool calls, and the Feedback Loop ensures reliability by detecting poor retrieval results and iteratively refining the strategy before generating the final summaries.

## 4.c

### i.

An agent receives the query: "What is the current population of Japan and calculate 10% of it."
	    
Using the ReAct framework, write the sequence of Thought → Action → Observation steps that the agent would follow before producing the final answer.

[4 marks]

#####

### ReAct Framework Overview

**ReAct (Reason + Act)** combines internal reasoning with external tool execution in an iterative **Thought → Action → Observation** loop:
- **Thought:** The agent reasons about what information is missing and what step to take next.
- **Action:** The agent selects and invokes an appropriate external tool with specific input parameters.
- **Observation:** The agent receives and analyzes the tool's returned output before deciding the next step.

---

### Step-by-Step ReAct Trace

**User Query:** *"What is the current population of Japan and calculate 10% of it."*

#### Cycle 1: Retrieve Current Population of Japan
- **Thought 1:** To answer the user's query, I first need the most up-to-date population figure for Japan. Because my internal training data may be outdated, I should use a web search tool to look up the current population of Japan.
- **Action 1:** `Web_Search(query="current population of Japan")`
- **Observation 1:** The search results report that the current population of Japan is approximately **123,000,000** (123 million).

#### Cycle 2: Compute 10% of the Population
- **Thought 2:** I now have the current population of Japan (123,000,000). Next, I need to calculate 10% of this number accurately. To avoid arithmetic errors, I should invoke a calculator tool.
- **Action 2:** `Calculator(expression="123000000 * 0.10")`
- **Observation 2:** The calculator returns **12,300,000** (12.3 million).

#### Cycle 3: Verification and Completion
- **Thought 3:** I have both required pieces of information verified through external tools—the current population of Japan (123,000,000) and 10% of that value (12,300,000). I am ready to formulate the final response for the user.

---

**Final Answer:** The current population of Japan is approximately **123,000,000** (123 million), and **10%** of it is **12,300,000** (12.3 million).

*(Note: In a live execution, the exact figure returned in Observation 1 reflects the latest available estimate from the search tool, and Action 2 computes 10% of that exact retrieved value.)*

### ii.

Consider the following agent workflow: User Query → Agent → Search Tool → Result → Final Answer

The search result is irrelevant to the user's query. Identify the missing step in the workflow and explain how the agent should handle the situation.

[3 marks]

#####

### 1. Missing Step in the Workflow

The missing component is the **Feedback / Evaluation Loop (Relevance Check & Re-Planning / Query Rewriting step)** placed between **Result** and **Final Answer**.

In the given linear workflow (`User Query → Agent → Search Tool → Result → Final Answer`), the agent blindly forwards whatever the search tool returns straight into answer generation without verifying whether the retrieved result actually answers the user's question.

### 2. Corrected Workflow with the Missing Step

```text
User Query → Agent (Planner) → Search Tool → Result
                   ^                           |
                   |                           v
            Rewrite Query /            [Check Relevance /
             Re-plan Action             Feedback Loop]
                   |                    /                               +---- (Fail) -------+              +--- (Pass) ---> Final Answer
```

### 3. How the Agent Should Handle the Irrelevant Result

1. **Evaluate Relevance (Internal Checkpoint):** After receiving the tool output, the agent inspects the result against the original user intent (*"Does this result actually address the user's query?"*).
2. **Reject Irrelevant Context:** When the relevance check fails, the agent prevents the irrelevant content from being used to generate a hallucinated or off-topic final answer.
3. **Rewrite Input / Refine Strategy (Corrective Sub-Process):**
   - **Query Rewriting:** Rephrase the search query using clearer keywords, synonyms, or added context from short-term memory.
   - **Alternative Tool / Source Selection:** If the same search source keeps failing, select a more appropriate tool or knowledge store from the tool inventory.
4. **Retry with Bounded Iterations & Fallback:** Re-execute the search tool and re-evaluate the new result. If no relevant information is found after a set retry limit, the agent should honestly inform the user or ask a clarifying question rather than fabricating an answer.

**Conclusion:** Adding an explicit **Feedback / Relevance Evaluation and Re-planning loop** transforms a brittle one-shot pipeline into a self-correcting agent capable of recovering from poor tool outputs.

## 4.d

A customer-support agent is given access to a database, email system, and external API.

The agent can independently select and execute tools.

(i) Identify two risks that could occur when the agent operates autonomously.

[2 marks]

(ii) For each risk, suggest an appropriate guardrail or control mechanism.

[3 marks]

#####

### (i) Two Risks of Autonomous Agent Operation [2 Marks]

Because the agent can independently choose and invoke **write actions** (modifying records, sending emails, triggering external APIs) as well as **read actions** across sensitive systems, two critical risks arise:

1. **Risk 1: Unauthorized or Destructive Actions (Tool Misuse)**
   - Due to hallucination, misinterpreting a customer request, prompt fragility, or adversarial prompt injection, the agent may call the wrong tool or pass incorrect parameters—for example, canceling the wrong order, issuing an unauthorized refund via the external API, or corrupting/deleting customer records in the database.

2. **Risk 2: Sensitive Data Leakage and Inappropriate External Communication**
   - With simultaneous access to a customer database, an email system, and an external API, the agent could accidentally query another user's private records (PII, payment details, internal notes) and transmit them in an outgoing email or send confidential internal data to an external third-party API. It could also send hallucinated, policy-violating, or harmful responses directly to customers.

---

### (ii) Appropriate Guardrail / Control Mechanism for Each Risk [3 Marks]

#### Guardrails for Risk 1 (Unauthorized or Destructive Actions)

1. **Restricted Tool Access (Least Privilege & Read/Write Separation):**
   - Enforce strict role-based permissions so the agent defaults to **read-only actions** (e.g., looking up order status) and has limited scope on write operations (e.g., disallowing direct database `DELETE`/`DROP` operations or capping automatic refund amounts via API limits).
2. **Human-in-the-Loop (HITL) Approval for High-Risk Actions:**
   - Require explicit human agent confirmation before executing irreversible or high-impact write actions (such as modifying database records, triggering financial transactions/refunds through the external API, or escalating account changes).

#### Guardrails for Risk 2 (Sensitive Data Leakage & Harmful Communications)

1. **Output Validation and Content / PII Filtering:**
   - Place an automated validation layer before any email is sent or external API call is dispatched to detect and redact sensitive PII (such as passwords, credit card numbers, or other customers' records), verify factual adherence against retrieved database records, and block toxic or policy-violating text.
2. **Scoped Data Access & Authorization Checks:**
   - Enforce strict session-level authorization (ensuring database queries are strictly filtered to the authenticated customer's own account ID) and maintain **audit logging / callbacks** to monitor every tool call, database query, and outbound email for anomalies.

### Summary Table

| Autonomous Risk | Impact | Recommended Guardrail / Control |
|---|---|---|
| **Unauthorized / Destructive Actions** | Accidental order cancellations, erroneous refunds, or database corruption. | **Restricted Tool Access** (least-privilege / read-write separation) + **Human-in-the-Loop (HITL)** approval for high-impact write actions. |
| **Sensitive Data Leakage / Harmful Outputs** | Exposing customer PII via email/external APIs or sending hallucinated responses. | **Output Validation & Content/PII Filtering** + **Session-Scoped Access Control** & execution logging. |

**Conclusion:** Combining restricted tool permissions, human-in-the-loop checkpoints for irreversible actions, and automated output/PII validation ensures the customer-support agent remains safe, compliant, and reliable while operating autonomously.

#end
