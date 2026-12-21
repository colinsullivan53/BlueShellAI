# Vision model architecture and design

## Overview

BlueShell's visual agent is a **hybrid reinforcement-learning system**, not a vision-only driver. It combines information from three sources:

1. Game state read from Mario Kart Wii, such as speed and drift state.
2. Track-checkpoint geometry, expressed relative to the kart.
3. Visual features extracted from a rendered game image.

These features are concatenated and passed to a **dueling Deep Q-Network (DQN)**, which scores 13 discrete controller actions. The DQN learns the driving policy; the pretrained object detector supplies fixed features and is not trained by the reinforcement-learning loop.

```mermaid
flowchart LR
    D[Dolphin: game and rendering] --> S[Game state + track geometry]
    D --> I[Rendered game image]
    I --> P[8 × 6 grayscale pixels]
    I --> Y[Pretrained YOLO11 detector]
    Y --> B[Best detection per selected class]
    S --> C[Concatenate: 20 + 48 + 30 = 98 features]
    P --> C
    B --> C
    C --> N[Dueling Q-network]
    N --> A[13 action values]
    A --> D
```

At a high level, Dolphin runs the game, accepts controller inputs, provides game-state information, and renders images for the visual encoder. The environment advances the game between decisions and builds the next observation. This document focuses on the model rather than emulator internals.

## Diagram specification

The following describes the components and connections to draw for **one decision at inference time**. The batch dimension is written as `B`; interactive driving normally uses `B = 1`, while training evaluates batches of replayed observations. The image is a screenshot, not a batch of frames or a temporal sequence.

| Node | Input | Operation | Output |
| --- | --- | --- | --- |
| Game state and track encoder | RAM state and the current track's checkpoint data | Scale kart features; compute distance and relative angle to four checkpoints | 20 values |
| Pixel encoder | Current RGB screenshot | Grayscale → resize to 8 × 6 → flatten → divide by 255 | 48 values |
| YOLO detector | The **same** RGB screenshot | Pretrained YOLO11 prediction, `imgsz=320`, confidence threshold 0.1 | Variable number of detected boxes |
| Detection summarizer | YOLO boxes, classes, and confidences | For each of six classes, keep the highest-confidence box; use zeros for a missing class | 6 × 5 values, flattened to 30 |
| Feature concatenation | Base, pixel, and detection vectors, in that order | Concatenate on the feature axis | `[B, 98]` |
| Shared DQN trunk | `[B, 98]` | Dense 98 → 256, ReLU; dense 256 → 256, ReLU | `[B, 256]` |
| Value head | Shared trunk output | Dense 256 → 1 | `[B, 1]` |
| Advantage head | **The same** shared trunk output, in parallel with the value head | Dense 256 → 13 | `[B, 13]` |
| Q-value combination | Both head outputs | Subtract each row's mean advantage, then add its broadcast value | `[B, 13]` |
| Action selection | 13 Q-values | Argmax during evaluation | One discrete action per observation |

Draw the detector as a pretrained external component rather than inventing its internal layers: this repository calls Ultralytics YOLO as a model and does not define its backbone, neck, or detection head. Similarly, the 8 × 6 branch is direct image preprocessing, **not** a trainable CNN. The two image branches are parallel; neither consumes the other's output.

The `320` setting is the detector's inference image-size parameter, **not** the size of the grayscale branch or the number of detection features. The repository passes the RGB screenshot and that parameter to Ultralytics, which handles detector preprocessing and inference. Bounding-box centers and dimensions in the summarized output are normalized relative to the image.

### Temporal relationship

For decision $t$, an existing observation $s_t$ enters the Q-network and produces action $a_t$. The environment applies that action, advances the game, and obtains a screenshot and game state for $s_{t+1}$. It also computes reward $r_t$ and whether the episode ended. The default environment advances four game frames per agent step. On reset it loads the initial save state and captures an initial image before forming the first observation. Screenshots may lag game state by approximately one frame, so the two inputs should not be depicted as guaranteed frame-exact.

There is no recurrent layer, attention mechanism, or explicit frame stack: each policy decision consumes one combined observation. The feedback loop through the game provides the sequence over time, but the network has no internal recurrent memory.

## Observation design

The visual policy receives a **98-value vector**, in this fixed order:

| Source | Features | Purpose |
| --- | ---: | --- |
| Game state and track geometry | 20 | Kart motion, racing status, and direction of upcoming checkpoints |
| Grayscale image | 48 | A compact, coarse view of the entire scene |
| YOLO detections | 30 | Object confidence and location for six selected classes |
| **Total** | **98** | Input to the driving network |

The original state-only agent uses the same policy architecture with only the first 20 features. The visual agent adds information rather than replacing those inputs. Consequently, a visual checkpoint expects a different input size from a state-only checkpoint.

The exact zero-based positions in the concatenated vector are:

| Positions | Contents |
| --- | --- |
| 0–11 | Speed; forward, sideways, and vertical velocity; off-road; airborne; drift state; mini-turbo charge and boost; mushroom boost; wrong-way flag; item count |
| 12–19 | Checkpoints 1–4, each ordered as distance then angle |
| 20–67 | 48 grayscale values, row by row from the 8 × 6 image |
| 68–72 | Person detection: confidence, center x, center y, width, height |
| 73–77 | Bicycle detection, same five-value order |
| 78–82 | Car detection, same five-value order |
| 83–87 | Motorcycle detection, same five-value order |
| 88–92 | Bus detection, same five-value order |
| 93–97 | Truck detection, same five-value order |

The selected COCO class IDs, in order, are `0, 1, 2, 3, 5, 7`. These positions and order are part of the model's input contract, not interchangeable diagram labels.

### Game state and track features

The 20 base values describe speed; forward, sideways, and vertical velocity; off-road and airborne status; drift and boost state; wrong-way status; and item count. The remaining eight values are the distance and relative angle to each of the next four track checkpoints. Values are scaled or normalized in the environment.

Using relative motion and checkpoint directions gives the policy information that can have a consistent meaning across tracks, instead of relying solely on track-specific world coordinates. It also means the model is **not learning to drive from pixels alone** and needs the corresponding track-checkpoint data.

### Low-resolution image branch

The rendered image is converted to grayscale, resized to **8 × 6**, flattened in row-major order, and scaled to the range 0–1. The resulting 48 numbers are fed directly to the DQN; there is no separate learned pixel encoder or convolutional network in this branch.

This representation is deliberately small. It supplies coarse scene information even when the object detector produces no useful detections, while keeping the observation and replay buffer manageable. The trade-off is substantial loss of color, detail, and small objects.

### Object-detection branch

The same screenshot is also passed to a pretrained **Ultralytics YOLO11 detector**, using the nano weights by default. Inference uses an image size of 320 and a confidence threshold of 0.1. The model runs in prediction mode: its weights are not updated by DQN training.

The visual encoder keeps detections for six COCO classes: **person, bicycle, car, motorcycle, bus, and truck**. For each class it selects only the highest-confidence detection and records five values:

- Confidence.
- Normalized bounding-box center x and y.
- Normalized bounding-box width and height.

If a class has no detection, its five entries are zero. Six classes times five values gives the 30 detection features. Keeping one box per class produces a fixed-size vector regardless of the number of detections, but discards additional objects of the same class. The low confidence threshold allows weaker predictions through, at the potential cost of false positives.

YOLO is pretrained on real-world COCO imagery, not Mario Kart. Its detections on game images may be inaccurate or absent, and the selected classes do not cover every game object. The grayscale branch provides a complementary signal, but neither branch guarantees that the features capture everything needed for racing. Other compatible detection weights can be supplied, including weights separately fine-tuned on game images.

## Driving network

The policy is a fully connected **dueling Q-network** implemented in [train.py](train.py). For visual observations its structure is:

```text
98 inputs
  → Linear(98, 256) → ReLU
  → Linear(256, 256) → ReLU
  ├─ Value head:     Linear(256, 1)
  └─ Advantage head: Linear(256, 13)
  → Combine into 13 action-value estimates
```

The shared layers learn a representation from the combined state, geometry, and visual features. The **value head** estimates the value of the current state; the **advantage head** estimates the relative benefit of each action. They are combined as:

$$Q(s,a) = V(s) + A(s,a) - \frac{1}{13}\sum_{a'} A(s,a')$$

The outputs correspond to controller choices such as accelerating, steering at different strengths, drifting, using an item, releasing the accelerator, and braking. During evaluation, the agent selects the action with the highest estimated Q-value. The dueling split lets the network represent state quality separately from action-specific differences; it does not change the action space.

For a diagram that labels the output indices, the action ordering is:

| Index | Controller action |
| ---: | --- |
| 0 | Accelerate, straight |
| 1–2 | Accelerate, full left / full right |
| 3–4 | Accelerate + drift, full left / full right |
| 5 | Accelerate + use item, straight |
| 6–7 | Accelerate, half left / half right |
| 8 | Accelerate + hold drift, neutral steering |
| 9–11 | No acceleration: straight / full left / full right |
| 12 | Brake, straight |

The output is a vector of **Q-values**, not probabilities: there is no softmax. For each batch row, the mean in the combination formula is taken across its 13 advantages, and the single value-head output is broadcast to all 13 actions.

This is **feature-level fusion**: handcrafted state and track features, coarse pixels, and detector outputs are concatenated before entering the shared network. The detector and DQN do not learn jointly, and the policy does not operate directly on full-resolution images.

## Learning and inference

Training uses **Double DQN** with a separate online and target network. The online network selects the next action for a training target, while the target network estimates its value. The target network is periodically copied from the online network. This separation is intended to reduce overestimation of action values.

During training, epsilon-greedy exploration mixes learned actions with random actions. Experience is stored in a replay buffer as compact observation vectors and transitions, then sampled for optimization. The implementation uses three-step returns, a Huber loss, Adam, and gradient clipping. Rewards favor track progress and fast finishes while penalizing elapsed steps and driving the wrong way. Only the Q-network is optimized: YOLO remains a fixed feature extractor.

If drawing a **training diagram**, add the following paths separately from the inference flow:

1. The environment supplies $(s_t, a_t, r_t, s_{t+1})$ and episode status; the replay buffer stores compact observations, actions, discounted multi-step rewards, next observations, and bootstrap discounts. It does not store raw screenshots for later YOLO training.
2. Samples feed the **online** Q-network and a separate **target** Q-network with the same architecture. For the next observation, the online network selects the maximizing action and the target network supplies that action's value. Three-step discounted rewards and the appropriate bootstrap discount form the learning target.
3. Huber loss compares the online network's Q-value for the recorded action with that target. Backpropagation and Adam update the online network only. The target network periodically receives a copy of the online weights; it is not directly optimized. The YOLO branch is inference-only and receives no DQN gradients.

The training-only replay, target network, loss, optimizer, and exploration path can be omitted from an inference architecture diagram. A numbered DQN checkpoint stores the online network's weights, while the run also keeps a separate copy of the detector weights and the associated configuration.

During evaluation, exploration is disabled and the saved Q-network chooses greedily. The saved visual detector weights and observation schema must match those used by the run. The run configuration records the schema and detector settings, and loading verifies the detector weights against the recorded digest. This helps prevent a checkpoint from silently being evaluated with different visual features.

## Key trade-offs and limitations

- **Compactness versus detail:** 48 grayscale pixels and 30 detection values are much cheaper to store and process than full images, but discard color, fine scene structure, and most detection boxes.
- **Fixed detector versus adaptation:** A pretrained detector is usable without collecting game-specific labels, but reinforcement learning cannot adapt its visual representation to Mario Kart.
- **Hybrid input versus visual independence:** Game-state and checkpoint information can make control easier, but performance does not demonstrate driving from vision alone.
- **Rendering overhead:** Visual mode requires rendered screenshots and detector inference, making it slower than the state-only mode. Captured images may lag the corresponding game state by approximately one frame.
- **Evidence of performance:** Architecture alone does not establish that vision improves driving or transfers to unseen tracks. Evaluate against a state-only baseline across tracks and multiple seeds.

## Implementation map

- [blueshell/vision.py](blueshell/vision.py): image processing, YOLO feature extraction, and screenshot capture.
- [blueshell/game.py](blueshell/game.py): state observations, feature concatenation, reward, and environment stepping.
- [blueshell/config.py](blueshell/config.py): action space, base observations, and reward constants.
- [train.py](train.py): dueling network, replay buffer, Double DQN training, and run configuration.
- [evaluate.py](evaluate.py): greedy checkpoint evaluation and visual configuration loading.
- [VISUAL_TRAINING.md](VISUAL_TRAINING.md): setup, training, monitoring, and evaluation workflows.