
[cv_ESA_Solutions.html](https://github.com/user-attachments/files/35895943/cv_ESA_Solutions.html)
[CV_ESA1_Complete_Consolidated_Solutions.html](https://github.com/user-attachments/files/35895945/CV_ESA1_Complete_Consolidated_Solutions.html)


```
================================================================================
QUESTION INDEX  (question wording -> ANSWER number)
================================================================================
--- Session 1: Image fundamentals / classical CV ---
What is computer vision / applications / CV vs image processing ......... 1
Pixel, image representation, channels, RGB vs BGR, image formats ........ 2
Grayscale conversion, image as matrix, color spaces (HSV) ............... 2
Image filtering, smoothing, mean / Gaussian / median filter ............. 3
Convolution vs correlation, kernel, affine transform (scale/rotate) ..... 3
Edge, edge detection, Sobel, Prewitt, Laplacian, LoG ..................... 4
Canny edge detector steps, NMS, hysteresis ............................... 4
SIFT, HOG, hand-crafted features, feature descriptors ................... 5
Hand-crafted vs learned (CNN) features .................................. 5
Data augmentation, why, types, when NOT to flip ......................... 6
--- Session 2: CNN ---
CNN architecture, role of each layer (conv/ReLU/pool/FC/softmax) [QP] ... 7
Convolution operation, stride, padding, output-size formula ............. 8
Receptive field, dilated conv, 1x1 conv, transposed conv, multichannel .. 8
Pooling: max / average / global average, why no parameters ............. 9
CNN vs ANN/MLP, parameter sharing, local connectivity, invariance ....... 10
Parameter count calculation for conv/dense layers ....................... 11
Training CNN: loss, backprop, GD variants (batch/mini-batch/SGD), Adam .. 12
Overfitting, dropout, batch norm, L2, early stopping, callbacks ........ 13
--- Session 3: Transfer learning / architectures ---
Transfer learning: advantages, when preferred, strategies [QP] .......... 14
Feature extraction vs fine-tuning, freeze layers, learning rate ......... 14
LeNet, AlexNet, VGG16, GoogLeNet/Inception, ResNet (skip connections) ... 15
Why 3x3 stacks (VGG), 1x1 bottleneck, vanishing gradient & residual ..... 15
--- Session 4/5: Localization & detection ---
Classification vs localization vs detection vs segmentation ............. 16
Object localization, bounding-box regression, multi-task loss ........... 17
Object detection, sliding window, region proposals, selective search ... 18
IoU, precision, recall, AP, mAP (worked example), NMS ................... 19
R-CNN ................................................................... 20
Fast R-CNN, RoI pooling ................................................. 21
Faster R-CNN, RPN, anchor boxes ......................................... 22
Compare R-CNN / Fast R-CNN / Faster R-CNN [QP] .......................... 23
YOLO: single pass, grid, output tensor, loss, why real-time [QP] ........ 24
SSD: multi-scale feature maps, default boxes ............................ 25
One-stage vs two-stage; YOLO vs SSD vs Faster R-CNN ...................... 26
--- Session 4/6: Segmentation ---
Instance segmentation, Mask R-CNN, RoI Align, focal loss, class imbalance 27
Semantic segmentation, semantic vs instance vs panoptic ................. 28
Sliding window segmentation, FCN, upsampling, transposed conv, unpooling  29
U-Net architecture, skip connections, encoder/decoder [likely] .......... 30
Segmentation metrics/losses: pixel acc, IoU/Jaccard, Dice, BCE+Dice ..... 31
Depthwise separable convolution, cost comparison ........................ 32
MobileNet (v1/v2), width multiplier, inverted residual .................. 33
GAN (generator, discriminator, minimax loss) [OPTIONAL] ................. 34
--- Coding: Section B ---
Load image dataset from folders (ImageDataGenerator / image_dataset_from_directory) 35
Baseline CNN <=20000 params <=3 layers, SGD/mini-batch/batch [QP Q2] .... 36
Batch vs mini-batch vs stochastic GD in Keras (batch_size), optimizers .. 37
Improved CNN + augmentation + save best weights [QP Q3] ................ 38
Callbacks: ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, load best . 39
Hyperparameter tuning guide (what to change if over/underfitting) ....... 40
CNN variations: MNIST/CIFAR/grayscale/binary/feature maps/predict 1 img . 41
--- Coding: Section C ---
TL with base_model.keras, Flatten->Dense->softmax head [QP Q4] .......... 42
MobileNet/VGG16/ResNet50 from keras.applications, fine-tuning, SVHN ..... 43
Swap backbone variations (VGG16, ResNet50, EfficientNet, InceptionV3) .. 44
Object localization code (bbox regression, IoU metric) ................. 45
YOLO custom object detection workflow (LabelImg, darknet, ultralytics) . 46
U-Net data loading, pairing images & masks, scaling, split [QP Q5] ...... 47
U-Net from scratch (binary, sigmoid, BCE/Dice, IoU) [QP Q5] ............ 48
U-Net with segmentation_models library (TF<=2.15) [QP Q5 alt] .......... 49
U-Net variations (multi-class, different size, grayscale) ............... 50
Evaluate & visualize segmentation, predict & threshold masks ........... 51
--- Extra ---
Other practical variations A-G (different datasets/questions) ........... PART 7
Common errors & fixes, final checklist .................................. PART 8

--------------------------------------------------------------------------------
COVERAGE MATRIX (syllabus session -> answers)
--------------------------------------------------------------------------------
Session 1  Intro, image basics, filtering, edges, SIFT/HOG, augmentation  1-6
Session 2  CNN, conv math, pooling, params, training, regularization      7-13, 35-41
Session 3  Transfer learning, LeNet/AlexNet/VGG/GoogLeNet/ResNet         14-15, 42-44
Session 4  Localization, detection, R-CNN family, instance segmentation  16-23, 27, 45
Session 5  YOLO, SSD, metrics (IoU/mAP), custom YOLO                     19, 24-26, 46
Session 6  Semantic segmentation, FCN, U-Net, depthwise conv, MobileNet  28-33, 47-51
Session 7  GAN [OPTIONAL]                                                 34

================================================================================
                    SECTION A - THEORY (ANSWERS 1 - 34)
================================================================================

################################################################################
ANSWER 1 [ADDITIONAL]  INTRODUCTION TO COMPUTER VISION
################################################################################
Q: What is Computer Vision? Applications? How is it different from image
   processing?

DEFINITION
Computer Vision (CV) is the field that lets machines extract meaningful,
high-level information (what is present, where it is, what is happening) from
images and videos. The goal is to automate tasks the human visual system does.

PIPELINE (draw this)
  Image/Video -> Pre-processing -> Feature extraction -> Model/Decision -> Output
  (camera)       (resize,denoise)  (SIFT/HOG or CNN)    (classifier,   (label,
                                                          detector)       box, mask)

CV vs IMAGE PROCESSING
| Aspect   | Image Processing             | Computer Vision                   |
|----------|------------------------------|-----------------------------------|
| Input    | Image                        | Image / video                     |
| Output   | Another (enhanced) image     | Understanding: label, box, mask   |
| Examples | Blur, sharpen, histogram eq. | Face recognition, detection       |
| Goal     | Improve the image            | Interpret the image               |

CORE TASKS: classification, localization, detection, semantic/instance
segmentation, tracking, pose estimation, 3-D reconstruction, image generation.

APPLICATIONS: autonomous driving (pedestrian/lane detection), medical imaging
(tumour segmentation on DICOM/NIfTI scans), surveillance, OCR, retail
(self-checkout), agriculture (crop disease), manufacturing defect inspection,
AR/VR, face unlock.

CHALLENGES: viewpoint variation, illumination, scale, deformation, occlusion,
background clutter, intra-class variation. These motivate learned (CNN) features.

EXAM TIP: give 1 line per application, then draw the pipeline diagram.

################################################################################
ANSWER 2 [ADDITIONAL]  DIGITAL IMAGE BASICS - PIXELS, CHANNELS, FORMATS
################################################################################
DEFINITION
A digital image is a 2-D function f(x,y) sampled on a grid. Each grid cell is a
PIXEL. Its intensity is quantized: 8-bit gives the range 0 (black) to 255 (white).

REPRESENTATION (shape = rows x cols x channels)
  Grayscale : H x W        (1 channel)     e.g. 28x28 MNIST
  Colour    : H x W x 3    (R,G,B)         e.g. 224x224x3
  Batch     : N x H x W x C  (what Keras expects, "channels_last")

  RGB image 4x4x3 =   R plane  G plane  B plane   (3 stacked matrices)

RGB vs BGR: OpenCV cv2.imread returns BGR order. matplotlib expects RGB, so
convert with cv2.cvtColor(img, cv2.COLOR_BGR2RGB), otherwise red/blue appear
swapped.

GRAYSCALE CONVERSION: Y = 0.299 R + 0.587 G + 0.114 B (luminance weights).

COLOR SPACES: RGB (display), HSV (hue/saturation/value: robust colour
thresholding), LAB (perceptual), YCbCr (compression).

FORMATS
| Format   | Compression | Notes                                         |
|----------|-------------|-----------------------------------------------|
| JPEG     | Lossy       | Photos, small size, artifacts                 |
| PNG      | Lossless    | Supports alpha channel; masks use PNG         |
| GIF      | Lossless    | 256 colours, animation                        |
| TIFF     | Both        | Scanning, multi-page, high bit depth          |
| RAW      | None        | Camera sensor data                            |
| PGM/PBM  | None        | Gray / binary portable maps                   |
| DICOM, Analyze, NIfTI | - | Medical images (with patient metadata / 3-D) |

PRE-PROCESSING FOR DL: resize to a fixed size, normalize (x/255 to [0,1], or
model-specific preprocess_input), convert dtype to float32, add a batch dimension.

EXAM TIP: mention the 0-255 range, the HxWxC shape, and the BGR pitfall.

################################################################################
ANSWER 3 [MEDIUM]  IMAGE FILTERING, CONVOLUTION vs CORRELATION, TRANSFORMS
################################################################################
DEFINITION
Filtering replaces each pixel by a function of its neighbourhood, using a small
matrix called a kernel/mask that slides over the image.

  Correlation:  G(i,j) = sum_u sum_v  H(u,v) * F(i+u, j+v)
  Convolution:  G(i,j) = sum_u sum_v  H(u,v) * F(i-u, j-v)
  Convolution = correlation with the kernel FLIPPED 180 degrees. For symmetric
  kernels (Gaussian, mean) they are identical. CNN "convolution" layers actually
  compute correlation (the flip doesn't matter because the weights are learned).

COMMON FILTERS
| Filter       | Kernel (3x3)                   | Effect                      |
|--------------|--------------------------------|-----------------------------|
| Mean/Box     | 1/9 * all ones                 | Blur, reduces noise         |
| Gaussian     | 1/16*[1 2 1;2 4 2;1 2 1]       | Smooth blur, edge-preserving-ish |
| Median       | (non-linear) median of window  | Removes salt & pepper noise |
| Sharpen      | [0 -1 0;-1 5 -1;0 -1 0]        | Enhances edges              |
| Sobel-x      | [-1 0 1;-2 0 2;-1 0 1]         | Vertical edges              |

Gaussian: G(x,y) = (1/(2*pi*sigma^2)) * exp(-(x^2+y^2)/(2*sigma^2)). A larger
sigma gives more blur.

AFFINE TRANSFORMS (2x3 matrix, preserve parallel lines)
  [x']   [a b tx] [x]
  [y'] = [c d ty] [y]
                  [1]
  Identity [1 0 0;0 1 0], Scaling [sx 0 0;0 sy 0], Reflection (x) [-1 0 0;0 1 0],
  Rotation [cos -sin 0; sin cos 0], Translation [1 0 tx;0 1 ty], Shear [1 k 0;0 1 0].
  OpenCV: M = cv2.getRotationMatrix2D(center, angle, scale);
          cv2.warpAffine(img, M, (w, h))

CODE
  import cv2
  blur  = cv2.blur(img, (3,3))
  gauss = cv2.GaussianBlur(img, (5,5), 0)
  med   = cv2.medianBlur(img, 5)
  custom = cv2.filter2D(img, -1, kernel)     # correlation with a custom kernel

EXAM TIP: state that convolution flips the kernel, and give the Gaussian formula.

################################################################################
ANSWER 4 [MEDIUM]  EDGE DETECTION - SOBEL, LAPLACIAN, CANNY
################################################################################
DEFINITION
An edge is a location of rapid change in intensity (a discontinuity in depth,
surface orientation, material, or illumination). A good edge detector has:
(1) a high detection rate (few false/missed edges), (2) good localization (edge
at the right place), (3) noise resilience / single response per edge.

Intensity profile:  ______/‾‾‾‾‾   1st derivative: __/\__ (peak)
                                    2nd derivative: _/\  /_  -> zero-crossing = edge
                                                       \/

TYPES
1. GRADIENT (1st derivative): Sobel, Prewitt, Roberts
   Gx = [-1 0 1; -2 0 2; -1 0 1]   Gy = [-1 -2 -1; 0 0 0; 1 2 1]
   Magnitude |G| = sqrt(Gx^2 + Gy^2)  (approx |Gx|+|Gy|)
   Direction theta = atan2(Gy, Gx)
2. LAPLACIAN (2nd derivative, "del square"):
   del^2 f = d2f/dx2 + d2f/dy2 ; kernel [0 1 0;1 -4 1;0 1 0]
   Edges at ZERO-CROSSINGS. Isotropic, but very noise-sensitive, so it is
   preceded by Gaussian smoothing = LoG (Laplacian of Gaussian).
3. CANNY (optimal detector)
   Noise is handled by Gaussian smoothing, or equivalently by a
   derivative-of-Gaussian operator (smooth+differentiate in one kernel).

CANNY STEPS (most asked)
  Step 1  Gaussian smoothing           -> removes noise
  Step 2  Gradient (Sobel Gx, Gy)      -> magnitude + direction
  Step 3  Non-Maximum Suppression      -> keep pixel only if it is the max along
                                          the gradient direction (thin 1-px edges).
                                          (Lecture: equivalent to 1-D 2nd-derivative
                                          zero crossing along the gradient direction.)
  Step 4  Double threshold             -> strong (>high), weak (low..high), drop (<low)
  Step 5  Hysteresis edge tracking     -> keep weak pixels only if connected to strong
  Typical high:low ratio = 2:1 or 3:1 (notebook uses 50,150).

COMPARISON
| Method    | Order | Noise sensitivity | Edge thickness | Direction info |
|-----------|-------|-------------------|----------------|----------------|
| Sobel     | 1st   | Medium (built-in smoothing) | Thick | Yes          |
| Laplacian | 2nd   | High              | Thin (double)  | No (isotropic) |
| Canny     | 1st + NMS + hysteresis | Low | Thin, connected | Yes          |

CODE (from faculty notebook S1_3)
  gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
  blur = cv2.GaussianBlur(gray, (3,3), 0)
  gx = cv2.Sobel(blur, cv2.CV_16S, 1, 0, ksize=3, scale=1/8)
  gy = cv2.Sobel(blur, cv2.CV_16S, 0, 1, ksize=3, scale=1/8)
  grad = cv2.addWeighted(cv2.convertScaleAbs(gx), 0.5,
                         cv2.convertScaleAbs(gy), 0.5, 0)
  _, sob = cv2.threshold(grad, 20, 255, cv2.THRESH_BINARY)
  lap = np.uint8(np.absolute(cv2.Laplacian(blur, cv2.CV_64F)))
  can = cv2.Canny(blur, 50, 150)
  # CV_16S / CV_64F are used so negative gradients are not clipped to 0.

EXAM TIP: draw the 1st/2nd derivative profile and list the 5 Canny steps.

################################################################################
ANSWER 5 [MEDIUM]  HAND-CRAFTED FEATURES - SIFT and HOG
################################################################################
DEFINITION
Hand-crafted ("manual") features are descriptors designed by humans to describe
local image structure. They were used before CNNs learned features automatically.

SIFT (Scale-Invariant Feature Transform, Lowe 2004)
  1. Scale-space extrema detection: Difference of Gaussians (DoG) across scales
     and octaves, then find local max/min.
  2. Keypoint localization: reject low-contrast points and edge responses.
  3. Orientation assignment: dominant gradient direction (gives rotation
     invariance).
  4. Descriptor: 16x16 neighbourhood -> 4x4 cells x 8-bin histograms = 128-D vector.
  Invariant to scale and rotation, partially to illumination and viewpoint.
  Use: matching, panorama stitching, object recognition.
  (Note: the S1_3 notebook markdown says SIFT is not scale/rotation invariant.
  Standard theory says SIFT IS scale and rotation invariant; write that in the exam.)

HOG (Histogram of Oriented Gradients, Dalal & Triggs 2005)
  1. Compute gradients (Gx, Gy) -> magnitude, orientation.
  2. Divide the image into cells (e.g. 8x8 px) and build a 9-bin orientation
     histogram per cell (weighted by magnitude).
  3. Group cells into blocks (2x2) and L2-normalize (illumination robustness).
  4. Concatenate all into one feature vector, then train a classifier (linear SVM).
  Classic use: pedestrian detection. Not rotation-invariant.

COMPARISON
| Aspect     | SIFT                        | HOG                         | CNN features          |
|------------|-----------------------------|-----------------------------|-----------------------|
| Type       | Sparse keypoints            | Dense grid                  | Dense, learned        |
| Output     | N x 128 descriptors         | One long vector             | Feature maps          |
| Invariance | Scale + rotation            | Illumination (block norm)   | Learned (+augment)    |
| Use        | Matching, stitching         | Detection (pedestrian)      | Everything            |
| Design     | Manual                      | Manual                      | Learned end-to-end    |

CODE (from notebook S1_3)
  sift = cv2.SIFT_create()
  kp, des = sift.detectAndCompute(gray, None)      # des.shape = (N, 128)
  out = cv2.drawKeypoints(gray, kp, None,
                          flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

  from skimage.feature import hog
  from skimage import exposure
  fd, hog_img = hog(gray, orientations=8, pixels_per_cell=(16,16),
                    cells_per_block=(1,1), visualize=True)   # gray: 2-D image
  hog_img = exposure.rescale_intensity(hog_img, in_range=(0,10))
  # old 'multichannel=True' argument is removed; use channel_axis=-1 for RGB

HAND-CRAFTED vs LEARNED: hand-crafted features need domain expertise, are
fixed, and generalize poorly. CNN features are learned hierarchically (edges ->
textures -> parts -> objects) and perform much better given enough data.

################################################################################
ANSWER 6 [MEDIUM]  DATA AUGMENTATION
################################################################################
DEFINITION
Data augmentation creates new training samples by applying label-preserving
random transformations to existing images. It enlarges the effective dataset
and reduces overfitting. It is applied ONLY to the training set, on the fly,
so each epoch sees different versions.

TYPES
| Category    | Transformations                                      |
|-------------|------------------------------------------------------|
| Geometric   | flip (H/V), rotation, translation (shift), zoom/scale, shear, crop |
| Photometric | brightness, contrast, saturation, hue, noise, blur   |
| Advanced    | Cutout/random erasing, Mixup, CutMix, AutoAugment    |

WHEN NOT TO USE A TRANSFORM (label must stay valid)
  * Digits: do not flip (6 <-> 9), and keep rotations small.
  * Text/OCR: no horizontal flip.
  * Segmentation: apply the SAME geometric transform to image AND mask.
  * Detection: transform the bounding boxes too.
  * Never augment validation/test data.

KERAS - two ways
(a) ImageDataGenerator (legacy, used in faculty notebook S2_1):
  train_gen = ImageDataGenerator(rescale=1/255., rotation_range=45,
                 width_shift_range=0.2, height_shift_range=0.2, shear_range=0.2,
                 zoom_range=0.2, horizontal_flip=True, fill_mode='reflect')
  test_gen  = ImageDataGenerator(rescale=1/255.)   # no augmentation on test
(b) Preprocessing layers (modern, run on GPU, saved inside the model):
  aug = tf.keras.Sequential([
      layers.RandomFlip("horizontal"), layers.RandomRotation(0.1),
      layers.RandomZoom(0.1), layers.RandomContrast(0.1)])
  # These are active only when training=True; they are automatically off at
  # predict/evaluate time.

BENEFITS: less overfitting, better generalization, invariance to pose/lighting.
LIMITS: slower epochs; unrealistic transforms can hurt; it doesn't add truly new
information.

################################################################################
ANSWER 7 [HIGH]  CNN ARCHITECTURE - ROLE OF EACH LAYER   (Model QP Q1a)
################################################################################
Q: Explain the architecture of a CNN. Describe the role of the convolution,
   activation, pooling, fully connected, and output layers.

DEFINITION
A Convolutional Neural Network (CNN) is a deep network for grid data (images).
It learns a hierarchy of features automatically using convolution (local,
weight-shared filters), followed by fully connected layers for the decision.

DIAGRAM
  INPUT        CONV+ReLU     POOL        CONV+ReLU     POOL       FLATTEN   FC    OUTPUT
 32x32x3  ->  28x28x20  ->  14x14x20 -> 10x10x50  ->  5x5x50  ->  1250 -> 500 -> 10 (softmax)
 [image]     [5x5,20 f]    [2x2,s2]    [5x5,50 f]   [2x2,s2]            [ReLU]  [probs]
 |<------------ FEATURE EXTRACTION ------------------>|<---- CLASSIFICATION --->|
  low-level (edges) -> mid (textures/parts) -> high (objects)

ROLE OF EACH LAYER
1. INPUT LAYER: holds raw pixels, shape H x W x C (e.g. 224x224x3). Normalized.

2. CONVOLUTION LAYER (feature extractor)
   - K learnable filters (e.g. 3x3xC) slide over the input. Each computes a dot
     product plus bias, giving one 2-D FEATURE MAP per filter. Output depth = K.
   - Local connectivity (each neuron sees a small receptive field) and parameter
     sharing (same filter everywhere) mean far fewer parameters than FC, and
     translation equivariance.
   - Hyper-parameters: number of filters K, kernel size F, stride S, padding P.
     Output size = (N - F + 2P)/S + 1.
   - Early layers learn edges/colours; deeper layers learn textures, parts, objects.

3. ACTIVATION LAYER (non-linearity)
   - Without it, stacked conv layers collapse into one linear map.
   - ReLU f(x)=max(0,x): cheap, avoids vanishing gradients, sparse activations.
     Variants: Leaky ReLU, ELU. Sigmoid/tanh saturate, so they are not used in
     hidden CNN layers.
   - Example: [[-5,-4],[2,0]] -> ReLU -> [[0,0],[2,0]]

4. POOLING LAYER (down-sampling)
   - Reduces H and W (not depth). No learnable parameters.
   - Max pooling 2x2 stride 2: 100x100x60 -> 50x50x60 (75% fewer activations).
   - Benefits: less computation, larger receptive field for the next layer,
     small translation invariance, controls overfitting.

5. FLATTEN / GLOBAL AVERAGE POOLING: converts the 3-D feature volume to a 1-D
   vector (5x5x50 -> 1250). GAP (HxWxC -> C) gives far fewer parameters.

6. FULLY CONNECTED (DENSE) LAYER
   - Every neuron is connected to all inputs. It combines the extracted features
     into a global decision (high-level reasoning).
   - Holds most of the parameters (VGG16: FC6 alone has 102,760,448 params).
   - Usually ReLU + Dropout.

7. OUTPUT LAYER
   - Dense with one neuron per class.
   - Multi-class: softmax  p_i = e^{z_i} / sum_j e^{z_j}  + categorical cross-entropy.
   - Binary: 1 neuron sigmoid + binary cross-entropy.
   - Regression (e.g. bbox): linear activation + MSE.

SUMMARY TABLE
| Layer      | Purpose                    | Params?           | Output change    |
|------------|----------------------------|-------------------|------------------|
| Conv       | Extract local features     | Yes (F*F*C+1)*K   | Depth -> K       |
| ReLU       | Non-linearity              | No                | Same shape       |
| Pool       | Down-sample, invariance    | No                | H,W reduced      |
| Flatten    | 3-D -> 1-D                 | No                | Vector           |
| FC         | Combine features, classify | Yes (in+1)*out    | Vector           |
| Output     | Class probabilities        | Yes               | #classes         |
Other common layers: BatchNormalization (stable/faster training), Dropout
(regularization).

WHY CNN WORKS FOR IMAGES: it exploits spatial locality, reuses weights, and
builds hierarchical features. Example: a 200x200 image fully connected to 40K
hidden units needs 200*200*40,000 = 1.6 billion weights. A locally connected
layer with 10x10 filters needs 4M, and parameter sharing reduces it further.

EXAM TIP: draw the diagram with shapes, give 2-3 lines per layer, and add
the formula (N-F+2P)/S+1 and the softmax equation.

################################################################################
ANSWER 8 [HIGH]  CONVOLUTION OPERATION - STRIDE, PADDING, OUTPUT SIZE
################################################################################
OUTPUT SIZE FORMULA
   O = floor( (N + 2P - F) / S ) + 1        (N input, F kernel, P pad, S stride)
   Output depth = number of filters K.
   'valid' padding: P = 0  -> O = N - F + 1  (shrinks)
   'same'  padding: P = (F-1)/2 with S=1 -> O = N  ("half padding")
   'full'  padding: P = F - 1 -> O = N + F - 1

WORKED EXAMPLE (verified)
   Input I (5x5)              Kernel K (3x3, vertical edge)
   3 0 1 2 7                   1 0 -1
   1 5 8 9 3                   1 0 -1
   2 7 2 5 1                   1 0 -1
   0 1 3 1 7
   4 2 1 6 2
   Top-left output = 3*1+0*0+1*(-1) + 1*1+5*0+8*(-1) + 2*1+7*0+2*(-1)
                   = (3-1)+(1-8)+(2-2) = 2-7+0 = -5
   Stride 1, valid -> 3x3 output:   -5  -4   0
                                    -10  -2   2
                                     0  -2  -4
   Stride 2, valid -> 2x2 output:   -5   0
                                     0  -4
   (check with formula: (5-3)/1+1 = 3 ; (5-3)/2+1 = 2)

MORE SIZE EXAMPLES
  32x32x3, 10 filters 5x5, S=1, P=0  -> 28x28x10
  32x32x3, 10 filters 3x3, S=1, same -> 32x32x10
  227x227x3, 96 filters 11x11, S=4   -> (227-11)/4+1 = 55 -> 55x55x96 (AlexNet)
  224x224x3, 64 filters 3x3, S=1,P=1 -> 224x224x64 (VGG)
  7x7 input, 3x3, S=2, P=0           -> 3x3

MULTI-CHANNEL CONVOLUTION
  The filter depth equals the input depth: an RGB input needs 3x3x3 filters. Each
  filter sums over all channels and adds 1 bias, giving 1 feature map. K filters
  give K maps.
  Output(i,j,k) = b_k + sum_c sum_u sum_v W_k(u,v,c) * I(i+u, j+v, c)

SPECIAL CONVOLUTIONS
| Type              | What                                     | Use                     |
|-------------------|------------------------------------------|-------------------------|
| 1x1 conv          | Mixes channels, changes depth cheaply    | Bottleneck (Inception, ResNet) |
| Strided conv      | S>1 down-samples                          | Replace pooling (All-Conv Net) |
| Dilated/atrous    | Gaps (rate r) in kernel; receptive field  | Segmentation (DeepLab)  |
|                   | k_eff = k + (k-1)(r-1)                     |                         |
| Transposed conv   | Learnable up-sampling (backward pass of conv) | U-Net decoder, FCN  |
| Depthwise separable | Per-channel conv + 1x1 pointwise        | MobileNet (ANS 32)      |
| 1-D conv          | Kernel slides along one axis              | Signals, text           |

RECEPTIVE FIELD: the region of the input that affects one output neuron. Two
stacked 3x3 convs have RF 5x5; three stacked 3x3 have RF 7x7 (VGG idea).
"Everything is a convolution": an FC layer equals a conv whose kernel covers the
whole input (used in FCN).

################################################################################
ANSWER 9 [MEDIUM]  POOLING LAYERS
################################################################################
DEFINITION: pooling summarizes each local window of a feature map into one value.
It is applied independently per channel, so depth is unchanged. It has NO
learnable parameters (only the hyper-parameters size and stride).

WORKED EXAMPLE (4x4 input, 2x2 window, stride 2) - verified
   1 3 | 2 4          MAX  ->  6 4        AVG ->  3.75 2.25
   5 6 | 1 2                   8 9                5.25 3.25
   ----+----
   7 2 | 9 0
   4 8 | 3 1
Output size = (N - F)/S + 1 = (4-2)/2+1 = 2.

TYPES
| Type          | Operation                 | Note                               |
|---------------|---------------------------|------------------------------------|
| Max pooling   | Max of window             | Keeps strongest activation; most used |
| Avg pooling   | Mean of window            | Smoother; used in older nets       |
| Global Avg (GAP) | Mean of whole HxW map -> 1 value per channel | Replaces Flatten+big FC; huge param saving |
| Global Max    | Max of whole map          |                                    |
| L2 / stochastic pooling | Variants         | Mentioned in lectures              |

WHY POOL: (1) reduces computation and memory, (2) increases the receptive field,
(3) gives small translation invariance, (4) reduces overfitting.
WHY NOT ALWAYS: it loses spatial detail, which is bad for segmentation, hence the
U-Net skip connections. The "All Convolutional Net" replaces pooling with
stride-2 convs.

Pooling | Suitable application
-- | --
MaxPooling | Image classification where strongest features should be retained
AveragePooling | Smoother feature aggregation
GlobalAveragePooling | CNN classification heads, reducing parameters compared with Flatten + Dense

################################################################################
ANSWER 10 [MEDIUM]  CNN vs ANN (MLP) - WHY CNN FOR IMAGES
################################################################################
| Aspect             | ANN / MLP                         | CNN                               |
|--------------------|-----------------------------------|-----------------------------------|
| Connectivity       | Fully connected                   | Local (receptive field)           |
| Weight sharing     | No                                | Yes, same filter over whole image |
| Parameters (200x200 img, 40K units) | 1.6 billion       | Few thousand per conv layer       |
| Spatial structure  | Lost (image flattened)            | Preserved (2-D feature maps)      |
| Translation        | Not invariant                     | Equivariant (conv) + invariant (pool) |
| Feature extraction | Manual / none                     | Automatic, hierarchical           |
| Overfitting risk   | High on images                    | Lower                             |
| Input size         | Fixed vector                      | Grid; FCN can accept any size     |

THREE KEY IDEAS OF CNN: (1) local connectivity / sparse interactions,
(2) parameter sharing, (3) equivariant representation (shift the input, and the
feature map shifts the same way). Pooling adds approximate invariance.

################################################################################
ANSWER 11 [HIGH]  PARAMETER CALCULATION
################################################################################
FORMULAS
  Conv2D          : (F_h * F_w * C_in + 1) * K        (+1 = bias per filter)
  Dense           : (inputs + 1) * units
  DepthwiseConv2D : F_h * F_w * C_in (+ C_in bias)
  SeparableConv2D : F*F*C_in + C_in*K + K
  BatchNorm       : 4 * C  (gamma, beta trainable; moving mean/var non-trainable)
  Pool/Flatten/Dropout/ReLU/GAP : 0
  Conv2DTranspose : (F*F*K*C_in) + K  (same count as Conv2D)

EXAMPLE 1 - faculty notebook S2_1 (input 128x128x3, 5 flower classes) - matches summary
  Conv2D(16,3x3)  : (3*3*3+1)*16   = 448      -> 126x126x16 -> pool 63x63x16
  Conv2D(32,3x3)  : (3*3*16+1)*32  = 4,640    -> 61x61x32   -> pool 30x30x32
  Conv2D(64,3x3)  : (3*3*32+1)*64  = 18,496   -> 28x28x64   -> pool 14x14x64
  Flatten         : 14*14*64 = 12,544
  Dense(128)      : (12544+1)*128  = 1,605,760   <- 98% of params are here
  Dense(5)        : (128+1)*5      = 645
  TOTAL                            = 1,629,989

EXAMPLE 2 - baseline food CNN (ANS 36, verified)
  Conv2D(32,3x3) on RGB : (27+1)*32  = 896
  Conv2D(48,3x3)        : (288+1)*48 = 13,872
  GAP -> Dense(3)       : (48+1)*3   = 147
  TOTAL = 14,915 (<= 20,000)

EXAMPLE 3 - AlexNet CONV1: 96 filters 11x11x3 = 34,848 weights (+96 bias =
  34,944, "~35K"). POOL layers: 0 params.

EXAMPLE 4 - Flatten vs GAP head on MobileNetV2 7x7x1280 (base_model.keras)
  Flatten(62,720) -> Dense(128): (62720+1)*128 = 8,028,288
  GAP(1280)       -> Dense(128): (1280+1)*128  =   163,968   (49x fewer)

TIP: Flatten -> Dense is where parameters explode. Use GAP, or more pooling, to
keep the count small (essential for the <=20K constraint in QP Q2).

################################################################################
ANSWER 12 [MEDIUM]  TRAINING A CNN - LOSS, BACKPROP, GD VARIANTS, OPTIMIZERS
################################################################################
TRAINING LOOP: forward pass -> loss -> backpropagation (chain rule gives dL/dW)
-> weight update -> repeat for each batch and epoch.

LOSS FUNCTIONS
  Categorical CE (one-hot): L = -sum_i y_i log(p_i)
  Sparse categorical CE   : same, but labels are integers
  Binary CE               : L = -[y log p + (1-y) log(1-p)]
  MSE (regression / bbox) : (1/n) sum (y - y_hat)^2

GRADIENT DESCENT UPDATE:  W <- W - eta * dL/dW   (eta = learning rate)

GD VARIANTS (asked in QP Q2: "batch, mini-batch or stochastic")
| Variant        | Samples per update | Keras                    | Pros / Cons                         |
|----------------|--------------------|--------------------------|-------------------------------------|
| Batch GD       | All N              | batch_size = N_train     | Stable, exact gradient; slow, memory heavy, 1 update/epoch |
| Stochastic GD  | 1                  | batch_size = 1           | Many noisy updates, can escape local minima; slow on GPU, unstable |
| Mini-batch GD  | B (32/64/128)      | batch_size = 32          | Best trade-off; GPU-efficient; DEFAULT |
  In Keras, the optimizer is SGD for all three. Only batch_size changes.
  Updates per epoch = ceil(N / batch_size).

OPTIMIZERS
| Optimizer | Idea                                                 | Typical lr |
|-----------|------------------------------------------------------|------------|
| SGD       | Plain gradient step                                  | 0.01       |
| SGD+Momentum | v = beta*v + grad; smooths, accelerates (beta=0.9) | 0.01      |
| Nesterov  | Look-ahead momentum                                  | 0.01       |
| AdaGrad   | Per-parameter lr, divides by sum of squared grads   | 0.01       |
| RMSprop   | Moving average of squared grads                      | 0.001      |
| Adam      | Momentum + RMSprop + bias correction                 | 0.001      |

OTHER TRAINING CHOICES: weight initialization (He for ReLU, Glorot for
tanh/sigmoid), learning-rate schedule (step decay, ReduceLROnPlateau), epochs,
batch size, input normalization. AlexNet used SGD momentum 0.9, lr 1e-2, L2 5e-4,
batch 128. ResNet used SGD momentum 0.9, lr 0.1, batch 256.

################################################################################
ANSWER 13 [MEDIUM]  OVERFITTING & REGULARIZATION - DROPOUT, BN, CALLBACKS
################################################################################
OVERFITTING: training accuracy high, validation accuracy low/decreasing
(the model memorizes). UNDERFITTING: both low (model too simple or not trained
enough).

  loss|  \ train                        Diagnose from curves:
      |   \__________                    gap grows -> overfit
      |    \  val ____/  <- overfitting  both high  -> underfit
      +---------------------- epochs

REMEDIES
| Technique         | How it helps                                          | Keras |
|-------------------|-------------------------------------------------------|-------|
| More data / augmentation | More variety                                   | RandomFlip, ImageDataGenerator |
| Dropout (p=0.2-0.5) | Randomly zeroes neurons in training; ensemble effect | layers.Dropout(0.5) |
| L2 weight decay   | Penalizes large weights: L + lambda*sum W^2          | kernel_regularizer=regularizers.l2(1e-4) |
| Batch Normalization | Normalizes activations per batch: y = gamma*(x-mu)/sqrt(var+eps) + beta; faster, stable, mild regularization | layers.BatchNormalization() |
| Early stopping    | Stop when val loss stops improving                    | EarlyStopping |
| Smaller model / GAP | Fewer params                                        | GlobalAveragePooling2D |
| Transfer learning | Pre-trained features                                  | ANS 14 |

CALLBACKS (functions Keras calls during training)
  ModelCheckpoint   : save model/weights (save_best_only=True keeps the best epoch)
  EarlyStopping     : stop after `patience` epochs without improvement;
                      restore_best_weights=True
  ReduceLROnPlateau : lower lr by `factor` when the metric plateaus
  CSVLogger, TensorBoard, LearningRateScheduler
  Faculty notebook S2_2: EarlyStopping(monitor='val_loss', patience=3,
     mode='min', min_delta=0.001), ModelCheckpoint(monitor='val_loss',
     save_best_only=True). Code is in ANS 39.

################################################################################
ANSWER 14 [HIGH]  TRANSFER LEARNING   (Model QP Q1c)
################################################################################
Q: What is transfer learning? Explain its advantages over training a model from
   scratch, and discuss scenarios where it is preferred.

DEFINITION
Transfer learning (TL) reuses knowledge (learned weights) from a model trained on
a large SOURCE task (e.g. ImageNet: 1.2M images, 1000 classes) for a different
but related TARGET task with less data. The early layers learn generic features
(edges, colours, textures) that transfer across tasks. Only the task-specific
top is re-learned.

DIAGRAM
 SOURCE (ImageNet)                         TARGET (e.g. 3 food classes)
 [Conv blocks ... ] -> [FC] -> 1000      [Conv blocks ... ] -> [NEW FC] -> 3
 \__ learned weights __/  discard         \__ copied, FROZEN __/  trained
       (generic features)                     (feature extractor)

WHAT LAYERS LEARN: layer 1 = edges/colour blobs (generic), middle = textures and
patterns, last = object-specific parts (task-specific). So copy the early
layers, and re-train/fine-tune the later layers.

STRATEGIES
1. Feature extraction: freeze the whole conv base (trainable=False), add a new
   classifier head, and train only the head.
2. Fine-tuning: after training the head, unfreeze the top N layers of the base
   and train with a SMALL lr (about 1/10 for top layers, 1/100 for intermediate,
   from the lecture; e.g. Adam 1e-5 or 1e-4).
3. Full retraining with pre-trained initialization: only with large data.

WHEN TO USE WHICH (2x2 matrix from lecture)
|                        | SIMILAR to source data          | DIFFERENT from source data           |
|------------------------|---------------------------------|--------------------------------------|
| LITTLE target data     | Freeze base, train linear/FC head | Trouble: use features from EARLIER layers, train classifier; augment heavily |
| LOTS of target data    | Fine-tune a few top layers      | Fine-tune many/all layers            |

ADVANTAGES OVER TRAINING FROM SCRATCH
1. Needs much less labelled data (hundreds instead of millions of images).
2. Faster training: fewer trainable params, converges in a few epochs.
3. Better accuracy and generalization: starts from robust, general features.
4. Less overfitting on small datasets.
5. Less compute and energy (no weeks of GPU training).
6. Proven architectures (VGG, ResNet, MobileNet) are ready to use.

SCENARIOS WHERE TL IS PREFERRED
- Small datasets: medical imaging (X-ray, MRI), industrial defects, the
  225-image food dataset in the QP.
- Labelling is expensive (needs experts).
- Limited compute or time (edge devices: MobileNet).
- Target domain is similar to ImageNet (natural images).
- Rapid prototyping.
- Lecture example: MNIST model -> SVHN digits (S3 workout1). Direct use gives
  ~22% accuracy. Freeze conv layers and retrain the dense layers to adapt.
WHEN NOT: the target domain is very different (e.g. spectrograms, satellite
multispectral) AND lots of data is available; or the input channels/size
differ a lot.

KERAS SKETCH
  base = tf.keras.applications.MobileNetV2(include_top=False, weights='imagenet',
                                           input_shape=(224,224,3))
  base.trainable = False                 # feature extraction
  x = layers.GlobalAveragePooling2D()(base.output)
  out = layers.Dense(3, activation='softmax')(x)
  model = tf.keras.Model(base.input, out)
  # fine-tune later: base.trainable=True; freeze base.layers[:100]; lr=1e-5

EXAM TIP: definition + diagram + 2x2 table + 5 advantages + 4 scenarios.

################################################################################
ANSWER 15 [MEDIUM]  CNN ARCHITECTURES - LeNet, AlexNet, VGG, GoogLeNet, ResNet
################################################################################
LeNet-5 (LeCun 1998, digits): CONV-POOL-CONV-POOL-CONV-FC-FC. 5x5 conv, 2x2
  pool stride 2, tanh/sigmoid, ~60K params, 32x32 gray input.

AlexNet (2012, ImageNet winner, top-5 error 15.4%)
  Input 227x227x3
  CONV1 96 11x11 s4 -> 55x55x96 (~35K params) ; POOL1 3x3 s2 -> 27x27x96 ; NORM1
  CONV2 256 5x5 pad2 -> 27x27x256 ; POOL2 -> 13x13x256 ; NORM2
  CONV3 384 3x3 ; CONV4 384 3x3 ; CONV5 256 3x3 ; POOL3 -> 6x6x256
  FC6 4096 ; FC7 4096 ; FC8 1000 softmax  (~60M params)
  Innovations: first ReLU use at scale, dropout 0.5, data augmentation, 2 GPUs,
  local response norm, SGD momentum 0.9, lr 1e-2, batch 128, L2 5e-4.

ZFNet (2013): AlexNet with CONV1 7x7 stride 2 (instead of 11x11 s4), tuned via
  visualization.

VGG16/19 (2014, top-5 7.3%): only 3x3 conv (s1, p1) and 2x2 max pool (s2).
  Blocks: 64,64 | 128,128 | 256x3 | 512x3 | 512x3 -> FC4096 -> FC4096 -> 1000.
  ~138M params, ~93 MB memory per image forward pass. FC6 alone = 7*7*512*4096
  = 102,760,448 params.
  WHY 3x3: three stacked 3x3 convs have the same receptive field as one 7x7 but
  3*(9C^2)=27C^2 params vs 49C^2, plus more non-linearities.

GoogLeNet / Inception v1 (2014, top-5 6.7%): 22 layers, only ~5M params
  (12x fewer than AlexNet). INCEPTION MODULE: parallel 1x1, 3x3, 5x5 conv and
  3x3 pool, concatenated depth-wise. 1x1 "bottleneck" convs reduce depth before
  the expensive 3x3/5x5. No big FC (uses average pooling). Auxiliary classifiers
  in the middle help gradients.

        prev layer
     /    |      |      \
   1x1   1x1    1x1    3x3 pool
    |     |      |       |
    |    3x3    5x5     1x1
     \    |      |      /
      filter concatenation

ResNet (2015, 152 layers, top-5 3.57%): RESIDUAL / SKIP connections.
  Learns F(x) = H(x) - x; output H(x) = F(x) + x.
       x ----------------------+
       |                       | identity
     [conv-BN-ReLU]            |
     [conv-BN]                 |
       F(x) ------(+)<---------+
                   |  ReLU
  Problem solved: deeper plain nets had HIGHER training error (degradation /
  vanishing gradient). The identity path lets gradients flow directly and makes
  it easy to learn identity mappings. BN after every conv, no dropout, SGD 0.9,
  lr 0.1, batch 256, weight decay 1e-5. Bottleneck block: 1x1 -> 3x3 -> 1x1.

COMPARISON
| Model     | Year | Depth | Params | Top-5 err | Key idea                     |
|-----------|------|-------|--------|-----------|------------------------------|
| AlexNet   | 2012 | 8     | 60M    | 15.4%     | ReLU, dropout, GPU           |
| ZFNet     | 2013 | 8     | ~60M   | ~11.7%    | Smaller first filter         |
| VGG16     | 2014 | 16    | 138M   | 7.3%      | Uniform 3x3 stacks           |
| GoogLeNet | 2014 | 22    | 5M     | 6.7%      | Inception, 1x1 bottleneck    |
| ResNet152 | 2015 | 152   | 60M    | 3.57%     | Residual connections         |
| SENet     | 2017 | -     | -      | 2.25%     | Channel attention (squeeze-excite) |
| MobileNet | 2017 | 28    | 4.2M   | -         | Depthwise separable (ANS 33) |

################################################################################
ANSWER 16 [MEDIUM]  CV TASKS: CLASSIFICATION vs LOCALIZATION vs DETECTION vs SEGMENTATION
################################################################################
  +---------+   +---------+   +---------+   +---------+   +---------+
  |   CAT   |   | [CAT]   |   |[CAT][DOG]|  |#### cat |   |#1 #2 dog|
  |         |   |  box    |   | boxes   |   |pixels   |   |per-inst.|
  +---------+   +---------+   +---------+   +---------+   +---------+
  Classif.      Class.+Loc.   Detection     Semantic seg  Instance seg
  single obj    single obj    multi obj     no instances  multi obj

| Task             | Output                          | #objects | Example model         | Metric       |
|------------------|---------------------------------|----------|-----------------------|--------------|
| Classification   | Class label                     | 1        | VGG, ResNet           | Accuracy     |
| Class + Localiz. | Label + 1 box (x,y,w,h)         | 1        | CNN + regression head | IoU          |
| Object detection | Label + box for each object     | Many     | Faster R-CNN, YOLO, SSD | mAP        |
| Semantic seg.    | Class per pixel                 | No instance distinction | FCN, U-Net | mIoU, Dice |
| Instance seg.    | Mask per object instance        | Many     | Mask R-CNN            | mask AP      |
| Panoptic seg.    | Semantic (stuff) + instance (things) | All | Panoptic FPN        | PQ           |

DETECTION CHALLENGES: variable number of objects, multiple scales and aspect
ratios, occlusion, clutter, class imbalance (many background boxes), real-time
speed requirement, and needs both what and where.

################################################################################
ANSWER 17 [MEDIUM]  OBJECT LOCALIZATION - BOUNDING-BOX REGRESSION
################################################################################
DEFINITION: predict the class AND the location (bounding box) of a single
dominant object. The box is regressed as 4 numbers (x, y, w, h), or
(x_min, y_min, x_max, y_max).

ARCHITECTURE (multi-task / two heads)
                        +--> FC -> softmax (C classes)  -> Classification loss (CE)
 Image -> CNN backbone -+
                        +--> FC -> 4 linear outputs     -> Regression loss (L2/Smooth L1)
 Total loss = L_cls + lambda * L_box
 Smooth L1(x) = 0.5 x^2 if |x|<1 else |x| - 0.5  (robust to outliers)

FACULTY NOTEBOOK (Session 4 Object localization, Oxford-IIIT Pet)
  - Pet head boxes from CSV (path, height, width, xmin, ymin, xmax, ymax, class,
    id), rescaled to 128x128: x0 = xmin*128/W, y0 = ymin*128/H,
    w = (xmax-xmin)*128/W, h = (ymax-ymin)*128/H.
  - Images resized to 128x128 + mobilenet.preprocess_input.
  - MobileNet(include_top=False, alpha=1.0) gives a 4x4x1024 map. Conv2D(4,
    kernel_size=4) gives 1x1x4. Reshape((4,)) gives 4 box coordinates.
    (kernel 3 for 96px input, 4 for 128, 5 for 160.)
  - loss='mean_squared_error', metric = IoU, Adam, EarlyStopping.
  - Predicted box is rescaled back to the original image size and drawn with
    matplotlib.patches.Rectangle. Code: ANS 45.

LANDMARK / POSE: the same idea with K points (2K regression outputs).

################################################################################
ANSWER 18 [MEDIUM]  OBJECT DETECTION - SLIDING WINDOW, REGION PROPOSALS
################################################################################
DEFINITION: find ALL objects in an image: class + bounding box for each, for a
variable number of objects.

APPROACHES
1. Brute force / SLIDING WINDOW: slide windows of many sizes and aspect ratios
   and classify each crop with a CNN. Problem: a huge number of windows makes it
   computationally infeasible.
2. REGION PROPOSALS: an algorithm proposes ~2000 "blob-like" regions likely to
   contain objects (high recall, fast), and only those are classified.
   Selective Search: over-segment the image, then hierarchically group similar
   neighbouring regions (colour, texture, size, fill), using diversified
   strategies (colour spaces, similarity measures). Runs on CPU, a few seconds.
   Others: EdgeBoxes, the learned RPN (Faster R-CNN).
3. SINGLE-SHOT (no proposals): YOLO, SSD predict boxes directly from a grid.

FAMILIES
  Two-stage (proposal + classify): R-CNN, Fast R-CNN, Faster R-CNN, Mask R-CNN,
    Cascade R-CNN. Higher accuracy.
  One-stage (dense prediction): YOLO, SSD, RetinaNet. Faster, real-time.

################################################################################
ANSWER 19 [HIGH]  EVALUATION: IoU, PRECISION, RECALL, AP, mAP, NMS
################################################################################
IoU (Intersection over Union / Jaccard)
   IoU = Area(Pred ∩ GT) / Area(Pred ∪ GT)
   +-------+
   |  GT +-+-----+
   |     |#|     |   # = intersection
   +-----+-+     |
         | Pred  |
         +-------+
   IoU >= 0.5 means a correct detection (TP), the usual PASCAL threshold.
   COCO averages IoU over 0.5:0.95.
   WORKED (verified): GT=(50,50,150,150), Pred=(100,100,200,200)
     intersection = 50*50 = 2500 ; union = 10000+10000-2500 = 17500
     IoU = 2500/17500 = 0.143 -> NOT a match.
   Another: GT=(40,30,120,110), Pred=(60,50,140,130): inter=60*60=3600,
     union=6400+6400-3600=9200, IoU=0.391.

PRECISION / RECALL
   Precision = TP/(TP+FP)  (how many detections are right)
   Recall    = TP/(TP+FN)  (how many objects are found)
   F1 = 2PR/(P+R)

AP (Average Precision) = area under the Precision-Recall curve for ONE class.
mAP = mean of AP over all classes (and over IoU thresholds for COCO).

WORKED mAP TABLE (lecture example; 6 ground-truth objects, 10 detections
sorted by confidence; values recomputed and verified)
| Rank | Correct? | Precision      | Recall        |
|------|----------|----------------|---------------|
| 1    | T        | 1/1  = 1.00    | 1/6 = 0.17    |
| 2    | T        | 2/2  = 1.00    | 2/6 = 0.33    |
| 3    | F        | 2/3  = 0.67    | 0.33          |
| 4    | T        | 3/4  = 0.75    | 3/6 = 0.50    |
| 5    | F        | 3/5  = 0.60    | 0.50          |
| 6    | T        | 4/6  = 0.67    | 4/6 = 0.67    |
| 7    | T        | 5/7  = 0.71    | 5/6 = 0.83    |
| 8    | F        | 5/8  = 0.63    | 0.83          |
| 9    | F        | 5/9  = 0.56    | 0.83          |
| 10   | T        | 6/10 = 0.60    | 6/6 = 1.00    |
11-point interpolated AP (PASCAL VOC 2007): at each recall r in {0,0.1,...,1.0}
take p_interp(r) = max precision at recall >= r:
  r = 0.0,0.1,0.2,0.3 -> 1.00 ; r = 0.4,0.5 -> 0.75 ; r = 0.6,0.7,0.8 -> 0.714 ;
  r = 0.9,1.0 -> 0.60
  AP = (4*1.0 + 2*0.75 + 3*0.714 + 2*0.60)/11 = 8.843/11 = 0.804
mAP = (AP_class1 + AP_class2 + ... + AP_classN)/N.

NON-MAXIMUM SUPPRESSION (NMS) - removes duplicate boxes
  1. Discard boxes with confidence < threshold (e.g. 0.3).
  2. Sort the remaining boxes by score; pick the highest box B and keep it.
  3. Remove all other boxes (same class) with IoU(B, box) > 0.5.
  4. Repeat with the next highest box until none are left.
  tf.image.non_max_suppression(boxes, scores, max_output_size=10, iou_threshold=0.5)

IoU CODE
  def iou(a, b):                        # boxes as (x1,y1,x2,y2)
      ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
      iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
      inter = ix * iy
      union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
      return inter / union if union > 0 else 0.0

################################################################################
ANSWER 20 [MEDIUM]  R-CNN (Regions with CNN features, Girshick 2014)
################################################################################
PIPELINE
 Image -> Selective Search (~2000 proposals) -> WARP each to 227x227
       -> CNN (AlexNet, forward pass PER region) -> 4096-d features
       -> (a) class-specific linear SVMs  -> class
       -> (b) bounding-box linear regressor -> refined box
       -> NMS

  [image] --SS--> [2k boxes] --warp--> [CNN]x2000 --> [SVM] + [BBox reg]

TRAINING (multi-stage): fine-tune the CNN on proposals (IoU>=0.5 = positive),
train SVMs on the features, then train the box regressors. Features are cached
on disk.

PROBLEMS
 - Very slow: about 2000 CNN passes per image (~47 s/image at test time).
 - Multi-stage, ad-hoc training; not end-to-end.
 - Large disk storage for features.
 - Selective Search is fixed (not learned). Warping distorts objects.

################################################################################
ANSWER 21 [MEDIUM]  FAST R-CNN (2015) - RoI POOLING
################################################################################
KEY IDEA: run the CNN ONCE on the whole image, then crop proposal regions from
the FEATURE MAP (not the image).

 Image -> ConvNet (whole image) -> conv5 feature map
 Selective Search proposals ----> project onto feature map
                                  -> RoI Pooling (fixed size, e.g. 7x7)
                                  -> FC layers -> softmax (K+1 classes)
                                               -> bbox regressor (4 per class)

RoI POOLING: divide each (variable-size) region on the feature map into a fixed
H x W grid (e.g. 7x7) and max-pool each cell. This gives a fixed-size output for
the FC layers. Example from the lecture: an 8x8 feature map, a proposal region
over part of it, and a 2x2 output grid (max of each sub-window). Coordinates are
QUANTIZED (rounded), which causes misalignment, later fixed by RoI Align (ANS 27).

MULTI-TASK LOSS: L = L_cls(p, u) + lambda [u>=1] L_loc(t, v)
   L_cls = log loss ; L_loc = Smooth L1 on box offsets ; background has no box loss.

GAINS: training ~9x faster, test ~146x faster than R-CNN (about 2 s/image incl.
Selective Search). End-to-end training (except proposals), no disk cache.
BOTTLENECK: Selective Search on CPU now dominates the run time.

################################################################################
ANSWER 22 [MEDIUM]  FASTER R-CNN (2015) - REGION PROPOSAL NETWORK & ANCHORS
################################################################################
KEY IDEA: replace Selective Search with a learned Region Proposal Network (RPN)
that shares conv features with the detector. Proposals become almost free, and
the whole network is end-to-end.

 Image -> Backbone CNN -> shared feature map --+--> RPN -> proposals (~300)
                                               |              |
                                               +--> RoI Pool <+
                                                    -> FC -> class + box

RPN: slide a 3x3 conv over the feature map. At each position there are k ANCHOR
boxes (typically 3 scales x 3 aspect ratios = 9). For each anchor it predicts:
  - objectness score (object vs background): 2k outputs
  - box offsets (dx, dy, dw, dh): 4k outputs
Anchors: IoU > 0.7 with GT = positive, < 0.3 = negative. Sample a minibatch
(e.g. 256) with balanced positive/negative.

FOUR LOSSES trained jointly: RPN classification, RPN box regression, final
classification, final box regression.

SPEED: ~0.2 s/image (5 fps with VGG16) with higher accuracy, due to learned
proposals.
Box parameterization: tx=(x-xa)/wa, ty=(y-ya)/ha, tw=log(w/wa), th=log(h/ha).

################################################################################
ANSWER 23 [HIGH]  COMPARE R-CNN, FAST R-CNN, FASTER R-CNN   (Model QP Q1b)
################################################################################
Q: Compare R-CNN, Fast R-CNN, and Faster R-CNN in terms of architecture, region
   proposal method, efficiency, and accuracy.

DIAGRAMS (draw all three side by side)
 R-CNN      : Image -> SelSearch -> warp each region -> CNN (x2000) -> SVM + BBoxReg
 Fast R-CNN : Image -> CNN once -> feature map + SelSearch RoIs -> RoI Pool -> FC -> softmax + BBoxReg
 Faster RCNN: Image -> CNN once -> feature map -> RPN (anchors) -> RoI Pool -> FC -> softmax + BBoxReg

COMPARISON TABLE
| Criterion            | R-CNN (2014)              | Fast R-CNN (2015)            | Faster R-CNN (2015)            |
|----------------------|---------------------------|------------------------------|--------------------------------|
| Region proposals     | Selective Search (CPU, external) | Selective Search (external) | RPN, learned, shares conv features |
| # CNN passes / image | ~2000 (one per proposal)  | 1 (whole image)              | 1 (whole image)                |
| Where regions cropped| From IMAGE (warped)       | From FEATURE MAP (RoI pool)  | From feature map (RoI pool)    |
| Classifier           | Linear SVMs               | Softmax (in network)         | Softmax                        |
| Box regression       | Separate linear regressor | In network (multi-task loss) | In network + in RPN            |
| Training             | Multi-stage, not end-to-end | Single-stage (except SS)   | End-to-end (4 losses, joint)   |
| Feature storage      | Disk cache (hundreds of GB)| None                        | None                           |
| Test time / image    | ~47-50 s                  | ~2 s (SS dominates)          | ~0.2 s (~5 fps)                |
| Speed-up vs R-CNN    | 1x                        | ~25x (146x without SS)       | ~250x                          |
| Accuracy (VOC07 mAP, VGG16) | ~66%               | ~66.9-70%                    | ~69.9-73.2%                    |
| Main bottleneck      | Repeated CNN computation  | Proposal generation          | Still 2-stage, not real-time   |
(Exact mAP depends on dataset/backbone; the trend R-CNN < Fast < Faster is what
matters.)

EVOLUTION (what each one fixed)
 R-CNN -> Fast R-CNN : share computation (1 CNN pass) + RoI pooling + softmax
                       and box regression trained together.
 Fast  -> Faster     : learned RPN replaces slow Selective Search, giving a
                       nearly cost-free, better-quality proposal set.
 Faster -> Mask R-CNN: adds a mask branch + RoI Align (ANS 27).

EXAM TIP: 3 diagrams + this table + 2 lines of "evolution". That is 5/5.

################################################################################
ANSWER 24 [HIGH]  YOLO - YOU ONLY LOOK ONCE   (Model QP Q1d)
################################################################################
Q: Explain how YOLO performs object classification and localization in a single
   forward pass. Why is YOLO suitable for real-time detection?

DEFINITION
YOLO (Redmon 2016) frames detection as a SINGLE REGRESSION PROBLEM, from image
pixels directly to box coordinates and class probabilities, using one CNN in
one forward pass. There is no region proposal stage.

HOW IT WORKS
1. Resize the input (448x448 in v1; 416x416 in v2/v3) and divide it into an
   S x S grid (S=7 in v1; 13x13 in v2).
2. The cell containing an object's CENTRE is responsible for detecting it.
3. Each cell predicts:
   - B bounding boxes, each with 5 values (x, y, w, h, confidence)
       x,y = centre relative to the cell (0-1); w,h relative to the image
       confidence = Pr(object) * IoU(pred, truth)
   - C class probabilities Pr(class_i | object)   (shared per cell in v1)
4. Output tensor = S x S x (B*5 + C)
     v1: 7 x 7 x (2*5 + 20) = 7x7x30  (PASCAL VOC, 20 classes)
     v2 (lecture): 416x416 input -> 13x13 grid, B=5 anchors, 20 classes:
         per anchor 5 + 20 = 25, so 13 x 13 x (5*25) = 13x13x125
         13*13*5 = 845 boxes predicted
5. Class-specific score = Pr(class|obj) * confidence. Threshold (e.g. 30%) and
   then NMS give the final detections.

DIAGRAM
 [416x416 image] -> [CNN: 24 conv + 2 FC (v1) / Darknet] -> [13x13x125 tensor]
     +--+--+--+           each cell: 5 anchors x (tx,ty,tw,th,conf, 20 class probs)
     |  |##|  |  <- grid    -> threshold scores -> NMS -> final boxes
     +--+--+--+

NETWORK (v1): 24 conv layers + 2 FC, 1x1 reduction layers followed by 3x3
(Inception-like), pre-trained on ImageNet at 224x224, then detection at doubled
resolution (448). Leaky ReLU. Fast YOLO uses 9 conv layers.

LOSS (sum-squared error, v1)
  L = lambda_coord * sum_obj [(x-x^)^2 + (y-y^)^2]
    + lambda_coord * sum_obj [(sqrt w - sqrt w^)^2 + (sqrt h - sqrt h^)^2]
    + sum_obj (C - C^)^2  + lambda_noobj * sum_noobj (C - C^)^2
    + sum_cells_with_obj sum_classes (p(c) - p^(c))^2
  lambda_coord = 5, lambda_noobj = 0.5. sqrt(w) makes small-box errors matter more.

CLASSIFICATION + LOCALIZATION IN ONE PASS: the same final feature tensor
simultaneously encodes WHERE (box regression values) and WHAT (class
probabilities) for every grid cell, so a single forward pass yields all
detections.

WHY REAL-TIME
1. Single network evaluation, no proposal stage and no per-region CNN runs
   (unlike R-CNN's ~2000).
2. Fully convolutional/unified pipeline, GPU-friendly dense computation.
3. Speed: YOLOv1 45 fps, Fast YOLO 155 fps (vs Faster R-CNN ~5-7 fps).
4. Global reasoning: sees the whole image, so fewer background false positives
   than sliding window/R-CNN.
5. Simple post-processing (threshold + NMS).

LIMITATIONS: each cell predicts few boxes, so it struggles with small/grouped
objects (flocks of birds) and unusual aspect ratios; coarser localization than
two-stage. Later versions improved this:
  v2 (anchors, BN, multi-scale, 13x13), v3 (Darknet-53, 3 scales, logistic
  class scores), v4/v5/v8 (CSP, mosaic aug, anchor-free v8).

EXAM TIP: grid diagram + output-tensor formula with numbers + 4-5 reasons for
real-time + 2 limitations.

################################################################################
ANSWER 25 [MEDIUM]  SSD - SINGLE SHOT MULTIBOX DETECTOR (Liu 2016)
################################################################################
IDEA: single-shot like YOLO, but predicts boxes from MULTIPLE feature maps of
different resolutions, giving better detection of small and large objects.

 VGG16 base (conv4_3: 38x38) -> extra conv layers 19x19 -> 10x10 -> 5x5 -> 3x3 -> 1x1
      each scale: 3x3 conv predictors -> (c+4) * k values per location
      -> ~8732 boxes total -> NMS
 Large maps (38x38) detect small objects; small maps (3x3) detect large objects.

DEFAULT BOXES (like anchors): k boxes with different aspect ratios per feature
map cell. For an m x n map with c classes: (c + 4) * k * m * n outputs.
LOSS: confidence (softmax CE) + localization (Smooth L1). Hard negative mining
(neg:pos = 3:1).
RESULT: SSD300 (300x300 input) is more accurate than YOLOv1 (448) and faster
than Faster R-CNN (~46-59 fps).

################################################################################
ANSWER 26 [MEDIUM]  ONE-STAGE vs TWO-STAGE; YOLO vs SSD vs FASTER R-CNN
################################################################################
| Aspect        | Faster R-CNN (two-stage)   | YOLO (one-stage)           | SSD (one-stage)             |
|---------------|----------------------------|----------------------------|-----------------------------|
| Proposals     | RPN, then classify RoIs    | None, grid regression      | None, default boxes          |
| Passes        | 1 backbone + per-RoI head  | 1                          | 1                           |
| Feature scales| Single (FPN in later versions) | Single (v1), 3 (v3+)   | Multiple feature maps        |
| Speed         | ~5-7 fps                   | 45-155 fps                 | ~46-59 fps                   |
| Accuracy      | Highest (esp. small objects) | Lower localization (v1)  | Between                      |
| Small objects | Good                       | Weak (v1)                  | Better than YOLOv1           |
| Use when      | Accuracy critical (medical, offline) | Real-time video, robots | Real-time + mixed scales |
Two-stage = accuracy priority (Faster R-CNN, Mask R-CNN, Cascade R-CNN).
One-stage = speed priority (YOLO, SSD, RetinaNet; RetinaNet uses focal loss to
fix class imbalance and match two-stage accuracy).

################################################################################
ANSWER 27 [MEDIUM]  INSTANCE SEGMENTATION - MASK R-CNN, RoI ALIGN, FOCAL LOSS
################################################################################
DEFINITION: detect each object instance AND produce a pixel mask for each
(two dogs give two separate masks). It combines detection + semantic
segmentation.

WHY TWO-STAGE (lecture): the RPN gives high-recall proposals; the second stage
uses a custom minibatch (negative:positive = 3:1) for balanced, accurate
refinement.

MASK R-CNN (He 2017) = Faster R-CNN + a parallel MASK branch
 Image -> Backbone (ResNet+FPN) -> RPN -> RoI Align -> +-> FC -> class
                                                       +-> FC -> box
                                                       +-> small FCN -> K x 28x28 masks (sigmoid)
 Loss: L = L_cls + L_box + L_mask (L_mask = per-pixel binary CE, on the GT
 class's mask only, so classes don't compete).

RoI ALIGN (fixes the RoI Pooling quantization)
 - RoI Pool rounds the region coordinates and bin boundaries to integers, so
   the features are misaligned with the object (bad for pixel-accurate masks).
 - RoI Align keeps FLOAT coordinates. Each bin (e.g. 2x2 output) gets 4 regularly
   spaced sample points. Each point's value is computed by BILINEAR
   INTERPOLATION from the 4 nearest feature-map cells, then max/average is taken.
   No rounding, so it is pixel-accurate (+10-50% mask accuracy).

CLASS IMBALANCE & FOCAL LOSS
 - In detection, most candidate boxes are easy background, which overwhelms
   the loss.
 - Cross-entropy      : CE(p_t) = -log(p_t)
 - Balanced CE        : -alpha_t log(p_t)  (weights the rare class)
 - Focal loss (RetinaNet): FL(p_t) = -alpha_t (1 - p_t)^gamma log(p_t), gamma=2.
   Down-weights EASY examples (p_t near 1) and focuses on hard ones.
   Example: p_t=0.9: CE=0.105, FL(gamma=2) = 0.01*0.105 = 0.00105 (100x smaller).

################################################################################
ANSWER 28 [MEDIUM]  SEMANTIC SEGMENTATION
################################################################################
DEFINITION: assign a class label to EVERY pixel. It does NOT differentiate
instances (two cows are both labelled "cow").
Output: H x W map of class ids (or H x W x C probabilities). Binary case:
H x W x 1 (sigmoid).

SEMANTIC vs INSTANCE vs PANOPTIC
| Aspect          | Semantic            | Instance                 | Panoptic                  |
|-----------------|---------------------|--------------------------|---------------------------|
| Per-pixel label | Yes                 | Only for objects         | Yes                       |
| Separate objects| No                  | Yes                      | Yes (things) + stuff      |
| Background/stuff| Labelled            | Ignored                  | Labelled                  |
| Models          | FCN, U-Net, SegNet, DeepLab | Mask R-CNN       | Panoptic FPN              |

APPLICATIONS: medical (tumour, organ, cell segmentation; U-Net was designed for
biomedical images), autonomous driving (road, lane, sidewalk), satellite land
cover, industrial defects (like the QP's Unet_Dataset of patches + binary
masks), portrait background removal.

CHALLENGES: needs BOTH global context ("what") and fine localization ("where").
Pooling loses spatial detail, and pixel-level labels are costly to produce.

################################################################################
ANSWER 29 [MEDIUM]  SLIDING WINDOW, FCN, UPSAMPLING (TRANSPOSED CONV, UNPOOLING)
################################################################################
1. SLIDING WINDOW: extract a patch around every pixel and classify the CENTRE
   pixel with a CNN. Very inefficient: overlapping patches share no
   computation, and there are millions of forward passes.
2. FULLY CONVOLUTIONAL NETWORK (FCN, Long 2015): replace FC layers with conv
   layers so the network outputs a C x H x W map and labels all pixels at once.
   - Naive: keep full resolution throughout (too expensive).
   - Better: DOWNSAMPLE (pool/strided conv) then UPSAMPLE back to H x W.
     Input -> [down: conv, pool] -> low-res high-level features ->
     [up: transposed conv] -> H x W x C scores -> per-pixel softmax/CE.
   - FCN-32s/16s/8s: add skip connections from earlier pooling layers for
     finer detail.
   - No dense layers, so it accepts ANY input size.
3. ATROUS / DILATED CONV (DeepLab): enlarges the receptive field without
   pooling, so resolution is kept.

UPSAMPLING METHODS
| Method                | How                                                  | Learnable |
|-----------------------|------------------------------------------------------|-----------|
| Nearest neighbour     | Copy each value into a 2x2 block                     | No        |
| Bed of nails          | Put value at top-left, zeros elsewhere               | No        |
| Bilinear interpolation| Weighted average of neighbours                       | No        |
| Max-unpooling         | Remember max positions from pooling; put values back there, zeros elsewhere (SegNet) | No |
| Transposed convolution (deconv / fractionally-strided / up-conv) | Each input value multiplies the kernel, giving a weighted copy in the output; overlaps are summed. Output = (N-1)*S - 2P + F | YES |

TRANSPOSED CONV EXAMPLE: input 2x2, kernel 3x3, stride 2, pad 1 -> output
(2-1)*2 - 2 + 3 = 3 (Keras 'same' with stride 2 gives exactly 2N: 64 -> 128).
It is called "transposed" because it is the matrix-transpose (backward pass) of
convolution. It can cause checkerboard artifacts, so use kernel size divisible by
stride, or resize+conv.

HOURGLASS / ENCODER-DECODER: downsample then upsample gives an hourglass shape.
Rearrange it into a "U" and add skip/concatenation links: that is U-Net (ANS 30).

################################################################################
ANSWER 30 [HIGH]  U-NET ARCHITECTURE
################################################################################
DEFINITION: U-Net (Ronneberger 2015, biomedical segmentation) is a fully
convolutional ENCODER-DECODER network with SKIP CONNECTIONS. The contracting path
(encoder) captures CONTEXT (what). The symmetric expanding path (decoder) enables
precise LOCALIZATION (where). Concatenating encoder features into the decoder
recovers fine spatial detail lost by pooling.

DIAGRAM (QP version: 128x128x3 input, filters 16..256, binary output)
 Input 128x128x3                                                Output 128x128x1 (sigmoid)
   |                                                                    ^
 [C3x3,16 x2] 128x128x16 ---------- copy & concat ---------> [C3x3,16 x2] -> [Conv1x1,1]
   | maxpool 2x2                                                 ^ upconv 2x2
 [C3x3,32 x2] 64x64x32 ------------ copy & concat -----> [C3x3,32 x2]
   | maxpool                                                 ^ upconv
 [C3x3,64 x2] 32x32x64 ------------ copy & concat --> [C3x3,64 x2]
   | maxpool                                             ^ upconv
 [C3x3,128 x2] 16x16x128 ---------- copy & concat -> [C3x3,128 x2]
   | maxpool                                          ^ upconv 2x2
   +---------------> [C3x3,256 x2] 8x8x256 (BOTTLENECK) -+
 ENCODER (contracting): H,W halve and filters double   DECODER (expanding): H,W double and filters halve

LEGEND (original paper): conv 3x3 + ReLU | copy and crop | max pool 2x2 |
up-conv 2x2 | conv 1x1. The original used 'valid' convs (572x572 -> 388x388
output, so it needed CROPPING before concat). Keras implementations use
'same' padding, so no crop is needed.

COMPONENTS
1. ENCODER block: Conv3x3-ReLU -> (Dropout/BN) -> Conv3x3-ReLU -> MaxPool2x2.
   Captures context; the receptive field grows.
2. BOTTLENECK: deepest, most abstract features (8x8x256 here).
3. DECODER block: Conv2DTranspose(2x2, stride 2) upsamples -> CONCATENATE with
   the same-resolution encoder feature map -> two Conv3x3.
4. SKIP CONNECTIONS: carry high-resolution edge/location info, giving sharp
   boundaries. They also help gradient flow. (These are concatenation, not
   addition as in ResNet.)
5. OUTPUT: Conv 1x1 maps features to classes.
     binary     : 1 filter + sigmoid + BCE/Dice loss
     multi-class: n filters + softmax + categorical CE (the faculty
                  simple_multi_unet_model.py: n_classes=4, softmax, Jaccard metric)

WHY U-NET WORKS WELL
 - Works with FEW training images (paper: ~30) when combined with heavy
   augmentation. Our QP has 150.
 - FCN: no dense layers, so any input size works (divisible by 2^depth).
 - Precise localization from skip connections plus context from depth.
 - Fast end-to-end inference: whole image in one pass.

U-NET vs FCN vs SegNet
| Model  | Skip info                     | Upsampling          |
|--------|-------------------------------|---------------------|
| FCN    | Add score maps (few skips)    | Transposed conv / bilinear |
| SegNet | Pooling indices only          | Max-unpooling       |
| U-Net  | Concatenate full feature maps at every level | Transposed conv |

VARIANTS: U-Net++ (nested dense skips), Attention U-Net, ResUNet,
U-Net with a pretrained encoder (segmentation_models: resnet34/vgg16, ANS 49),
3-D U-Net.

################################################################################
ANSWER 31 [HIGH]  SEGMENTATION METRICS & LOSSES - IoU/JACCARD, DICE
################################################################################
For predicted mask P and ground truth G (binary, after threshold 0.5):
  Pixel accuracy = correct pixels / total pixels  (misleading with imbalance:
                   a mask that is 95% background gives 95% accuracy by
                   predicting all zeros!)
  IoU / Jaccard  = |P ∩ G| / |P ∪ G| = TP / (TP + FP + FN)
  Dice / F1      = 2|P ∩ G| / (|P| + |G|) = 2TP / (2TP + FP + FN)
  Relation       : Dice = 2 IoU / (1 + IoU) ; Dice >= IoU
  mIoU           = mean IoU over classes
WORKED (verified): |P|=50 px, |G|=40 px, overlap 30 px
  IoU = 30/(50+40-30) = 30/60 = 0.50 ; Dice = 2*30/(50+40) = 60/90 = 0.667

LOSSES
| Loss                | Formula                                   | Use                    |
|---------------------|-------------------------------------------|------------------------|
| Binary CE           | -mean[y log p + (1-y) log(1-p)]          | Binary masks (default) |
| Categorical CE      | -sum y_c log p_c per pixel                | Multi-class            |
| Dice loss           | 1 - (2 sum(yp) + s)/(sum y + sum p + s)  | Imbalanced foreground  |
| Jaccard loss        | 1 - (sum(yp)+s)/(sum y + sum p - sum yp + s) | Imbalance          |
| BCE + Dice          | BCE + Dice loss                           | Best of both, common   |
| Focal loss          | -alpha (1-p_t)^gamma log p_t              | Hard pixels            |
(s = smoothing constant, e.g. 1, which avoids divide-by-zero when a mask is empty.
Some masks in Unet_Dataset are all zeros.)

KERAS CODE
  def dice_coef(y_true, y_pred, smooth=1.0):
      y_true = tf.reshape(tf.cast(y_true, tf.float32), [-1])
      y_pred = tf.reshape(tf.cast(y_pred, tf.float32), [-1])
      inter = tf.reduce_sum(y_true * y_pred)
      return (2.0 * inter + smooth) / (tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + smooth)
  def dice_loss(y_true, y_pred):
      return 1.0 - dice_coef(y_true, y_pred)
  def jacard_coef(y_true, y_pred, smooth=1.0):          # as in faculty .py file
      y_true = tf.reshape(tf.cast(y_true, tf.float32), [-1])
      y_pred = tf.reshape(tf.cast(y_pred, tf.float32), [-1])
      inter = tf.reduce_sum(y_true * y_pred)
      return (inter + smooth) / (tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - inter + smooth)
  # Built-in thresholded IoU metric:
  tf.keras.metrics.BinaryIoU(target_class_ids=[1], threshold=0.5, name="iou")

################################################################################
ANSWER 32 [MEDIUM]  DEPTHWISE SEPARABLE CONVOLUTION
################################################################################
DEFINITION: factorize a standard convolution into
 (1) DEPTHWISE conv: one F x F filter PER input channel (spatial filtering only,
     no channel mixing), followed by
 (2) POINTWISE conv: a 1x1 conv that mixes channels and sets the output depth.

 Standard:   input DxDxM --[N filters FxFxM]--> DxDxN
 Separable:  input DxDxM --[M filters FxFx1]--> DxDxM --[N filters 1x1xM]--> DxDxN

COST (output map Do x Do, kernel F, M in, N out)
  Standard  : params F*F*M*N        ; mult-adds F*F*M*N*Do*Do
  Separable : params F*F*M + M*N     ; mult-adds (F*F*M + M*N)*Do*Do
  Ratio     = 1/N + 1/F^2   (3x3 kernels: about 8-9x cheaper)
WORKED (verified): F=3, M=32, N=64
  Standard  = 3*3*32*64 = 18,432 weights
  Separable = 3*3*32 + 32*64 = 288 + 2,048 = 2,336 weights
  Ratio = 2336/18432 = 0.127 = 1/64 + 1/9  -> ~7.9x fewer
  (This matches MobileNet's conv_dw_1 (288 params) + conv_pw_1 (2048) in the
  localization notebook summary.)

KERAS: layers.SeparableConv2D(64, 3, padding='same', activation='relu')
  or   layers.DepthwiseConv2D(3, padding='same') + layers.Conv2D(64, 1)
USE: mobile/edge models (MobileNet, Xception, EfficientNet). Slight accuracy
loss for a large speed/size gain.

################################################################################
ANSWER 33 [MEDIUM]  MOBILENET (v1 and v2)
################################################################################
MobileNetV1 (Howard 2017): built from depthwise separable conv blocks
  [DW 3x3 -> BN -> ReLU -> PW 1x1 -> BN -> ReLU] x 13, plus a first standard
  conv (stride 2). ~4.2M params, 28 layers, about 70% ImageNet top-1 (similar to
  VGG16 with 30x fewer params).
  HYPER-PARAMETERS:
   - Width multiplier alpha (0.25, 0.5, 0.75, 1.0): thins every layer
     (channels x alpha); cost scales ~alpha^2. (Notebook: ALPHA = 1.0;
     "higher width means more accurate but slower".)
   - Resolution multiplier rho: input 224/192/160/128; cost scales ~rho^2.
  keras: MobileNet(input_shape=(128,128,3), include_top=False) gives 4x4x1024
  (as in notebooks S3 workout2 and Session 4 localization).

MobileNetV2 (Sandler 2018) - THIS IS base_model.keras in the QP
  INVERTED RESIDUAL block with LINEAR BOTTLENECK:
    x (narrow, e.g. 24ch) -> 1x1 conv EXPAND (x6) + BN + ReLU6
                          -> 3x3 DEPTHWISE + BN + ReLU6
                          -> 1x1 conv PROJECT (linear, no ReLU) + BN -> narrow
                          -> + x (residual add when stride 1 and same channels)
  "Inverted" because the skip connects the thin bottlenecks (ResNet connects
  wide ones). "Linear" because ReLU on low-dim features destroys information.
  Structure: Conv 32 s2 -> 17 bottleneck blocks (16..320 channels) ->
  Conv 1x1 1280 -> (GAP -> FC 1000). ~3.5M params; 224x224 input gives a
  7x7x1280 final map.
  base_model.keras layers verified: Conv1, expanded_conv_*, block_1..block_16
  (_expand/_depthwise/_project, Add), Conv_1 (1280), out_relu.

V1 vs V2
| Aspect         | MobileNetV1               | MobileNetV2                         |
|----------------|---------------------------|-------------------------------------|
| Block          | DW sep conv               | Inverted residual + linear bottleneck |
| Skip connection| No                        | Yes (between bottlenecks)           |
| Activation     | ReLU                      | ReLU6, linear projection            |
| Params         | 4.2M                      | 3.4-3.5M                            |
| Final features | 7x7x1024 (224 input)      | 7x7x1280 (224 input)                |
| preprocess     | mobilenet.preprocess_input ([-1,1]) | mobilenet_v2.preprocess_input ([-1,1]) |

################################################################################
ANSWER 34 [OPTIONAL]  GENERATIVE ADVERSARIAL NETWORKS (Session 7)
################################################################################
DEFINITION: a GAN (Goodfellow 2014) trains two networks against each other:
  GENERATOR G(z): noise z ~ N(0,1) -> fake image (tries to fool D)
  DISCRIMINATOR D(x): image -> probability it is real (tries to catch fakes)

  z (noise) -> [G] -> fake image ---+
                                     +--> [D] -> real / fake
  real images ----------------------+

MINIMAX OBJECTIVE
  min_G max_D  V(D,G) = E_x[log D(x)] + E_z[log(1 - D(G(z)))]
TRAINING (alternate): (1) update D on real (label 1) + fake (label 0);
(2) update G so that D(G(z)) -> 1 (non-saturating loss -log D(G(z))).
At equilibrium, G reproduces the data distribution and D = 0.5.
DCGAN: conv/transposed-conv, BN, LeakyReLU in D, tanh output in G.
PROBLEMS: mode collapse, training instability, vanishing gradients for G.
VARIANTS: DCGAN, cGAN (class-conditioned), Pix2Pix (paired image translation,
U-Net generator), CycleGAN (unpaired), StyleGAN, WGAN (Wasserstein loss).
APPLICATIONS: image synthesis, super-resolution, data augmentation, inpainting,
style transfer.

================================================================================
              SECTION B - CNN CODING (ANSWERS 35 - 41)
================================================================================
SETUP (all code in Sections B and C)
  - Tested on TensorFlow 2.18 / Keras 3 (CPU) with the real 3_food_classes,
    base_model.keras and Unet_Dataset folders. Also works on Colab (TF 2.x).
  - Put the dataset folder next to the notebook, or CHANGE DATA_DIR.
    On Colab: from google.colab import drive; drive.mount('/content/drive')
              DATA_DIR = "/content/drive/MyDrive/3_food_classes"
  - In Jupyter/Colab, delete the line matplotlib.use("Agg") and use plt.show().
  - Imports used everywhere:
      import os, numpy as np, tensorflow as tf
      from tensorflow import keras
      from tensorflow.keras import layers

DATASET GOTCHA FOUND WHILE TESTING (important for Q2/Q3/Q4):
  The train folder is mostly SQUARE images (127 of 225 are 512x512), but ALL 30
  test images are rectangular (512x384 or 384x512). Plain resizing squashes the
  test images differently from train, which creates a train/test mismatch. Fix:
  crop_to_aspect_ratio=True in image_dataset_from_directory (centre-crop to
  square, then resize). In testing this lifted baseline test accuracy from ~0.37
  to ~0.53.

################################################################################
ANSWER 35 [HIGH]  LOADING AN IMAGE DATASET FROM FOLDERS
################################################################################
Folder layout expected (labels = sub-folder names):
  3_food_classes/
     train/chicken_curry/*.jpg  train/chicken_wings/*.jpg  train/fried_rice/*.jpg
     test/ chicken_curry/        test/ chicken_wings/        test/ fried_rice/

METHOD 1 (modern, recommended): image_dataset_from_directory -> tf.data.Dataset
  train_ds = keras.utils.image_dataset_from_directory(
      "3_food_classes/train", validation_split=0.2, subset="training", seed=42,
      image_size=(128,128), batch_size=32, label_mode="categorical",
      crop_to_aspect_ratio=True)
  val_ds   = keras.utils.image_dataset_from_directory(
      "3_food_classes/train", validation_split=0.2, subset="validation", seed=42,
      image_size=(128,128), batch_size=32, label_mode="categorical",
      crop_to_aspect_ratio=True)
  test_ds  = keras.utils.image_dataset_from_directory(
      "3_food_classes/test", image_size=(128,128), batch_size=32,
      label_mode="categorical", shuffle=False, crop_to_aspect_ratio=True)
  print(train_ds.class_names)          # ['chicken_curry','chicken_wings','fried_rice']
  # Output when run: Found 225 files belonging to 3 classes. Using 180 files for
  # training. / Using 45 files for validation. / Found 30 files belonging to 3 classes.
  # label_mode: "categorical" (one-hot -> categorical_crossentropy)
  #             "int" (integers -> sparse_categorical_crossentropy)
  #             "binary" (2 classes -> sigmoid + binary_crossentropy)
  # SAME seed + validation_split in both calls, otherwise train/val overlap!

METHOD 2 (legacy, used in faculty notebook S2_1): ImageDataGenerator
  from tensorflow.keras.preprocessing.image import ImageDataGenerator
  train_gen = ImageDataGenerator(rescale=1./255, validation_split=0.2,
                 rotation_range=30, width_shift_range=0.2, height_shift_range=0.2,
                 shear_range=0.2, zoom_range=0.2, horizontal_flip=True,
                 fill_mode="reflect")
  test_gen  = ImageDataGenerator(rescale=1./255)
  train_it = train_gen.flow_from_directory("3_food_classes/train", target_size=(128,128),
                 batch_size=32, class_mode="categorical", subset="training", seed=42)
  val_it   = train_gen.flow_from_directory("3_food_classes/train", target_size=(128,128),
                 batch_size=32, class_mode="categorical", subset="validation", seed=42)
  test_it  = test_gen.flow_from_directory("3_food_classes/test", target_size=(128,128),
                 batch_size=32, class_mode="categorical", shuffle=False)
  print(train_it.class_indices)        # {'chicken_curry': 0, 'chicken_wings': 1, 'fried_rice': 2}
  model.fit(train_it, validation_data=val_it, epochs=30)   # NOT fit_generator (removed)
  # Note: with validation_split the val subset ALSO gets augmentation here;
  # that's acceptable in the exam, or use a separate rescale-only generator.

METHOD 3 (manual, numpy arrays; useful for small data or custom pairing):
  import glob, cv2
  X, y = [], []
  for idx, cls in enumerate(sorted(os.listdir(TRAIN_DIR))):
      for p in glob.glob(os.path.join(TRAIN_DIR, cls, "*.jpg")):
          img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)   # BGR -> RGB!
          X.append(cv2.resize(img, (128,128))); y.append(idx)
  X = np.array(X, dtype="float32")/255.0
  y = keras.utils.to_categorical(y, num_classes=3)
  from sklearn.model_selection import train_test_split
  X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

VISUALIZE A BATCH
  import matplotlib.pyplot as plt
  for images, labels in train_ds.take(1):
      plt.figure(figsize=(8,8))
      for i in range(9):
          plt.subplot(3,3,i+1); plt.imshow(images[i].numpy().astype("uint8"))
          plt.title(train_ds.class_names[np.argmax(labels[i])]); plt.axis("off")
  plt.show()

################################################################################
ANSWER 36 [HIGH]  BASELINE CNN <= 20,000 PARAMS, <= 3 LAYERS   (Model QP Q2, 10 marks)
################################################################################
Q: Build a baseline CNN from scratch on 3_food_classes. Parameters <= 20000;
   at most 3 layers excluding input and output; optimizer must be batch,
   mini-batch or stochastic gradient descent.

LOGIC
 - Constraint 1 (params): Flatten -> Dense explodes params (a 32x32x16 map
   flattened into Dense(3) alone is 49K). So use GlobalAveragePooling2D (0 params).
 - Constraint 2 (<=3 layers): the hidden layers are Conv2D, Conv2D and GAP. I
   use STRIDED convs (stride 2) to down-sample, so no extra MaxPool layers are
   needed, and rescaling 1/255 is done in the data pipeline (not as a layer).
   This satisfies even the strictest reading, where every Keras layer counts.
 - Constraint 3 (optimizer): keras.optimizers.SGD = gradient descent. The
   batch_size decides the variant: 32 = mini-batch GD (used). Momentum 0.9 is
   allowed since it is still SGD; plain SGD lr 0.01 stayed at chance level
   (~0.33) for 40 epochs in testing.
 - Param count (verified with model.summary()):
     Conv2D(32,3x3,s2): (3*3*3+1)*32  =    896
     Conv2D(48,3x3,s2): (3*3*32+1)*48 = 13,872
     GAP              : 0
     Dense(3)         : (48+1)*3      =    147
     TOTAL            =                 14,915  <= 20,000  (assert in the code)

CODE (tested)
# ===================== Q2: BASELINE CNN (<=20,000 params, <=3 layers) =====================
import os, numpy as np, tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

tf.random.set_seed(42); np.random.seed(42)

DATA_DIR  = "3_food_classes"            # CHANGE: path to dataset folder
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR  = os.path.join(DATA_DIR, "test")
IMG_SIZE  = (128, 128)                  # CHANGE: 64/96/128 (params do not depend on it with GAP)
BATCH     = 32                          # mini-batch GD (see GD choice below)
EPOCHS    = int(os.environ.get("EPOCHS", 50))   # CHANGE: 30-100

# 1. Load data (labels from folder names), 80/20 train/validation split
train_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR, validation_split=0.2, subset="training", seed=42,
    image_size=IMG_SIZE, batch_size=BATCH, label_mode="categorical", crop_to_aspect_ratio=True)
val_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR, validation_split=0.2, subset="validation", seed=42,
    image_size=IMG_SIZE, batch_size=BATCH, label_mode="categorical", crop_to_aspect_ratio=True)
test_ds = keras.utils.image_dataset_from_directory(
    TEST_DIR, image_size=IMG_SIZE, batch_size=BATCH,
    label_mode="categorical", shuffle=False, crop_to_aspect_ratio=True)
class_names = train_ds.class_names
print("Classes:", class_names)          # ['chicken_curry', 'chicken_wings', 'fried_rice']
NUM_CLASSES = len(class_names)

# 2. Scale pixels 0-255 -> 0-1 in the data pipeline (keeps the model's layer count minimal)
norm = lambda x, y: (tf.cast(x, tf.float32) / 255.0, y)
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.map(norm).cache().shuffle(500).prefetch(AUTOTUNE)
val_ds   = val_ds.map(norm).cache().prefetch(AUTOTUNE)
test_ds  = test_ds.map(norm).cache().prefetch(AUTOTUNE)

# 3. Model: 3 hidden layers (Conv, Conv, GlobalAvgPool) + output Dense
#    Strided convs down-sample (no separate pooling layers needed).
model = keras.Sequential([
    keras.Input(shape=IMG_SIZE + (3,)),                                   # input (not counted)
    layers.Conv2D(32, 3, strides=2, padding="same", activation="relu"),  # hidden layer 1:   896 params
    layers.Conv2D(48, 3, strides=2, padding="same", activation="relu"),  # hidden layer 2: 13,872 params
    layers.GlobalAveragePooling2D(),                                      # hidden layer 3:      0 params
    layers.Dense(NUM_CLASSES, activation="softmax"),                      # output:            147 params
], name="baseline_cnn")
model.summary()

# 4. Verify the constraints
total_params = model.count_params()
print("Total params:", total_params, "| hidden layers:", len(model.layers) - 1)
assert total_params <= 20000, "Too many parameters!"
assert len(model.layers) - 1 <= 3, "Too many hidden layers!"

# 5. Optimizer: plain SGD = gradient descent. batch_size decides the GD type:
#    mini-batch GD -> BATCH=32 (used) ; batch GD -> BATCH = no. of train images ; stochastic GD -> BATCH=1
model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.05, momentum=0.9),   # CHANGE lr 0.01-0.1
              loss="categorical_crossentropy", metrics=["accuracy"])

# 6. Train
history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

# 7. Evaluate on the unseen test set
test_loss, test_acc = model.evaluate(test_ds)
print(f"Test accuracy: {test_acc:.4f} | Test loss: {test_loss:.4f}")

EXPECTED OUTPUT (format; numbers vary per run)
  Classes: ['chicken_curry', 'chicken_wings', 'fried_rice']
  Model: "baseline_cnn" ... Total params: 14,915 (58.26 KB)
  Total params: 14915 | hidden layers: 3
  Epoch 1/50 ... 6/6 - accuracy: ... - loss: ... - val_accuracy: ... - val_loss: ...
  Test accuracy: 0.xxxx | Test loss: x.xxxx
  (Observed in one CPU test run: test accuracy ~0.53, val ~0.64. A baseline is
  expected to be modest with 15K params and 180 images. That is exactly why Q3
  asks you to improve it.)

ALTERNATIVE BASELINE (if the examiner counts only Conv/Dense "weight" layers and
allows pooling):
  model = keras.Sequential([
      keras.Input(shape=(128,128,3)),
      layers.Rescaling(1./255),
      layers.Conv2D(16, 3, activation="relu"),  layers.MaxPooling2D(),   # 448
      layers.Conv2D(32, 3, activation="relu"),  layers.MaxPooling2D(),   # 4,640
      layers.Conv2D(32, 3, activation="relu"),                            # 9,248
      layers.GlobalAveragePooling2D(),
      layers.Dense(3, activation="softmax")])                             # 99
  # total 14,435 params (3 conv layers + output). State your interpretation in a
  # comment: "3 trainable hidden layers; pooling/GAP are parameter-free operations".

CHANGE GUIDE
| Want to...                     | Change                                                  |
|--------------------------------|---------------------------------------------------------|
| Batch GD                       | BATCH = 180 (all training images) -> 1 update/epoch; raise EPOCHS |
| Stochastic GD                  | BATCH = 1 -> 180 updates/epoch (slow, noisy)            |
| Different #classes             | Automatic (NUM_CLASSES from folders)                    |
| Smaller image (faster)         | IMG_SIZE=(64,64): params unchanged thanks to GAP        |
| More capacity, still <=20K     | Conv(32)->Conv(64)? (896+18,496+195=19,587)  OK         |
| Use Flatten (if asked)         | Must shrink a lot: e.g. Conv(8,s4)->Conv(8,s4)->Flatten (8x8x8=512)->Dense(3): 224+584+1539=2,347 |

COMMON MISTAKES
 - Using Flatten -> Dense(64): instantly >20K params, failing the constraint.
 - Using Adam in Q2: the question demands (mini-)batch/stochastic GD.
 - Forgetting to scale pixels: the model then learns very slowly.
 - Different seed in the training/validation calls, causing data leakage.
 - Not printing model.summary(): show the examiner the param count!

################################################################################
ANSWER 37 [HIGH]  BATCH vs MINI-BATCH vs STOCHASTIC GD IN KERAS
################################################################################
In Keras the OPTIMIZER is SGD for all three. The GD variant = batch_size:
  N_TRAIN = 180                     # images used for training (after 80/20 split)
  # (a) Batch GD: whole training set per update
  model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.05), loss="categorical_crossentropy", metrics=["accuracy"])
  train_full = keras.utils.image_dataset_from_directory(TRAIN_DIR, validation_split=0.2,
                 subset="training", seed=42, image_size=IMG_SIZE, batch_size=N_TRAIN,
                 label_mode="categorical", crop_to_aspect_ratio=True)
  # (b) Mini-batch GD: batch_size=32 (default; best trade-off)
  # (c) Stochastic GD : batch_size=1
  # With NumPy arrays:  model.fit(X_train, y_train, batch_size=len(X_train))  # batch GD
  #                     model.fit(X_train, y_train, batch_size=32)            # mini-batch
  #                     model.fit(X_train, y_train, batch_size=1)             # stochastic
| Variant    | batch_size | Updates/epoch (180 imgs) | Gradient noise | Memory | Epochs needed |
|------------|------------|--------------------------|----------------|--------|---------------|
| Batch      | 180        | 1                        | None           | High   | Many (100+)   |
| Mini-batch | 32         | 6                        | Moderate       | Medium | Moderate      |
| Stochastic | 1          | 180                      | High           | Low    | Few, but slow per epoch |
OTHER OPTIMIZERS (for Q3, "any optimizer"):
  keras.optimizers.SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
  keras.optimizers.RMSprop(learning_rate=1e-3)
  keras.optimizers.Adam(learning_rate=1e-3)          # default choice
  keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4)
  keras.optimizers.Adagrad(learning_rate=0.01)
  Note: tf.keras.optimizers.Adam(lr=...) is OLD syntax; use learning_rate=.

################################################################################
ANSWER 38 [HIGH]  IMPROVED CNN + AUGMENTATION + SAVE BEST WEIGHTS  (Model QP Q3, 20 marks)
################################################################################
Q: Improve the baseline: data augmentation required, no parameter limit, more
   than 3 layers allowed, any optimizer, use callbacks to save the best weights.

LOGIC (each improvement maps to a mark-worthy point)
 1. Data augmentation layers (flip, rotation, zoom, translation, contrast).
    These are active only in training.
 2. Deeper network: 4 conv blocks (32-64-128-256) to learn richer features.
 3. BatchNormalization (momentum=0.9) for faster, more stable training. With
    only 6 steps per epoch, the default momentum 0.99 left the BN statistics
    un-warmed and validation stuck at ~0.44 in testing.
 4. Dropout 0.5/0.3 + L2(1e-4): regularization against overfitting on 180 images.
 5. GAP instead of Flatten: fewer params, less overfitting.
 6. Adam optimizer (adaptive learning rate).
 7. Callbacks: ModelCheckpoint (best val_accuracy weights), EarlyStopping,
    ReduceLROnPlateau.
 8. Reload the best weights, evaluate on test, and plot curves.

CODE (tested)
# ===================== Q3: IMPROVED CNN + AUGMENTATION + SAVE BEST WEIGHTS =====================
import os, numpy as np, tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

tf.random.set_seed(42); np.random.seed(42)

DATA_DIR  = "3_food_classes"                  # CHANGE: dataset path
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR  = os.path.join(DATA_DIR, "test")
IMG_SIZE  = (128, 128)                        # CHANGE: 150/160/224 (slower, maybe better)
BATCH     = 32
EPOCHS    = int(os.environ.get("EPOCHS", 100)) # EarlyStopping stops earlier if no gain
BEST_WEIGHTS = "best_food_cnn.weights.h5"     # Keras 3: weights files MUST end with .weights.h5

# 1. Data (same split as baseline -> fair comparison)
train_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR, validation_split=0.2, subset="training", seed=42,
    image_size=IMG_SIZE, batch_size=BATCH, label_mode="categorical", crop_to_aspect_ratio=True)
val_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR, validation_split=0.2, subset="validation", seed=42,
    image_size=IMG_SIZE, batch_size=BATCH, label_mode="categorical", crop_to_aspect_ratio=True)
test_ds = keras.utils.image_dataset_from_directory(
    TEST_DIR, image_size=IMG_SIZE, batch_size=BATCH,
    label_mode="categorical", shuffle=False, crop_to_aspect_ratio=True)
class_names = train_ds.class_names
NUM_CLASSES = len(class_names)
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(500).prefetch(AUTOTUNE)
val_ds   = val_ds.cache().prefetch(AUTOTUNE)
test_ds  = test_ds.cache().prefetch(AUTOTUNE)

# 2. Data augmentation (active only during training; automatically OFF in evaluate/predict)
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.2),
    layers.RandomTranslation(0.1, 0.1),
    layers.RandomContrast(0.2),
], name="augmentation")

# 3. Deeper CNN: 4 conv blocks + BatchNorm + Dropout + L2 + GAP head
def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                      kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization(momentum=0.9)(x)   # 0.9: few steps/epoch on small data
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)
    return x

inputs = keras.Input(shape=IMG_SIZE + (3,))
x = data_augmentation(inputs)
x = layers.Rescaling(1.0 / 255)(x)
for f in [32, 64, 128, 256]:                  # CHANGE: number/size of blocks
    x = conv_block(x, f)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.5)(x)
x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
model = keras.Model(inputs, outputs, name="improved_cnn")
model.summary()

# 4. Any optimizer allowed -> Adam
model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
              loss="categorical_crossentropy", metrics=["accuracy"])

# 5. Callbacks: save BEST weights, stop early, reduce LR on plateau
callbacks = [
    keras.callbacks.ModelCheckpoint(BEST_WEIGHTS, monitor="val_accuracy", mode="max",
                                    save_best_only=True, save_weights_only=True, verbose=1),
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5),
]

# 6. Train
history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)

# 7. Reload the best saved weights and evaluate on the test set
model.load_weights(BEST_WEIGHTS)
test_loss, test_acc = model.evaluate(test_ds)
print(f"Best-weights test accuracy: {test_acc:.4f} | loss: {test_loss:.4f}")
print("Best weights saved at:", os.path.abspath(BEST_WEIGHTS))

# 8. (Optional) plot curves to show improvement / over-fitting
import matplotlib
matplotlib.use("Agg")                         # remove this line in Jupyter/Colab
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1); plt.plot(history.history["accuracy"], label="train"); plt.plot(history.history["val_accuracy"], label="val"); plt.title("Accuracy"); plt.legend()
plt.subplot(1, 2, 2); plt.plot(history.history["loss"], label="train"); plt.plot(history.history["val_loss"], label="val"); plt.title("Loss"); plt.legend()
plt.savefig("q3_curves.png")                  # in a notebook use plt.show()

EXPECTED OUTPUT (format)
  Model: "improved_cnn" ... Total params: 423,139 ; Non-trainable params: 960 (BN moving stats)
  Epoch 5: val_accuracy improved from 0.5xxx to 0.6xxx, saving model to best_food_cnn.weights.h5
  ...
  Epoch 41: early stopping  (Restoring model weights from the end of the best epoch)
  Best-weights test accuracy: 0.xxxx | loss: x.xxxx
  (One CPU test run: val accuracy rose to ~0.76 vs ~0.64 for the baseline. Test
  accuracy on the tiny 30-image test set varied from 0.43 to 0.53 across runs
  (+/-1 image = 3.3%). Expect noisy numbers. Transfer learning (ANS 42) jumps to
  ~0.90 on the same test set: the take-away for small datasets.)

BASELINE vs IMPROVED TABLE (write this in your answer)
| Aspect          | Baseline (Q2)            | Improved (Q3)                         |
|-----------------|--------------------------|---------------------------------------|
| Layers          | 2 conv + GAP             | 4 conv blocks + BN + GAP + Dense      |
| Params          | 14,915                   | 423,139                                |
| Augmentation    | None                     | Flip, rotate, zoom, shift, contrast   |
| Regularization  | None                     | Dropout, L2, BN                       |
| Optimizer       | SGD (mini-batch)         | Adam + ReduceLROnPlateau              |
| Callbacks       | None                     | ModelCheckpoint, EarlyStopping        |
| Saved artifact  | -                        | best_food_cnn.weights.h5              |

ALTERNATIVE AUGMENTATION (ImageDataGenerator style, as in faculty notebook):
  see ANS 35 Method 2, then model.fit(train_it, validation_data=val_it, epochs=60,
  callbacks=callbacks). Remove the augmentation/Rescaling layers from the model
  (the generator already rescales).

SAVE / LOAD OPTIONS
  model.save("food_cnn.keras")                         # full model (arch+weights+optimizer)
  m2 = keras.models.load_model("food_cnn.keras")
  model.save_weights("food_cnn.weights.h5")            # weights only
  model.load_weights("food_cnn.weights.h5")            # needs the same architecture
  # Keras 3 rule: save()/ModelCheckpoint(full) -> ".keras" ; weights -> ".weights.h5"
  # Old ".h5" for full models still works with a legacy warning; './Check_Point' (no ext) FAILS.

COMMON MISTAKES
 - Augmenting the validation/test data (only training should be augmented).
 - ModelCheckpoint("best.h5", save_weights_only=True) raises an error in Keras 3;
   the file name must end in .weights.h5.
 - monitor="val_accuracy" with mode="min" (wrong direction). Use max for accuracy
   and min for loss.
 - Forgetting model.load_weights(...) before the final evaluation, so you report
   the last epoch instead of the best one.
 - Adding Rescaling AND using ImageDataGenerator(rescale=1/255): double scaling.

################################################################################
ANSWER 39 [HIGH]  CALLBACKS - SAVE BEST WEIGHTS, EARLY STOPPING, LR SCHEDULE
################################################################################
  from tensorflow.keras.callbacks import (ModelCheckpoint, EarlyStopping,
                                          ReduceLROnPlateau, CSVLogger, LearningRateScheduler)
  checkpoint_weights = ModelCheckpoint(
      filepath="best.weights.h5",      # weights only -> must end with .weights.h5
      monitor="val_accuracy", mode="max",
      save_best_only=True, save_weights_only=True, verbose=1)
  checkpoint_model = ModelCheckpoint(
      filepath="best_model.keras",     # full model -> .keras
      monitor="val_loss", mode="min", save_best_only=True)
  checkpoint_epochs = ModelCheckpoint("ckpt_epoch{epoch:02d}_{val_accuracy:.2f}.weights.h5",
      save_weights_only=True)           # one file per epoch
  early = EarlyStopping(monitor="val_loss", patience=10, min_delta=0.001,
                        mode="min", restore_best_weights=True, verbose=1)
  reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1)
  logger = CSVLogger("training_log.csv")
  sched = LearningRateScheduler(lambda epoch, lr: lr if epoch < 10 else lr * 0.9)

  history = model.fit(train_ds, validation_data=val_ds, epochs=100,
                      callbacks=[checkpoint_weights, early, reduce_lr, logger])
  model.load_weights("best.weights.h5")            # restore best
  best_model = keras.models.load_model("best_model.keras")   # or load the full model
  # custom loss/metric in model? -> load_model(path, custom_objects={"dice_coef": dice_coef})

FACULTY NOTEBOOK S2_2 VERSION (MNIST), updated for Keras 3:
  EarlyStopping(monitor='val_loss', patience=3, mode='min', min_delta=0.001)
  ModelCheckpoint('./Check_Point.keras', monitor='val_loss', save_best_only=True)
  model.fit(X_train, y_train, batch_size=32, epochs=10, validation_split=0.2, callbacks=[...])

CUSTOM CALLBACK (if asked):
  class StopAtAcc(keras.callbacks.Callback):
      def on_epoch_end(self, epoch, logs=None):
          if logs.get("val_accuracy", 0) >= 0.95:
              print("\nReached 95% val accuracy - stopping"); self.model.stop_training = True

################################################################################
ANSWER 40 [MEDIUM]  HYPERPARAMETER / IMPROVEMENT GUIDE
################################################################################
DIAGNOSE FROM CURVES (plot history.history["loss"] / ["val_loss"])
| Symptom                                  | Problem      | Fix                                                |
|------------------------------------------|--------------|----------------------------------------------------|
| train acc high, val acc low, gap grows   | Overfitting  | Augmentation, Dropout, L2, fewer params/GAP, EarlyStopping, TL |
| train and val both low                   | Underfitting | More layers/filters, more epochs, higher lr, less regularization |
| loss NaN / exploding                     | lr too high  | Lower lr (1e-4), BN, gradient clipping (clipnorm=1.0) |
| loss flat from epoch 1 (acc = 1/#classes)| lr too low / no scaling / dead ReLU | Scale pixels, raise lr, momentum, check labels |
| val metric jumps wildly                  | Tiny val set / BN stats | Bigger val split, BN momentum 0.9, smaller lr |
| val good, test bad                       | Distribution shift | Check preprocessing (aspect ratio!), same pipeline for test |

TYPICAL VALUES
  learning rate: SGD 0.01-0.1 (+momentum 0.9), Adam 1e-3 (scratch) / 1e-4 (TL head) / 1e-5 (fine-tune)
  batch size: 16-64 ; epochs: 30-100 with EarlyStopping ; dropout 0.2-0.5 ; L2 1e-4
  filters: 32-64-128-256 doubling ; kernels 3x3 ; image size: 128-224

KERAS TUNER (if asked for automatic tuning)
  # pip install keras-tuner
  import keras_tuner as kt
  def build(hp):
      m = keras.Sequential([keras.Input((128,128,3)), layers.Rescaling(1/255.)])
      for i in range(hp.Int("blocks", 2, 4)):
          m.add(layers.Conv2D(hp.Choice(f"f{i}", [32, 64, 128]), 3, activation="relu", padding="same"))
          m.add(layers.MaxPooling2D())
      m.add(layers.GlobalAveragePooling2D())
      m.add(layers.Dropout(hp.Float("drop", 0.2, 0.5, step=0.1)))
      m.add(layers.Dense(3, activation="softmax"))
      m.compile(keras.optimizers.Adam(hp.Choice("lr", [1e-2, 1e-3, 1e-4])),
                "categorical_crossentropy", metrics=["accuracy"])
      return m
  tuner = kt.RandomSearch(build, objective="val_accuracy", max_trials=10, directory="kt", project_name="food")
  tuner.search(train_ds, validation_data=val_ds, epochs=15)
  best_model = tuner.get_best_models(1)[0]

################################################################################
ANSWER 41 [MEDIUM]  CNN CODE VARIATIONS
################################################################################
(a) MNIST / Fashion-MNIST (grayscale 28x28, 10 classes) - faculty notebook S2_2 style
  (X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
  X_train = np.expand_dims(X_train, -1).astype("float32")/255.   # (60000,28,28,1)
  X_test  = np.expand_dims(X_test,  -1).astype("float32")/255.
  y_train = keras.utils.to_categorical(y_train, 10); y_test = keras.utils.to_categorical(y_test, 10)
  model = keras.Sequential([
      keras.Input((28,28,1)),
      layers.Conv2D(16, 3, activation="relu"), layers.MaxPooling2D(),   # 160 params
      layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),   # 4,640
      layers.Flatten(),                                                  # 5*5*32 = 800
      layers.Dense(64, activation="relu"),                               # 51,264
      layers.Dense(10, activation="softmax")])                           # 650 -> total 56,714
  model.compile("adam", "categorical_crossentropy", metrics=["accuracy"])
  model.fit(X_train, y_train, batch_size=32, epochs=10, validation_split=0.2)
  model.save("my_digit_model.keras")   # notebook used .h5 (legacy)
  # Fashion-MNIST: keras.datasets.fashion_mnist.load_data()  (same code)

(b) CIFAR-10 (32x32x3, 10 classes)
  (X_train, y_train), (X_test, y_test) = keras.datasets.cifar10.load_data()
  X_train, X_test = X_train/255., X_test/255.          # y is int (N,1) -> use sparse CE
  model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])

(c) BINARY classification (e.g. cats vs dogs)
  label_mode="binary"; last layer Dense(1, activation="sigmoid");
  loss="binary_crossentropy"; prediction: (model.predict(x) > 0.5).astype(int)

(d) PREDICT ONE NEW IMAGE
  img = keras.utils.load_img("test.jpg", target_size=(128,128))
  arr = keras.utils.img_to_array(img)                # (128,128,3), 0-255
  arr = np.expand_dims(arr, 0)                       # (1,128,128,3)  batch dim!
  # apply the SAME preprocessing as training: /255. if done in the pipeline,
  # nothing if Rescaling is inside the model, preprocess_input for TL
  probs = model.predict(arr / 255.0)[0]
  print(class_names[np.argmax(probs)], probs.max())

(e) CONFUSION MATRIX + CLASSIFICATION REPORT
  from sklearn.metrics import confusion_matrix, classification_report
  y_true = np.concatenate([np.argmax(y, axis=1) for _, y in test_ds])
  y_pred = np.argmax(model.predict(test_ds), axis=1)     # test_ds has shuffle=False!
  print(confusion_matrix(y_true, y_pred))
  print(classification_report(y_true, y_pred, target_names=class_names))

(f) VISUALIZE FEATURE MAPS (faculty notebook S2_1)
  first_conv = [l for l in model.layers if isinstance(l, layers.Conv2D)][0]
  fmap_model = keras.Model(model.inputs, first_conv.output)
  fmaps = fmap_model.predict(arr / 255.0)            # (1, H, W, filters)
  for i in range(8):
      plt.subplot(2, 4, i+1); plt.imshow(fmaps[0, :, :, i], cmap="viridis"); plt.axis("off")
  plt.show()
  # visualize filters: w, b = first_conv.get_weights()  -> w.shape (3,3,3,32)

(g) FUNCTIONAL API version of any Sequential model
  inp = keras.Input((128,128,3)); x = layers.Conv2D(32,3,activation="relu")(inp)
  x = layers.GlobalAveragePooling2D()(x); out = layers.Dense(3, activation="softmax")(x)
  model = keras.Model(inp, out)

================================================================================
        SECTION C - TRANSFER LEARNING & U-NET CODING (ANSWERS 42 - 51)
================================================================================

################################################################################
ANSWER 42 [HIGH]  TRANSFER LEARNING WITH base_model.keras   (Model QP Q4, 10 marks)
################################################################################
Q: cust_model = tf.keras.models.load_model("base_model.keras") contains only the
   convolutional layers (already frozen); input 224x224x3. Design the layers from
   Flatten to output for 3_food_classes and train only those.

WHAT IS INSIDE base_model.keras (verified by opening the file)
  - Keras 3.14 Functional model named "mobilenetv2_1.00_224" (MobileNetV2, alpha 1.0)
  - 154 layers, every one trainable=False ; input (None,224,224,3)
  - last layer "out_relu" -> output (None, 7, 7, 1280) ; 2,257,984 params (non-trainable)
  - No Rescaling layer inside, so apply mobilenet_v2.preprocess_input yourself
    (x/127.5 - 1 -> range [-1, 1]). Feeding 0-255 or 0-1 pixels hurts accuracy.
  In the exam, ALWAYS print these first (marks for "inspecting the base"):
    cust_model.summary(); print(cust_model.output_shape)
    print([l.name for l in cust_model.layers[:5]], cust_model.layers[-1].name)
    print(all(not l.trainable for l in cust_model.layers))

LOGIC
 1. Load the base; confirm it is frozen (cust_model.trainable=False also forces
    BN layers into inference mode).
 2. Load images at 224x224 (+ crop_to_aspect_ratio, see the SECTION B note), and
    apply preprocess_input.
 3. New head: Flatten (7*7*1280 = 62,720) -> Dropout -> Dense(128, relu) ->
    Dropout -> Dense(3, softmax).
 4. Adam with a small lr (1e-4), categorical CE, ModelCheckpoint + EarlyStopping.
 5. Evaluate on test with the best weights.
 Call cust_model(inputs, training=False) so BatchNorm uses the stored ImageNet
 statistics.

CODE (tested)
# ===================== Q4: TRANSFER LEARNING WITH base_model.keras =====================
import os, numpy as np, tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

tf.random.set_seed(42); np.random.seed(42)

DATA_DIR  = "3_food_classes"                 # CHANGE: dataset path
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR  = os.path.join(DATA_DIR, "test")
IMG_SIZE  = (224, 224)                       # MUST match base model input 224x224x3
BATCH     = 32
EPOCHS    = int(os.environ.get("EPOCHS", 15))
BEST_WEIGHTS = "best_tl_head.weights.h5"

# 1. Load the given pre-trained convolutional base (already frozen)
cust_model = tf.keras.models.load_model("base_model.keras")   # CHANGE path if needed
cust_model = tf.keras.models.load_model("base_model") # if a folder containing the model architecture and weights
print("Input :", cust_model.input_shape)      # (None, 224, 224, 3)
print("Output:", cust_model.output_shape)     # (None, 7, 7, 1280)  (MobileNetV2 conv base)
print("Trainable weights in base:", len(cust_model.trainable_weights))   # 0 -> frozen
cust_model.trainable = False                  # make sure (also keeps BatchNorm in inference mode)

# 2. Data. Base is MobileNetV2 (layer names Conv1, block_*_expand, out_relu; no Rescaling layer)
#    -> use mobilenet_v2.preprocess_input : pixels [0,255] -> [-1,1]
preprocess = keras.applications.mobilenet_v2.preprocess_input
train_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR, validation_split=0.2, subset="training", seed=42,
    image_size=IMG_SIZE, batch_size=BATCH, label_mode="categorical", crop_to_aspect_ratio=True)
val_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR, validation_split=0.2, subset="validation", seed=42,
    image_size=IMG_SIZE, batch_size=BATCH, label_mode="categorical", crop_to_aspect_ratio=True)
test_ds = keras.utils.image_dataset_from_directory(
    TEST_DIR, image_size=IMG_SIZE, batch_size=BATCH,
    label_mode="categorical", shuffle=False, crop_to_aspect_ratio=True)
class_names = train_ds.class_names
NUM_CLASSES = len(class_names)
AUTOTUNE = tf.data.AUTOTUNE
prep = lambda x, y: (preprocess(tf.cast(x, tf.float32)), y)
train_ds = train_ds.map(prep).cache().shuffle(500).prefetch(AUTOTUNE)
val_ds   = val_ds.map(prep).cache().prefetch(AUTOTUNE)
test_ds  = test_ds.map(prep).cache().prefetch(AUTOTUNE)

# 3. Design the layers from FLATTEN to OUTPUT (only these are trainable)
inputs = keras.Input(shape=IMG_SIZE + (3,))
x = cust_model(inputs, training=False)        # frozen feature extractor -> 7x7x1280
x = layers.Flatten()(x)                       # 62,720 features
x = layers.Dropout(0.5)(x)
x = layers.Dense(128, activation="relu")(x)   # (62720+1)*128 = 8,028,288 params
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)   # (128+1)*3 = 387
model = keras.Model(inputs, outputs, name="tl_food_classifier")
model.summary()                               # Trainable = 8,028,675 ; Non-trainable = base params

# 4. Compile + callbacks
model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4),
              loss="categorical_crossentropy", metrics=["accuracy"])
callbacks = [
    keras.callbacks.ModelCheckpoint(BEST_WEIGHTS, monitor="val_accuracy", mode="max",
                                    save_best_only=True, save_weights_only=True),
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
]

# 5. Train only the new head
history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)

# 6. Evaluate with best weights
model.load_weights(BEST_WEIGHTS)
test_loss, test_acc = model.evaluate(test_ds)
print(f"TL test accuracy: {test_acc:.4f} | loss: {test_loss:.4f}")

EXPECTED OUTPUT (format)
  Input : (None, 224, 224, 3)
  Output: (None, 7, 7, 1280)
  Trainable weights in base: 0
  Total params: 10,286,659 | Trainable params: 8,028,675 | Non-trainable params: 2,257,984
  Epoch 1/15 ... val_accuracy: 0.7xxx ...
  TL test accuracy: 0.xxxx
  (One CPU test run: train acc reached 1.00, val ~0.82, test 0.90 (27/30). This
  far exceeds the from-scratch CNN, which shows the benefit of transfer learning.)

HEAD PARAM MATH
  Flatten -> Dense(128): (62,720 + 1) * 128 = 8,028,288
  Dense(128) -> Dense(3): (128 + 1) * 3     =       387
  Trainable total                           = 8,028,675
  With GlobalAveragePooling2D instead of Flatten: (1280+1)*128 + 387 = 164,355
  (49x fewer, less overfitting). Mention it as an option, but the QP says
  "from flatten", so keep Flatten as the main answer.

OPTIONAL STAGE 2 - FINE-TUNING (extra marks if time permits)
  cust_model.trainable = True
  for layer in cust_model.layers[:-30]:          # keep all but the last ~30 layers frozen
      layer.trainable = False
  for layer in cust_model.layers:                # keep BN frozen (small data)
      if isinstance(layer, layers.BatchNormalization):
          layer.trainable = False
  model.compile(optimizer=keras.optimizers.Adam(1e-5),     # 10x-100x smaller lr
                loss="categorical_crossentropy", metrics=["accuracy"])
  model.fit(train_ds, validation_data=val_ds, epochs=10, callbacks=callbacks)

CHANGE GUIDE
| Situation                                         | Change                                           |
|---------------------------------------------------|--------------------------------------------------|
| Base output is already flat (None, 1280)          | Remove Flatten                                   |
| Base is VGG16 / ResNet50 / other                  | Use vgg16.preprocess_input / resnet50.preprocess_input (caffe BGR mean-subtraction) |
| Base contains a Rescaling layer                   | Feed raw 0-255 pixels; no preprocess_input       |
| Unknown base                                      | Check layer names; if unsure, x/255. still trains |
| Binary classes                                    | Dense(1, sigmoid) + binary_crossentropy, label_mode="binary" |
| Different #classes                                | Automatic from folders                           |
| Asked for Sequential                              | keras.Sequential([cust_model, layers.Flatten(), layers.Dense(128, activation="relu"), layers.Dense(3, activation="softmax")]) |

COMMON MISTAKES
 - Wrong image size (128 instead of 224) gives a shape error, or a different
   feature size.
 - Forgetting preprocess_input; with rescale=1/255 (the faculty S3 notebook did
   this) accuracy drops because MobileNet expects [-1,1].
 - Re-compiling after changing trainable is REQUIRED (trainable changes only take
   effect at compile).
 - Using a large lr (1e-2) on the head with Flatten (8M params) makes training
   unstable.
 - Calling cust_model.layers.pop() or editing the base: not required, just stack
   on top.

################################################################################
ANSWER 43 [MEDIUM]  KERAS.APPLICATIONS TL - MobileNet FEATURE EXTRACTION, FINE-TUNING, SVHN
################################################################################
(a) PREDICT WITH A PRE-TRAINED IMAGENET MODEL (faculty notebook S3 workout2)
  from tensorflow.keras.applications.mobilenet import MobileNet, preprocess_input, decode_predictions
  model = MobileNet()                                 # weights='imagenet', 224x224, 1000 classes
  img = keras.utils.load_img("elephant.jpg", target_size=(224, 224))
  x = preprocess_input(np.expand_dims(keras.utils.img_to_array(img), 0))   # -> [-1,1]
  print(decode_predictions(model.predict(x), top=3)[0])   # [(id, 'African_elephant', prob), ...]

(b) FEATURE EXTRACTION + CUSTOM HEAD (notebook: flowers, 5 classes, 128x128)
  from tensorflow.keras.applications import MobileNet
  from tensorflow.keras.applications.mobilenet import preprocess_input
  base = MobileNet(input_shape=(128,128,3), include_top=False, weights="imagenet")
  # MobileNet supports 128/160/192/224 ; output 4x4x1024 for 128 input
  base.trainable = False
  inputs = keras.Input((128,128,3))
  x = preprocess_input(inputs)        # works on symbolic tensors; or preprocess in the dataset map
  x = base(x, training=False)
  x = layers.Flatten()(x)                            # 4*4*1024 = 16,384
  x = layers.Dropout(0.2)(x)
  x = layers.Dense(512, activation="relu")(x)        # 8,389,120 params (as in notebook)
  x = layers.Dropout(0.2)(x)
  x = layers.Dense(64, activation="relu")(x)
  x = layers.Dropout(0.2)(x)
  outputs = layers.Dense(5, activation="softmax")(x)
  model = keras.Model(inputs, outputs)
  model.compile(keras.optimizers.Adam(1e-3), "categorical_crossentropy", metrics=["accuracy"])
  # NOTE: the faculty notebook used ImageDataGenerator(rescale=1/255) with MobileNet;
  # the correct preprocessing is mobilenet.preprocess_input ([-1,1]).

(c) FINE-TUNING (notebook: freeze first 70 layers, Adam 1e-4)
  base.trainable = True
  for layer in base.layers[:70]:
      layer.trainable = False
  model.compile(keras.optimizers.Adam(learning_rate=1e-4), "categorical_crossentropy", metrics=["accuracy"])
  model.fit(train_ds, validation_data=val_ds, epochs=10)
  print(sum(l.trainable for l in base.layers), "trainable layers in base")

(d) TL BETWEEN YOUR OWN MODELS: MNIST -> SVHN (faculty notebook S3 workout1)
  import h5py, cv2
  with h5py.File("SVHN_single_grey1.h5", "r") as h:
      X_train, y_train = h["X_train"][:], h["y_train"][:]     # 42000 x 32x32 gray
      X_test,  y_test  = h["X_test"][:],  h["y_test"][:]      # 18000
  X_train = np.array([cv2.resize(i, (28,28)) for i in X_train]).reshape(-1,28,28,1)/255.
  X_test  = np.array([cv2.resize(i, (28,28)) for i in X_test]).reshape(-1,28,28,1)/255.
  y_train = keras.utils.to_categorical(y_train, 10); y_test = keras.utils.to_categorical(y_test, 10)
  model = build_mnist_model()                       # SAME architecture as ANS 41(a)
  model.load_weights("my_digit_model.weights.h5")   # weights trained on MNIST
  # direct evaluation on SVHN is poor (notebook: ~22%), a domain shift
  for layer in model.layers:                        # freeze everything except Dense layers
      layer.trainable = "dense" in layer.name
  model.compile("adam", "categorical_crossentropy", metrics=["accuracy"])
  model.summary()                                   # non-trainable = 160 + 4,640 = 4,800
  model.fit(X_train, y_train, validation_split=0.2, epochs=10, batch_size=128)
  # Next step: unfreeze conv layers (notebook: layers[2:5]) + add Dropout(0.2), retrain at small lr

################################################################################
ANSWER 44 [MEDIUM]  SWAPPING THE BACKBONE (VGG16, ResNet50, EfficientNet, Inception)
################################################################################
Generic template - change only BACKBONE, PREPROCESS and IMG_SIZE:
  from tensorflow.keras import applications as A
  BACKBONES = {   # name: (constructor, preprocess, default size, output at default size)
    "MobileNetV2":    (A.MobileNetV2,    A.mobilenet_v2.preprocess_input, 224, "7x7x1280"),
    "VGG16":          (A.VGG16,          A.vgg16.preprocess_input,        224, "7x7x512"),
    "ResNet50":       (A.ResNet50,       A.resnet50.preprocess_input,     224, "7x7x2048"),
    "InceptionV3":    (A.InceptionV3,    A.inception_v3.preprocess_input, 299, "8x8x2048"),
    "EfficientNetB0": (A.EfficientNetB0, A.efficientnet.preprocess_input, 224, "7x7x1280"),
    "DenseNet121":    (A.DenseNet121,    A.densenet.preprocess_input,     224, "7x7x1024"),
  }
  name = "ResNet50"                                   # CHANGE
  ctor, prep, size, _ = BACKBONES[name]
  base = ctor(include_top=False, weights="imagenet", input_shape=(size, size, 3))
  base.trainable = False
  inp = keras.Input((size, size, 3))
  x = base(prep(inp), training=False)
  x = layers.GlobalAveragePooling2D()(x)
  x = layers.Dropout(0.3)(x)
  out = layers.Dense(NUM_CLASSES, activation="softmax")(x)
  model = keras.Model(inp, out)
| Backbone     | Params  | Preprocess range | Notes                                  |
|--------------|---------|------------------|----------------------------------------|
| VGG16        | 14.7M (no top) | caffe: BGR, mean-subtracted | Simple, heavy, good features |
| ResNet50     | 23.6M   | caffe            | Residual; strong default               |
| InceptionV3  | 21.8M   | [-1,1]           | Input 299                              |
| MobileNetV2  | 2.26M   | [-1,1]           | Fast, mobile (= base_model.keras)      |
| EfficientNetB0| 4.0M   | built-in (pass 0-255) | Best accuracy/size; preprocess is a no-op |
Exam point: preprocess_input MUST match the backbone family.

################################################################################
ANSWER 45 [MEDIUM]  OBJECT LOCALIZATION CODE (BOUNDING-BOX REGRESSION) - faculty notebook
################################################################################
DATA: Oxford-IIIT Pet; CSV without header: [path, height, width, xmin, ymin,
xmax, ymax, class, class_id]; train 3006 images, validation 680.
  import pandas as pd
  from PIL import Image
  from tensorflow.keras.applications.mobilenet import MobileNet, preprocess_input
  IMAGE_SIZE = 128
  def load_split(csv_path, img_folder="./images/"):
      d = pd.read_csv(csv_path, header=None)
      paths = [os.path.join(img_folder, p.split("/")[-1]) for p in d[0]]
      H, W = d[1], d[2]
      # box (x, y, w, h) scaled to the 128x128 network input
      y = np.stack([d[3] * IMAGE_SIZE / W,
                    d[4] * IMAGE_SIZE / H,
                    (d[5] - d[3]) * IMAGE_SIZE / W,
                    (d[6] - d[4]) * IMAGE_SIZE / H], axis=1).astype("float32")
      X = np.array([preprocess_input(np.array(Image.open(p).convert("RGB")
                    .resize((IMAGE_SIZE, IMAGE_SIZE)), dtype=np.float32)) for p in paths])
      return X, y
  X_train, y_train = load_split("train-2.csv")        # (3006,128,128,3), (3006,4)
  X_val, y_val     = load_split("validation-3.csv")   # (680,128,128,3), (680,4)

IoU METRIC (boxes as x, y, w, h) in pure TensorFlow (no py_function needed)
  def IoU(y_true, y_pred):
      x1 = tf.maximum(y_true[:,0], y_pred[:,0]); y1 = tf.maximum(y_true[:,1], y_pred[:,1])
      x2 = tf.minimum(y_true[:,0]+y_true[:,2], y_pred[:,0]+y_pred[:,2])
      y2 = tf.minimum(y_true[:,1]+y_true[:,3], y_pred[:,1]+y_pred[:,3])
      inter = tf.maximum(0.0, x2-x1) * tf.maximum(0.0, y2-y1)
      union = y_true[:,2]*y_true[:,3] + tf.abs(y_pred[:,2]*y_pred[:,3]) - inter
      return tf.reduce_mean(inter / (union + 1e-7))

MODEL (MobileNet + Conv2D(4) head, exactly as in the notebook)
  ALPHA = 1.0                                     # width multiplier 0.25/0.5/0.75/1.0
  def create_model(trainable=False):
      base = MobileNet(input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3), include_top=False, alpha=ALPHA)
      for layer in base.layers:
          layer.trainable = trainable
      x = layers.Conv2D(4, kernel_size=4, name="coords")(base.output)   # 4x4x1024 -> 1x1x4
      # kernel 3 for 96px input, 4 for 128, 5 for 160 (= final map size)
      out = layers.Reshape((4,))(x)               # (x, y, w, h)
      return keras.Model(base.input, out)
  model = create_model(False)                     # False = frozen base (fast)
  model.compile(loss="mean_squared_error", optimizer="adam", metrics=[IoU])
  es = keras.callbacks.EarlyStopping(monitor="val_IoU", mode="max", patience=5, min_delta=0.01)
  model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=10, batch_size=32, callbacks=[es])
  # (The notebook also tracked 'accuracy' and monitored it; accuracy is meaningless for
  # regression. IoU is the right metric. The notebook reached val IoU ~0.60 in 2 epochs.)

PREDICT + DRAW
  import cv2, matplotlib.pyplot as plt, matplotlib.patches as patches
  unscaled = cv2.cvtColor(cv2.imread("./images/Abyssinian_14.jpg"), cv2.COLOR_BGR2RGB)
  h, w, _ = unscaled.shape
  feat = preprocess_input(cv2.resize(unscaled, (IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32))
  bx, by, bw, bh = model.predict(feat[None])[0]
  x0, y0 = int(bx * w / IMAGE_SIZE), int(by * h / IMAGE_SIZE)
  x1, y1 = int((bx + bw) * w / IMAGE_SIZE), int((by + bh) * h / IMAGE_SIZE)
  fig, ax = plt.subplots(1); ax.imshow(unscaled)
  ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=2, edgecolor="r", facecolor="none"))
  plt.show()

CLASSIFICATION + LOCALIZATION (two heads, multi-task) variation:
  feat = layers.GlobalAveragePooling2D()(base.output)
  cls  = layers.Dense(NUM_CLASSES, activation="softmax", name="cls")(feat)
  box  = layers.Dense(4, activation="sigmoid", name="box")(feat)      # boxes normalized 0-1
  model = keras.Model(base.input, [cls, box])
  model.compile("adam", loss={"cls": "categorical_crossentropy", "box": "mse"},
                loss_weights={"cls": 1.0, "box": 5.0}, metrics={"cls": "accuracy"})
  model.fit(X, {"cls": y_cls, "box": y_box}, epochs=20, validation_split=0.2)

################################################################################
ANSWER 46 [MEDIUM]  YOLO CUSTOM OBJECT DETECTION WORKFLOW (Session 5 notebook)
################################################################################
FACULTY WORKFLOW (darknet YOLOv3 on Colab) - write these steps in a theory/practical answer
 1. Collect images of the custom classes (e.g. the "Imageye" Chrome extension),
    and put them in a folder "yolo_data_annot". Rename the files serially.
 2. Annotate with LabelImg in YOLO mode. This gives one .txt per image plus
    classes.txt. Each line: <class_id> <x_center> <y_center> <width> <height>,
    all normalized to 0-1 by image width/height.
      e.g. "0 0.512 0.430 0.250 0.380"
    (cf. VOC XML: xmin,ymin,xmax,ymax in pixels; COCO JSON: x,y,w,h in pixels)
 3. Colab with GPU: drive.mount('/content/drive'); create folder yolo_model/.
 4. !git clone https://github.com/AlexeyAB/darknet ; edit the Makefile:
    GPU=1, CUDNN=1, OPENCV=1 ; !make
 5. Rename classes.txt to classes.names. Run creating-files-data-and-name.py and
    creating-train-and-test-txt-files.py. These generate labelled_data.data,
    train.txt and test.txt.
 6. Download the pre-trained backbone weights darknet53.conv.74 into custom_weight/.
 7. Copy cfg/yolov3.cfg to yolov3_custom.cfg and edit:
    - [net] comment out the testing batch/subdivisions; training batch=64,
      subdivisions=16 (small data: 4/2)
    - max_batches = classes * 2000 (2 classes -> 4000; minimum 6000 is commonly advised)
    - steps = 80%, 90% of max_batches (e.g. 3200,3600)
    - in ALL THREE [yolo] layers: classes = N
    - in the [convolutional] layer just BEFORE each [yolo]: filters = (N + 5) * 3
      (2 classes -> 21 ; 80 COCO classes -> 255). The "3" = anchors per scale,
      "5" = x, y, w, h, objectness.
 8. Train (backups are saved in backup/):
    !darknet/darknet detector train yolo_data_annot/labelled_data.data \
         darknet/cfg/yolov3_custom.cfg custom_weight/darknet53.conv.74 -dont_show
 9. Test with OpenCV DNN (yolo_1.ipynb in the course):
    net = cv2.dnn.readNetFromDarknet("yolov3_custom.cfg", "yolov3_custom_final.weights")
    blob = cv2.dnn.blobFromImage(img, 1/255., (416,416), swapRB=True, crop=False)
    net.setInput(blob); outs = net.forward(net.getUnconnectedOutLayersNames())
    # each detection row: [cx, cy, w, h, objectness, class scores...] (normalized)
    # keep score > 0.5 -> cv2.dnn.NMSBoxes(boxes, scores, 0.5, 0.4) -> draw rectangles

SUPPLEMENTARY (not from the course notebooks): modern YOLOv8 with ultralytics, the
fastest way to train a custom detector in an exam lab.
  # !pip install ultralytics
  # dataset layout: data/images/{train,val}/*.jpg  data/labels/{train,val}/*.txt (YOLO format)
  # data.yaml:
  #   path: data
  #   train: images/train
  #   val: images/val
  #   names: {0: helmet, 1: no_helmet}
  from ultralytics import YOLO
  model = YOLO("yolov8n.pt")                      # pre-trained nano model (transfer learning)
  model.train(data="data.yaml", epochs=30, imgsz=640, batch=16)
  metrics = model.val()                           # prints precision, recall, mAP50, mAP50-95
  results = model.predict("test.jpg", conf=0.25, save=True)
  for b in results[0].boxes:
      print(b.cls, b.conf, b.xyxy)                 # class id, confidence, box corners

################################################################################
ANSWER 47 [HIGH]  U-NET DATA LOADING - PAIR, SCALE, SPLIT   (Model QP Q5 part 1)
################################################################################
DATASET FACTS (verified)
  Unet_Dataset/images/   150 RGB PNGs, 128x128: Rhino_AD_patch_1..80.png, Swing_AD_patch_1..70.png
  Unet_Dataset/MASKS_BW/ 150 PNGs, 128x128, saved as RGBA but pixel values are ONLY 0 or 255
  Name rule: Rhino_AD_patch_5.png  <->  Rhino_AD_patch_mask_5.png
  Some masks are completely black (no defect/object), so use smooth=1 in Dice/IoU.
  Foreground is the minority of pixels (class imbalance), so pixel accuracy is
  inflated. Report IoU/Dice.

PITFALLS THAT LOSE MARKS
  1. sorted(os.listdir()) gives "..._1, _10, _11, ..., _2" (lexicographic). If
     images and masks were sorted separately, any naming mismatch would pair the
     WRONG mask. Pair by NAME (mask_name_for) or use natural sort.
  2. Reading masks as RGB/RGBA: use channels=1 (or cv2.IMREAD_GRAYSCALE).
  3. Resizing masks with bilinear creates values between 0 and 255, so resize
     with NEAREST and threshold.
  4. Forgetting to scale: images /255 to [0,1]; masks /255 then >0.5 to {0,1}.
     The sigmoid output + BCE need {0,1} targets.
  5. Mask shape must be (N,128,128,1) to match the model output: use
     np.expand_dims(mask, -1) when loading with cv2.

LOADING CODE (from the tested script in ANS 48)
  def natural_key(path):
      name = os.path.basename(path)
      return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]
  def mask_name_for(img_name):                     # Rhino_AD_patch_5.png -> Rhino_AD_patch_mask_5.png
      return re.sub(r"_(\d+)\.png$", r"_mask_\1.png", img_name)
  ...
  X = np.array(images, dtype=np.float32) / 255.0                              # (150,128,128,3)
  Y = (np.array(masks, dtype=np.float32) / 255.0 > 0.5).astype(np.float32)    # (150,128,128,1)
  X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
  # Output when run: Images: (150, 128, 128, 3) Masks: (150, 128, 128, 1) Mask values: [0. 1.]
  #                  Train: (120, 128, 128, 3) Test: (30, 128, 128, 3)

OpenCV ALTERNATIVE (style used in many course notebooks)
  import cv2, glob
  img_paths = sorted(glob.glob("Unet_Dataset/images/*.png"), key=natural_key)
  images, masks = [], []
  for p in img_paths:
      m = os.path.join("Unet_Dataset/MASKS_BW", mask_name_for(os.path.basename(p)))
      img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
      msk = cv2.imread(m, cv2.IMREAD_GRAYSCALE)
      img = cv2.resize(img, (128,128)); msk = cv2.resize(msk, (128,128), interpolation=cv2.INTER_NEAREST)
      images.append(img); masks.append(msk)
  X = np.array(images, "float32")/255.
  Y = np.expand_dims((np.array(masks) > 127).astype("float32"), -1)

SANITY CHECK (show the examiner the pairing is right)
  import matplotlib.pyplot as plt
  i = 7
  plt.subplot(1,2,1); plt.imshow(X[i]); plt.subplot(1,2,2); plt.imshow(Y[i,:,:,0], cmap="gray"); plt.show()

################################################################################
ANSWER 48 [HIGH]  U-NET FROM SCRATCH - BINARY SEGMENTATION   (Model QP Q5, 20 marks)
################################################################################
Q: Build a U-Net on Unet_Dataset (images (150,128,128,3), binary masks
   (150,128,128,1)): scale, split, define the model, compile with an
   appropriate loss and metric, and train for at least 5 epochs.

LOGIC
 1. Load + pair + scale + split (ANS 47).
 2. U-Net adapted from the faculty simple_multi_unet_model.py:
    - same encoder 16-32-64-128-256, Conv3x3 relu he_normal 'same', Dropout,
      MaxPool, Conv2DTranspose(2x2, s2) + concatenate skip.
    - CHANGED for this QP: IMG_CHANNELS = 3 (RGB), 128x128 input, and the output
      is Conv2D(1, 1x1, SIGMOID) (binary) instead of n_classes softmax.
 3. Loss: BCE + Dice (handles foreground/background imbalance). Plain
    "binary_crossentropy" is also acceptable.
 4. Metrics: Dice coefficient + IoU (BinaryIoU with threshold 0.5); also
    accuracy, flagged as misleading.
 5. Train with ModelCheckpoint/EarlyStopping (validation_split=0.1).
 6. Evaluate on test, threshold the predictions at 0.5, and visualize image /
    true / predicted.
 Total params: 1,941,105 (verified with model.summary()).

CODE (tested)
# ===================== Q5: U-NET FROM SCRATCH (binary segmentation) =====================
import os, re, glob, numpy as np, tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split

tf.random.set_seed(42); np.random.seed(42)

DATA_DIR  = "Unet_Dataset"                    # CHANGE: dataset path
IMG_DIR   = os.path.join(DATA_DIR, "images")
MASK_DIR  = os.path.join(DATA_DIR, "MASKS_BW")
IMG_H, IMG_W, IMG_C = 128, 128, 3
EPOCHS    = int(os.environ.get("EPOCHS", 25)) # QP: at least 5
BATCH     = 8

# ---------- 1. Load images and their matching masks ----------
# image: Rhino_AD_patch_5.png  <->  mask: Rhino_AD_patch_mask_5.png
def natural_key(path):                        # sort Rhino_..._2 before Rhino_..._10
    name = os.path.basename(path)
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]

def mask_name_for(img_name):
    return re.sub(r"_(\d+)\.png$", r"_mask_\1.png", img_name)

def load_rgb(path):
    img = tf.io.decode_png(tf.io.read_file(path), channels=3)
    return tf.image.resize(img, (IMG_H, IMG_W)).numpy()                 # float32 0-255

def load_mask(path):
    m = tf.io.decode_png(tf.io.read_file(path), channels=1)             # 0 or 255
    return tf.image.resize(m, (IMG_H, IMG_W), method="nearest").numpy() # nearest keeps it binary

image_paths = sorted(glob.glob(os.path.join(IMG_DIR, "*.png")), key=natural_key)
images, masks = [], []
for p in image_paths:
    mp = os.path.join(MASK_DIR, mask_name_for(os.path.basename(p)))
    if not os.path.exists(mp):
        print("No mask for", p); continue
    images.append(load_rgb(p)); masks.append(load_mask(mp))

# ---------- 2. Scale ----------
X = np.array(images, dtype=np.float32) / 255.0                 # (150,128,128,3) in [0,1]
Y = (np.array(masks, dtype=np.float32) / 255.0 > 0.5).astype(np.float32)   # (150,128,128,1) in {0,1}
print("Images:", X.shape, "Masks:", Y.shape, "Mask values:", np.unique(Y))
print("Foreground pixel ratio: %.3f" % Y.mean())

# ---------- 3. Split ----------
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
print("Train:", X_train.shape, "Test:", X_test.shape)

# ---------- 4. Metrics / loss ----------
def dice_coef(y_true, y_pred, smooth=1.0):
    y_true = tf.reshape(tf.cast(y_true, tf.float32), [-1])
    y_pred = tf.reshape(tf.cast(y_pred, tf.float32), [-1])
    inter = tf.reduce_sum(y_true * y_pred)
    return (2.0 * inter + smooth) / (tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + smooth)

def bce_dice_loss(y_true, y_pred):
    bce = tf.reduce_mean(keras.losses.binary_crossentropy(y_true, y_pred))
    return bce + (1.0 - dice_coef(y_true, y_pred))

# ---------- 5. U-Net model ----------
def conv_block(x, filters, drop):
    x = layers.Conv2D(filters, 3, activation="relu", kernel_initializer="he_normal", padding="same")(x)
    x = layers.Dropout(drop)(x)
    x = layers.Conv2D(filters, 3, activation="relu", kernel_initializer="he_normal", padding="same")(x)
    return x

def build_unet(input_shape=(IMG_H, IMG_W, IMG_C), base=16):
    inputs = keras.Input(input_shape)
    # Encoder (contracting path): conv block -> skip, then maxpool
    c1 = conv_block(inputs, base,     0.1); p1 = layers.MaxPooling2D(2)(c1)   # 128 -> 64
    c2 = conv_block(p1,     base * 2, 0.1); p2 = layers.MaxPooling2D(2)(c2)   # 64  -> 32
    c3 = conv_block(p2,     base * 4, 0.2); p3 = layers.MaxPooling2D(2)(c3)   # 32  -> 16
    c4 = conv_block(p3,     base * 8, 0.2); p4 = layers.MaxPooling2D(2)(c4)   # 16  -> 8
    # Bottleneck
    c5 = conv_block(p4, base * 16, 0.3)                                       # 8x8x256
    # Decoder (expanding path): up-conv -> concat skip -> conv block
    u6 = layers.Conv2DTranspose(base * 8, 2, strides=2, padding="same")(c5)
    c6 = conv_block(layers.concatenate([u6, c4]), base * 8, 0.2)              # 16
    u7 = layers.Conv2DTranspose(base * 4, 2, strides=2, padding="same")(c6)
    c7 = conv_block(layers.concatenate([u7, c3]), base * 4, 0.2)              # 32
    u8 = layers.Conv2DTranspose(base * 2, 2, strides=2, padding="same")(c7)
    c8 = conv_block(layers.concatenate([u8, c2]), base * 2, 0.1)              # 64
    u9 = layers.Conv2DTranspose(base, 2, strides=2, padding="same")(c8)
    c9 = conv_block(layers.concatenate([u9, c1]), base, 0.1)                  # 128
    outputs = layers.Conv2D(1, 1, activation="sigmoid")(c9)                   # binary mask
    return keras.Model(inputs, outputs, name="unet")

model = build_unet()
model.summary()

# ---------- 6. Compile ----------
model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
              loss=bce_dice_loss,                              # or "binary_crossentropy"
              metrics=["accuracy", dice_coef,
                       keras.metrics.BinaryIoU(target_class_ids=[1], threshold=0.5, name="iou")])

# ---------- 7. Train ----------
callbacks = [keras.callbacks.ModelCheckpoint("best_unet.weights.h5", monitor="val_loss",
                                             save_best_only=True, save_weights_only=True),
             keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)]
history = model.fit(X_train, Y_train, validation_split=0.1, batch_size=BATCH,
                    epochs=EPOCHS, callbacks=callbacks)

# ---------- 8. Evaluate + visualize ----------
results = model.evaluate(X_test, Y_test, verbose=0, return_dict=True)
for name, val in results.items():
    print(f"Test {name}: {val:.4f}")

pred = (model.predict(X_test) > 0.5).astype(np.uint8)          # threshold probabilities -> {0,1}
import matplotlib
matplotlib.use("Agg")                                          # remove in Jupyter/Colab
import matplotlib.pyplot as plt
n = 3
plt.figure(figsize=(9, 3 * n))
for i in range(n):
    plt.subplot(n, 3, 3 * i + 1); plt.imshow(X_test[i]);                 plt.title("Image");     plt.axis("off")
    plt.subplot(n, 3, 3 * i + 2); plt.imshow(Y_test[i, :, :, 0], cmap="gray"); plt.title("True mask"); plt.axis("off")
    plt.subplot(n, 3, 3 * i + 3); plt.imshow(pred[i, :, :, 0], cmap="gray");   plt.title("Predicted"); plt.axis("off")
plt.tight_layout(); plt.savefig("q5_predictions.png")          # in a notebook use plt.show()

EXPECTED OUTPUT (format)
  Images: (150, 128, 128, 3) Masks: (150, 128, 128, 1) Mask values: [0. 1.]
  Foreground pixel ratio: 0.xxx
  Train: (120, 128, 128, 3) Test: (30, 128, 128, 3)
  Model: "unet" ... Total params: 1,941,105
  Epoch 1/25 ... accuracy ... dice_coef ... iou ... loss ... val_...
  Test accuracy / dice_coef / iou / loss: 0.xxxx
  (One CPU test run of 40 epochs: test accuracy 0.966, Dice 0.892, IoU 0.829.
  With only 3 epochs IoU stayed ~0, so the model needs about 15+ epochs to start
  segmenting. The QP minimum of 5 epochs is for marks, not accuracy.)

CHANGE GUIDE
| Situation                         | Change                                                   |
|-----------------------------------|----------------------------------------------------------|
| Only BCE asked / simpler          | loss="binary_crossentropy"                               |
| Image size 256                    | IMG_H = IMG_W = 256 (must be divisible by 16 for 4 pools) |
| Grayscale input                   | IMG_C = 1, decode_png(channels=1)                        |
| Fewer params / faster             | base=8 in build_unet (about 4x fewer params)             |
| Add BatchNorm                     | Conv2D(..., use_bias=False) -> BatchNormalization() -> Activation("relu") |
| Use generators with augmentation  | ANS 50(d) (same transform for image AND mask!)           |
| Multi-class masks                 | ANS 50(a)                                                |

COMMON MISTAKES
 - softmax with 1 output channel gives a constant 1.0 output. Binary needs sigmoid.
 - Masks left as 0/255: BCE expects 0/1, and the loss explodes.
 - Odd image size (e.g. 100): concatenate shape mismatch (100->50->25->12, and
   up gives 24 != 25). Resize to a multiple of 16.
 - Forgetting custom_objects when reloading:
     keras.models.load_model("unet.keras", custom_objects={"dice_coef": dice_coef, "bce_dice_loss": bce_dice_loss})
 - Evaluating with accuracy only. Always report IoU/Dice for segmentation.

################################################################################
ANSWER 49 [HIGH]  U-NET WITH segmentation_models LIBRARY   (Model QP Q5 alternative)
################################################################################
NOTE: segmentation_models (qubvel) works only with tf.keras of TF <= 2.15
(Keras 2). It does NOT work with Keras 3 (TF >= 2.16), which is why the QP
warns about it. This code was not executed here (the test environment has TF 2.18);
it follows the library's documented API.
  # Colab / fresh env:
  # !pip install "tensorflow==2.15.*" segmentation-models     (then restart runtime)
  import os
  os.environ["SM_FRAMEWORK"] = "tf.keras"        # MUST be set BEFORE importing sm
  import numpy as np, tensorflow as tf
  import segmentation_models as sm
  sm.set_framework("tf.keras")

  BACKBONE = "resnet34"                           # CHANGE: "vgg16", "efficientnetb0", "mobilenetv2", "resnet18"
  preprocess = sm.get_preprocessing(BACKBONE)

  # X_train, X_test, Y_train, Y_test from ANS 47, BUT the backbone expects its own
  # preprocessing on 0-255 images, so use X*255 or re-load without /255:
  X_train_p = preprocess(X_train * 255.0)
  X_test_p  = preprocess(X_test * 255.0)

  model = sm.Unet(BACKBONE, encoder_weights="imagenet", classes=1,
                  activation="sigmoid", input_shape=(128, 128, 3),
                  encoder_freeze=False)            # True = freeze the pretrained encoder (TL)
  model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                loss=sm.losses.bce_jaccard_loss,   # or sm.losses.DiceLoss() + sm.losses.BinaryFocalLoss()
                metrics=[sm.metrics.iou_score, sm.metrics.f1_score])   # f1_score = Dice
  model.summary()
  history = model.fit(X_train_p, Y_train, batch_size=8, epochs=20,
                      validation_split=0.1,
                      callbacks=[tf.keras.callbacks.ModelCheckpoint("sm_unet_best.h5",
                                 monitor="val_iou_score", mode="max", save_best_only=True)])
  print(model.evaluate(X_test_p, Y_test))          # [loss, iou_score, f1-score]
  pred = (model.predict(X_test_p) > 0.5).astype(np.uint8)
  # reload: tf.keras.models.load_model("sm_unet_best.h5", custom_objects={
  #   "binary_crossentropy_plus_jaccard_loss": sm.losses.bce_jaccard_loss,
  #   "iou_score": sm.metrics.iou_score, "f1-score": sm.metrics.f1_score})

OTHER ARCHITECTURES IN THE SAME LIBRARY: sm.FPN, sm.Linknet, sm.PSPNet (PSPNet
needs input divisible by 48).
MULTI-CLASS: classes=n, activation="softmax", loss=sm.losses.categorical_focal_jaccard_loss,
one-hot masks.

FROM SCRATCH vs segmentation_models
| Aspect        | From scratch (ANS 48)        | segmentation_models            |
|---------------|------------------------------|--------------------------------|
| Encoder       | Random init                  | ImageNet pre-trained (TL)      |
| Code          | ~40 lines, shows understanding | ~5 lines                      |
| Version       | Any TF/Keras                 | TF <= 2.15 only                |
| Data needed   | More                         | Less (pretrained)              |
| Exam marks    | Safer (approach visible)     | OK if allowed (QP allows)      |

################################################################################
ANSWER 50 [MEDIUM]  U-NET VARIATIONS
################################################################################
(a) MULTI-CLASS U-NET (faculty simple_multi_unet_model.py style)
  N_CLASSES = 4
  # masks contain integer class ids 0..N-1 (e.g. after LabelEncoder on pixel values)
  Y_cat = keras.utils.to_categorical(Y_int, num_classes=N_CLASSES)   # (N,H,W,N_CLASSES)
  # in build_unet: last layer -> layers.Conv2D(N_CLASSES, 1, activation="softmax")
  model.compile("adam", loss="categorical_crossentropy",
                metrics=["accuracy", jacard_coef])        # or sparse_categorical_crossentropy with Y_int
  pred_classes = np.argmax(model.predict(X_test), axis=-1)  # (N,H,W)
  miou = keras.metrics.MeanIoU(num_classes=N_CLASSES)
  miou.update_state(np.argmax(Y_test_cat, -1), pred_classes); print("Mean IoU:", miou.result().numpy())
  # class imbalance: sklearn compute_class_weight -> weighted CE / focal loss

(b) DIFFERENT SIZE / GRAYSCALE: build_unet(input_shape=(256,256,1)); load with
    channels=1. The size must be divisible by 2^(number of pools) = 16.

(c) SHALLOWER U-NET (3 levels, faster, for small images or CPU)
  def small_unet(shape=(128,128,3)):
      i = keras.Input(shape)
      c1 = conv_block(i, 16, 0.1);  p1 = layers.MaxPooling2D()(c1)
      c2 = conv_block(p1, 32, 0.1); p2 = layers.MaxPooling2D()(c2)
      b  = conv_block(p2, 64, 0.2)
      u2 = layers.Conv2DTranspose(32, 2, strides=2, padding="same")(b)
      c3 = conv_block(layers.concatenate([u2, c2]), 32, 0.1)
      u1 = layers.Conv2DTranspose(16, 2, strides=2, padding="same")(c3)
      c4 = conv_block(layers.concatenate([u1, c1]), 16, 0.1)
      return keras.Model(i, layers.Conv2D(1, 1, activation="sigmoid")(c4))

(d) AUGMENTATION FOR SEGMENTATION (same random transform on image AND mask)
  def augment(img, mask):
      if tf.random.uniform(()) > 0.5:
          img, mask = tf.image.flip_left_right(img), tf.image.flip_left_right(mask)
      if tf.random.uniform(()) > 0.5:
          img, mask = tf.image.flip_up_down(img), tf.image.flip_up_down(mask)
      k = tf.random.uniform((), 0, 4, dtype=tf.int32)
      img, mask = tf.image.rot90(img, k), tf.image.rot90(mask, k)
      img = tf.image.random_brightness(img, 0.1)            # photometric: image only
      return tf.clip_by_value(img, 0.0, 1.0), mask
  train_ds = (tf.data.Dataset.from_tensor_slices((X_train, Y_train))
              .shuffle(200).map(augment).batch(8).prefetch(tf.data.AUTOTUNE))
  model.fit(train_ds, validation_data=(X_test, Y_test), epochs=40)
  # ImageDataGenerator alternative: two generators with the SAME seed for image and mask.

(e) UPSAMPLING2D INSTEAD OF TRANSPOSED CONV (fewer params, no checkerboard)
  u = layers.UpSampling2D(2, interpolation="bilinear")(c5); u = layers.Conv2D(128, 2, padding="same")(u)

(f) ATTENTION / RESIDUAL BLOCKS: add a shortcut inside conv_block:
  s = layers.Conv2D(f, 1, padding="same")(x); x = conv_block(x, f, d); x = layers.Add()([x, s])

################################################################################
ANSWER 51 [MEDIUM]  EVALUATE & VISUALIZE SEGMENTATION
################################################################################
  probs = model.predict(X_test)                    # (N,128,128,1) probabilities
  pred  = (probs > 0.5).astype(np.uint8)           # threshold -> binary mask
  # per-image IoU / Dice with NumPy
  def np_iou(t, p):
      inter = np.logical_and(t, p).sum(); union = np.logical_or(t, p).sum()
      return 1.0 if union == 0 else inter / union    # both empty = perfect
  def np_dice(t, p):
      s = t.sum() + p.sum()
      return 1.0 if s == 0 else 2 * np.logical_and(t, p).sum() / s
  ious  = [np_iou(Y_test[i] > 0.5, pred[i] > 0) for i in range(len(pred))]
  dices = [np_dice(Y_test[i] > 0.5, pred[i] > 0) for i in range(len(pred))]
  print(f"Mean IoU {np.mean(ious):.3f} | Mean Dice {np.mean(dices):.3f}")
  # dataset-level (pixel-pooled) IoU
  m = keras.metrics.BinaryIoU(target_class_ids=[1], threshold=0.5); m.update_state(Y_test, probs)
  print("Pooled foreground IoU:", m.result().numpy())
  # visualize: image | true | predicted | overlay
  i = int(np.argmin(ious))                         # worst case is informative to discuss
  plt.figure(figsize=(12,3))
  for k, (im, t) in enumerate([(X_test[i], "Image"), (Y_test[i,:,:,0], "True"),
                               (pred[i,:,:,0], "Pred")]):
      plt.subplot(1,4,k+1); plt.imshow(im, cmap="gray"); plt.title(t); plt.axis("off")
  overlay = X_test[i].copy(); overlay[pred[i,:,:,0] == 1] = [1, 0, 0]   # red = prediction
  plt.subplot(1,4,4); plt.imshow(overlay); plt.title("Overlay"); plt.axis("off"); plt.show()
  # training curves
  plt.plot(history.history["dice_coef"], label="train dice")
  plt.plot(history.history["val_dice_coef"], label="val dice"); plt.legend(); plt.show()
THRESHOLD TUNING: try 0.3-0.7 on the validation set and pick the best IoU.
PREDICT ON A NEW IMAGE:
  img = tf.image.resize(tf.io.decode_png(tf.io.read_file("new.png"), channels=3), (128,128)).numpy()/255.
  mask = (model.predict(img[None])[0, :, :, 0] > 0.5).astype(np.uint8) * 255
  cv2.imwrite("new_mask.png", mask)

================================================================================
PART 7 - OTHER PRACTICAL VARIATIONS (if the actual paper differs)
================================================================================
A. DIFFERENT DATASET / CLASS COUNT (e.g. 5 flowers, 10 animals)
   - Use ANS 36/38/42 unchanged: NUM_CLASSES comes from the folders. Change
     DATA_DIR and IMG_SIZE only.
   - Only a train folder given? Use validation_split=0.2 for val, and optionally
     split again for test.
   - Data as CSV of paths + labels: pandas + ImageDataGenerator.flow_from_dataframe(
     df, x_col="path", y_col="label", target_size=(128,128), class_mode="categorical").

B. "PARAMETERS <= N" WITH A DIFFERENT N (e.g. 50K, 10K, 5K)
   GAP-head budget = sum over convs of (9*C_in+1)*C_out, plus (C_last+1)*classes:
     5K : Conv(16,s2) -> Conv(24,s2) -> GAP -> Dense(3): 448 + 3,480 + 75 = 4,003
     10K: Conv(16,s2) -> Conv(32,s2) -> Conv(32,s2) -> GAP -> Dense(3): 448+4,640+9,248+99 = 14,435 (too many!)
          -> Conv(16,s2) -> Conv(32,s2) -> GAP -> Dense(3): 448+4,640+99 = 5,187
     50K: Conv(32) -> Conv(64) -> Conv(64) -> GAP -> Dense: 896+18,496+36,928+195 = 56,515 (too many)
          -> Conv(32) -> Conv(48) -> Conv(64) -> GAP -> Dense: 896+13,872+27,712+195 = 42,675
   ALWAYS add: assert model.count_params() <= N

C. "USE SPECIFIC OPTIMIZER / LOSS / ACTIVATION"
   RMSprop: keras.optimizers.RMSprop(1e-3) ; Adagrad ; SGD(nesterov=True)
   LeakyReLU: layers.Conv2D(32,3)(x); layers.LeakyReLU(negative_slope=0.1)(x)   (Keras 3 arg name)
   Label smoothing: keras.losses.CategoricalCrossentropy(label_smoothing=0.1)

D. "FINE-TUNE THE LAST k LAYERS OF base_model.keras"
   cust_model.trainable = True
   for l in cust_model.layers[:-k]: l.trainable = False
   re-compile with Adam(1e-5) -> fit. Print sum(l.trainable for l in cust_model.layers).

E. "EXTRACT FEATURES + CLASSICAL ML (SVM/LogReg) ON TOP OF CNN"
   feat_model = keras.Sequential([cust_model, layers.GlobalAveragePooling2D()])
   F_tr = feat_model.predict(train_ds_no_shuffle); y_tr = labels...   # (N,1280)
   from sklearn.svm import SVC; clf = SVC(kernel="rbf").fit(F_tr, y_tr); clf.score(F_te, y_te)

F. CLASSICAL CV PRACTICAL (Session 1): edges/SIFT/HOG on an image. See ANS 4 and
   ANS 5 code. Also: histogram equalization cv2.equalizeHist(gray); thresholding
   cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU);
   contours cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

G. OBJECT DETECTION / LOCALIZATION PRACTICAL: ANS 45 (bbox regression with IoU)
   or ANS 46 (YOLO). For pre-trained detection without training:
     from ultralytics import YOLO; YOLO("yolov8n.pt").predict("street.jpg", save=True)

================================================================================
PART 8 - COMMON ERRORS & FIXES, FINAL CHECKLIST
================================================================================
| Error message / symptom                                        | Fix                                              |
|----------------------------------------------------------------|--------------------------------------------------|
| ValueError: The filepath provided must end in `.keras`         | model.save("x.keras") / ModelCheckpoint("x.keras") |
| ... must end in `.weights.h5` (save_weights_only=True)         | Use "best.weights.h5"                            |
| AttributeError: 'Model' has no attribute 'fit_generator'       | Use model.fit(generator, ...)                    |
| TypeError: Adam got an unexpected keyword argument 'lr'        | learning_rate=1e-3                               |
| Shapes (None, 3) and (None, 1) are incompatible                | label_mode="categorical" with Dense(3) softmax, OR int labels + sparse CE |
| Input 0 incompatible: expected shape (None,224,224,3), found (None,128,128,3) | image_size must match the base model     |
| Concatenate: shapes [(None,24,24,..),(None,25,25,..)]          | U-Net input divisible by 16                      |
| Unknown loss/metric when loading model                         | load_model(path, custom_objects={...}) or compile=False |
| segmentation_models import error / 'keras.engine' not found    | TF <= 2.15 + SM_FRAMEWORK="tf.keras" before import |
| Accuracy stuck at 1/#classes (0.33)                            | Scale pixels, check lr (SGD needs momentum or higher lr), check labels |
| Val accuracy stuck while train improves, with BatchNorm        | BatchNormalization(momentum=0.9), more epochs, smaller lr |
| Test much worse than val                                       | Same preprocessing for test; crop_to_aspect_ratio=True (food data) |
| OOM (out of memory)                                            | Smaller batch_size / image size                  |
| Colors look wrong in plt.imshow                                | cv2 is BGR: cv2.cvtColor(img, cv2.COLOR_BGR2RGB) |
| HOG: unexpected keyword 'multichannel'                         | Use channel_axis=-1 (or pass a gray image)       |

FINAL EXAM CHECKLIST (code questions)
 [ ] Imports + random seed set
 [ ] Data loaded; print class names, shapes, counts
 [ ] Preprocessing appropriate (/255, or preprocess_input for TL; masks binarized)
 [ ] Train/val split (same seed) + separate test evaluation
 [ ] model.summary() printed; constraint verified with assert (params/layers)
 [ ] Loss matches labels/output (softmax+categorical, sigmoid+binary)
 [ ] Optimizer as demanded by the question (SGD for Q2!)
 [ ] Callbacks: ModelCheckpoint(save_best_only) with a correct file extension
 [ ] Load the best weights, then evaluate on test; report metric(s)
 [ ] Plot curves / predictions; 2-3 lines of observations (overfitting? improvement?)
 [ ] Comments explaining every step (marks are for the APPROACH)

THEORY ANSWER CHECKLIST
 [ ] Definition in the first 2 lines
 [ ] A labelled diagram (shapes/arrows)
 [ ] Key formula(s) / numbers
 [ ] Comparison table where 2+ things are compared
 [ ] Advantages + limitations
 [ ] 1-line conclusion

================================================================================
                               END OF ANSWER BANK
================================================================================

```