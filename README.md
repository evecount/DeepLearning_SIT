# Comprehensive Deep Learning Walkthrough: Skin Cancer MNIST Classification (HAM10000)

Welcome! If you are a learner who prefers highly structured, descriptive blocks of text over video lectures, this guide is designed specifically for you. It breaks down every concept, mathematical intuition, preprocessing decision, and neural network layer involved in the HAM10000 pipeline.

---

## 1. The Core Objective & Dataset Architecture

The **HAM10000** ("Human Against Machine") dataset is a collection of **10,015 dermatoscopic images** designed for skin lesion classification. The primary objective is to build a machine learning pipeline that can automatically identify **seven distinct types of skin lesions**:

| dx Code | Lesion Type (Clinical Name) | Category | Danger Level |
|---------|-----------------------------|----------|--------------|
| **mel** | Melanoma                    | Malignant| **High** (Life-threatening) |
| **bcc** | Basal Cell Carcinoma        | Malignant| **Medium** (Locally invasive) |
| **akiec**| Actinic Keratosis / Bowen's  | Pre-cancer| **Low-Medium** |
| **nv**  | Melanocytic Nevi (Common Mole)| Benign   | **None** (Standard moles) |
| **bkl** | Benign Keratosis-like Lesion| Benign   | **None** |
| **df**  | Dermatofibroma              | Benign   | **None** |
| **vasc**| Vascular Lesions            | Benign   | **None** |

### **The Target Variable (`dx`)**
The target variable is categorical with 7 classes. Because neural networks require numeric inputs, we perform **Label Encoding** to transform these strings into integer indices (`0` through `6`), and subsequently **One-Hot Encoding** (converting integers into standard one-hot vectors, e.g., `vasc` $\rightarrow [0, 0, 0, 0, 0, 0, 1]$) for softmax evaluation.

---

## 2. Preprocessing & Data Cleaning Intuitions

Raw clinical data is rarely clean. We perform several key cleaning operations to prepare the patient metadata:

### **A. Imputing Missing Values**
1. **Age (`age`)**: The patient's age contains a small number of null values. We replace these missing values with the **median age** of the population rather than the mean. The median is robust to extreme outliers (e.g., highly concentrated elderly patient populations or infants).
2. **Sex (`sex`) and Localization (`localization`)**: Any records listed as `"unknown"` are replaced with the **mode** (the most frequently occurring category) of that column. This prevents the loss of valuable image rows while keeping the distribution representative.

### **B. Handling High Cardinality & Categorical Variables**
* **Age Binning**: Patient age ranges from 0 to 100. Rather than treating it as a continuous variable where minor deviations (e.g., 42 vs. 43) create noise, we group age into discrete bins (`0-20`, `21-40`, etc.) and then one-hot encode them.
* **Localization Grouping**: The `localization` column represents where the lesion is located (e.g., face, back, chest, scalp, etc.). Some locations have extremely few samples. To prevent high cardinality (too many one-hot columns causing model sparsity), we keep the **top 6 most frequent locations** and group all others into a single `"other"` category.

---

## 3. DNN vs. CNN: Choosing the Right Tool for the Job

In the assignment, we build two fundamentally different architectures:

```mermaid
graph TD
    A[Patient Metadata: Age, Sex, Loc] -->|Tabular Vectors| B[Deep Neural Network - DNN]
    B -->|Dense Layers + Dropout| C[Class Classification]
    
    D[Dermatoscopic Image: 64x64x3] -->|Raw Pixel Grid| E[Convolutional Neural Network - CNN]
    E -->|Conv2D + MaxPooling| F[Flattened Feature Vector]
    F -->|Dense Head| C
```

### **Why a DNN for Metadata?**
A standard **Deep Neural Network (DNN)** is composed of fully-connected (**Dense**) layers. It is ideal for structured tabular datasets. 
* Inputs are simple vectors of features (e.g., patient sex, age bracket, and body site).
* Each node in a Dense layer connects to every input, calculating linear combinations ($W \cdot x + b$) followed by a non-linear activation (like ReLU).

### **Why a DNN fails on Raw Images (And why we need CNNs)**
If we flattened a $64 \times 64 \times 3$ color image into a single 1D vector ($12,288$ features) and fed it to a DNN:
1. **Loss of Spatial Structure**: Moles have borders, textures, and local color patterns. A DNN flattens the image, destroying the 2D relationships between adjacent pixels.
2. **Explosion of Parameters**: A Dense layer with 1,024 units connected to a flattened 12,288-pixel input would require over **12.5 million weight connections** for the first layer alone, resulting in massive overfitting.

---

## 4. CNN Architectural Mechanics

A **Convolutional Neural Network (CNN)** preserves spatial structures and extracts features hierarchically using three specialized layers:

### **A. Convolutional Layers (`Conv2D`)**
Instead of connecting every pixel to every neuron, a convolutional layer uses small sliding windows called **kernels** (typically $3 \times 3$ pixels).
* As the kernel slides across the image, it performs element-wise multiplications and sums them, creating a **Feature Map**.
* **Hierarchical Learning**: The first CNN layer detects basic shapes (edges, lines, colors). The second layer combines these into textures (lesion boundaries, color shading). The third layer extracts complex visual signatures (globules, network patterns).
* **Non-Linearity (ReLU)**: After each convolution, we apply the **Rectified Linear Unit ($f(x) = \max(0, x)$)** activation function. This introduces non-linearity, allowing the model to learn complex patterns instead of simple linear equations.

### **B. Max Pooling (`MaxPooling2D`)**
Max pooling slides a small window (typically $2 \times 2$ pixels) across the Feature Map and outputs only the **maximum value** in that window.
* **Spatial Invariance**: If a critical feature (like a dark pigment) shifts slightly to the left or right, Max Pooling still extracts it.
* **Dimensionality Reduction**: A $2\times2$ pool reduces the width and height of the feature map by **50%**, shrinking the computational footprint and preventing overfitting.

### **C. Dropout (`Dropout`)**
During training, a neural network can become overly dependent on specific nodes, causing it to "memorize" the training images (overfitting).
* **How it works**: Dropout randomly deactivates a specified percentage of neurons (e.g., 30% or 50%) during each forward and backward pass.
* **The Magic**: Because nodes cannot rely on their neighbors being active, the network is forced to learn redundant, highly robust, and generalized pathways.

---

## 5. Hyperparameter Exploration: Tuning the Regularization

For **Task 6 (Improving the CNN)**, we explored **Option C: Dropout Tuning**.

* **Baseline CNN (Dropout = 0.3)**: 30% of neurons in the dense layers were dropped during training.
* **Improved CNN (Dropout = 0.5)**: Increased to 50% dropout in the dense layers.

### **Theoretical Rationale & Expectation**
By increasing dropout to 0.5:
1. We introduce stronger regularization. 
2. The network is forced to rely even less on specific paths, resulting in a **narrower gap between training accuracy and validation accuracy**.
3. It directly combats overfitting, allowing the model to perform better on completely unseen test data (higher generalizability).

---

## 6. How Model Performance is Scored

To evaluate if our networks are actually learning, we look at:
1. **Categorical Crossentropy Loss**: Measures the difference between the model's predicted probabilities and the actual one-hot labels. Lower is better.
2. **Precision**: Out of all lesions predicted as Melanoma, how many were *actually* Melanoma? (Reduces false positives).
3. **Recall (Sensitivity)**: Out of all *actual* Melanoma cases, how many did the model successfully find? (Extremely critical in medicine: we want 100% recall so we never miss a life-threatening cancer!).
4. **F1-Score**: The harmonic mean of Precision and Recall, representing the overall balanced capability of the model on class-imbalanced data.


---

## 📬 Contact & Questions
If you have any questions, insights, or want to collaborate on deep learning, feel free to reach out:
* **Email**: [2504137@sit.singaporetech.edu.sg](mailto:2504137@sit.singaporetech.edu.sg)

---

## 🏆 Credits & Collaboration
* **Lead Researcher & Developer**: **Gwendalynn Lim Wan Ting** (SIT Student, Honours Applied Computing)
* **AI Collaborative Partner**: **Antigravity** (Google DeepMind Team)

*Let's build, understand, and connect!* 🎓✨
