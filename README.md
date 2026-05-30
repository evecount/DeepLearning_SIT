# 🧠 DeepLearning_SIT: Deep Learning & Quantitative Finance Portfolio

Welcome to Gwendalynn Lim's educational deep learning and time-series forecasting repository! This space serves as a comprehensive, master-level academic portfolio developed during the **Honours Applied Computing** degree at the Singapore Institute of Technology (SIT), assisted by **Antigravity**.

This repository is designed around a core learning philosophy: **Understanding, synthesizing, and connecting concepts rather than simple rote memorization.** It acts as a premium, highly descriptive textbook and codebase for fellow students, developers, and researchers to explore advanced neural architectures and quantitative models.

---

## 📂 Repository Structure

The portfolio is organized into two primary educational modules:

```mermaid
graph TD
    Root[DeepLearning_SIT Root] --> Module1[01. Skin Cancer Classification]
    Root --> Module2[02. Bitcoin Forecasting]
    
    Module1 -->|Code| M1_NB[Jupyter Pipeline]
    Module1 -->|Guide| M1_TXT[Clinical Preprocessing & CNN Textbook]
    
    Module2 -->|Code| M2_NB[Jupyter Pipeline]
    Module2 -->|Guide| M2_TXT[Quantitative Time Series Textbook]
```

### **1. [01-skin-cancer-classification](./01-skin-cancer-classification/)**
* **Task**: Automated diagnosis of 7 distinct skin lesions from the **HAM10000** dermatoscopic image dataset (10,015 images).
* **Key Topics**: Clinical data preprocessing (median/mode imputation), tabular **Deep Neural Networks (DNN)**, **Convolutional Neural Networks (CNN)**, convolutional filters, spatial max pooling, and advanced regularization (Dropout tuning) to combat overfitting.
* **Master Guide**: [Read the Skin Cancer Preprocessing & CNN Walkthrough](./01-skin-cancer-classification/README.md)

### **2. [02-bitcoin-time-series-forecasting](./02-bitcoin-time-series-forecasting/)**
* **Task**: Time-series smoothing and return forecasting on high-volatility cryptocurrency assets (Bitcoin).
* **Key Topics**: Logarithmic returns, financial Winsorization (fat-tail clipping), cyclical time encoding (Sine/Cosine daily maps), Simple Moving Averages (SMA) vs. Exponential Moving Averages (EMA), closed-form **Ordinary Least Squares (OLS)**, iterative **Stochastic Gradient Descent (SGD)**, and **Lasso (L1)** vs. **Ridge (L2)** regularizations.
* **Master Guide**: [Read the Time Series & Quantitative Finance Walkthrough](./02-bitcoin-time-series-forecasting/README.md)

---

## 💡 The Philosophy: "Understanding & Connecting"

As humans collaborating with advanced AI, the future of our intelligence is not in remembering raw syntax or memorizing dry equations. Our value lies in **conceptual mapping**—knowing the *presence* of a tool, understanding *why* it behaves the way it does, and *synthesizing* disparate ideas (e.g., bridging clinical cancer detection to quantitative stock trading dynamics) to solve complex problems.

This repository focuses heavily on:
* **The "Why"**: Detailed explanations behind mathematical functions (like L1 driving weights to exactly zero, or why SMA filters volatile noise better than EMA).
* **Clear Documentation**: Markdown cells inside notebooks and full textbooks in each subfolder explaining clinical and quantitative contexts.

---

## 🛠️ Setting Up & Running Locally

To run these notebooks on standard CPU hardware without drive storage exhaustion:

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/evecount/DeepLearning_SIT.git
   cd DeepLearning_SIT
   ```

2. **Redirect large dataset downloads (KaggleHub Cache)**:
   The HAM10000 dataset is large (~5.2 GB) and can easily exhaust standard system `C:` drives. Proactively redirect your download cache in Python:
   ```python
   import os
   os.environ['KAGGLEHUB_CACHE'] = r'D:\kagglehub_cache'  # Or any high-capacity drive path
   ```

3. **Install Dependencies**:
   ```bash
   pip install tensorflow numpy pandas matplotlib scikit-learn seaborn kagglehub nbformat
   ```

---

## 📬 Contact & Questions
If you have any questions, insights, or want to collaborate on deep learning or quantitative finance topics, feel free to reach out:
* **Email**: [2504137@sit.singaporetech.edu.sg](mailto:2504137@sit.singaporetech.edu.sg)

---

## 🏆 Credits & Collaboration
* **Lead Researcher & Developer**: **Gwendalynn Lim Wan Ting** (SIT Student, Honours Applied Computing)
* **AI Collaborative Partner**: **Antigravity** (Google DeepMind Team)

*Let's build, understand, and connect!* 🎓✨
