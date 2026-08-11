# 🛡️ Cyber Intrusion Detection using Deep Learning and CTGAN

<p align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-CNN%20%2B%20CTGAN-success)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

</p>

---

## 📌 Overview

Cyber attacks are becoming increasingly sophisticated, making conventional signature-based Intrusion Detection Systems (IDS) ineffective against modern threats. This project presents a **Deep Learning-based Network Intrusion Detection System (NIDS)** that combines **Convolutional Neural Networks (CNN)** with **Conditional Tabular Generative Adversarial Networks (CTGAN)** to improve intrusion detection performance while effectively addressing severe class imbalance.

Unlike traditional IDS implementations that rely on a single benchmark dataset, this project integrates **multiple publicly available cybersecurity datasets**, performs extensive preprocessing, feature engineering, and label harmonization, generates synthetic minority attack samples using CTGAN, and trains a deep neural network capable of classifying network traffic into three categories:

- 🔴 Attack
- 🟢 Normal
- 🔵 Other

The proposed framework achieves approximately **94% test accuracy** while maintaining strong precision and recall across multiple intrusion categories.

---

# 🎯 Motivation

Most publicly available intrusion detection datasets suffer from two major challenges:

- Severe class imbalance
- Dataset-specific bias

Training deep learning models directly on these datasets often leads to poor generalization and weak detection of minority attack classes.

This project addresses these challenges by:

- Combining multiple benchmark datasets
- Aligning heterogeneous feature spaces
- Standardizing attack labels
- Generating realistic minority samples using CTGAN
- Training an optimized deep neural classifier using PyTorch

The resulting model demonstrates improved robustness and generalization compared to conventional single-dataset approaches.

---

# ✨ Key Features

- Multi-dataset intrusion detection framework
- Automated preprocessing pipeline
- Feature engineering and feature alignment
- Label harmonization across datasets
- CTGAN-based synthetic data generation
- Deep Neural Network classifier implemented using PyTorch
- Automatic Train / Validation / Test splitting
- Batch Normalization and Dropout Regularization
- AdamW optimizer
- CrossEntropy Loss
- Automatic best model checkpointing
- Precision–Recall analysis
- Confusion Matrix generation
- Publication-quality training graphs
- Complete experimental evaluation

---

# 🏗️ Project Architecture

> **Implementation Flowchart**

<p align="center">

<img src="images/implementation_flowchart.png" width="100%">

</p>

---

# 📂 Repository Structure

```text
Cyber-Intrusion-Detection/
│
├── dataset/
│   ├── raw/
│   ├── cleaned/
│   ├── merged/
│   ├── train.csv
│   ├── valid.csv
│   └── test.csv
│
├── preprocessing/
│   ├── clean_dataset.py
│   ├── feature_alignment.py
│   ├── label_mapping.py
│   └── split_dataset.py
│
├── ctgan/
│   ├── train_ctgan.py
│   ├── generate_data.py
│   ├── verify_data.py
│   └── merge_dataset.py
│
├── cnn/
│   ├── cnn_train.py
│   └── model.py
│
├── evaluation/
│   ├── metrics.py
│   ├── confusion_matrix.py
│   └── plots.py
│
├── final_models/
│   ├── best_model.pth
│   ├── final_model.pth
│   ├── accuracy.png
│   ├── loss.png
│   ├── precision_recall.png
│   └── confusion_matrix.png
│
├── docs/
│   ├── PROJECT_WORKFLOW.md
│   ├── DATASETS_AND_RESULTS.md
│   └── MATHEMATICAL_MODEL.md
│
└── README.md
```

---

# 📊 Benchmark Datasets

Instead of relying on a single intrusion detection benchmark, this project integrates multiple publicly available cybersecurity datasets to improve attack diversity and model robustness.

## Core Datasets

| Dataset | Purpose |
|----------|----------|
| NSL-KDD | Baseline intrusion detection |
| CIC-IDS2017 | Enterprise network attacks |
| CIC-IDS2018 | Updated enterprise attacks |
| UNSW-NB15 | Cross-domain testing |
| NF-UQ-NIDS-v2 | Traffic diversity |
| LUFlow | Flow-based intrusion detection |
| IoT Intrusion Detection | IoT attacks |
| SDN Intrusion Detection | Software Defined Networks |
| Network Traffic Dataset | Additional network traffic |
| TII-SSRC-23 | Latest benchmark dataset |

---

## Dataset Preparation

All datasets undergo a unified preprocessing pipeline.

### Processing Steps

- Dataset Cleaning
- Duplicate Removal
- Missing Value Handling
- Feature Alignment
- Label Standardization
- Dataset Integration
- StandardScaler Normalization
- Train / Validation / Test Split
- CTGAN Data Augmentation

The final dataset contains more than **5.7 million network traffic records** distributed across training, validation, and testing subsets.

---

# ⚖️ CTGAN Data Augmentation

Network intrusion datasets naturally contain a significant imbalance between normal traffic and attack traffic.

To overcome this challenge, this project employs a **Conditional Tabular Generative Adversarial Network (CTGAN)**.

CTGAN learns the statistical distribution of minority classes and generates realistic synthetic network records that closely resemble the original traffic.

Benefits include:

- Improved minority class representation
- Reduced model bias
- Better Recall
- Higher F1-score
- Better generalization

The generated synthetic samples are merged with the original training dataset before classifier training.

---

# 💻 Technologies Used

| Category | Technologies |
|----------|--------------|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Data Augmentation | CTGAN |
| Visualization | Matplotlib |
| IDE | VS Code / Jupyter Notebook |

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/Ritesh-022/Cyber-Intrusion-Detection.git
```

Move into the project directory

```bash
cd Cyber-Intrusion-Detection
```

Create a virtual environment

### Windows

```bash
python -m venv venv

venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv

source venv/bin/activate
```

Install all dependencies

```bash
pip install -r requirements.txt
```

The project is now ready for preprocessing, CTGAN training, deep learning model training, and evaluation.

---

# 🔄 Complete Implementation Workflow

The proposed intrusion detection framework follows a structured end-to-end pipeline, beginning with raw benchmark datasets and ending with an optimized deep learning model.

```text
                    Multiple Benchmark Datasets
                                │
                                ▼
                    Data Cleaning & Validation
                                │
                                ▼
                     Feature Engineering
                                │
                                ▼
                     Feature Alignment
                                │
                                ▼
                      Label Harmonization
                                │
                                ▼
                     Dataset Integration
                                │
                                ▼
                  StandardScaler Normalization
                                │
                                ▼
              Train / Validation / Test Split
                                │
                                ▼
                  CTGAN Data Augmentation
                                │
                                ▼
                Balanced Training Dataset
                                │
                                ▼
                  Deep Neural Network (CNN)
                                │
                                ▼
               BatchNorm + ReLU + Dropout
                                │
                                ▼
                     Softmax Classification
                                │
                                ▼
               CrossEntropy Loss + AdamW
                                │
                                ▼
                  Best Model Checkpoint
                                │
                                ▼
                  Testing & Performance Analysis
```

---

# 🧹 Data Preprocessing Pipeline

Before training the model, every dataset undergoes a comprehensive preprocessing stage to ensure consistency across all benchmark datasets.

## Step 1: Data Cleaning

The following operations are performed:

- Removal of duplicate records
- Handling missing values
- Removal of corrupted samples
- Data consistency verification
- Invalid value correction

---

## Step 2: Feature Engineering

Since the datasets originate from different sources, their feature spaces differ significantly.

Feature engineering includes:

- Selecting common network traffic features
- Removing incompatible attributes
- Feature renaming
- Data type conversion
- Statistical verification

---

## Step 3: Label Harmonization

Different datasets use different attack names.

These labels are mapped into three common classes.

| Original Labels | Final Label |
|----------------|------------|
| DoS, DDoS, PortScan, Botnet, Exploit, etc. | Attack |
| Benign, Normal | Normal |
| Unknown / Miscellaneous attacks | Other |

---

## Step 4: Feature Scaling

StandardScaler is applied to normalize numerical features.

Advantages:

- Faster convergence
- Stable optimization
- Equal feature contribution
- Improved deep learning performance

---

# 🤖 CTGAN Training Pipeline

To overcome severe class imbalance, CTGAN is trained on the minority classes.

## CTGAN Workflow

```text
Original Dataset
        │
        ▼
Identify Minority Classes
        │
        ▼
Train CTGAN Generator
        │
        ▼
Train CTGAN Discriminator
        │
        ▼
Generate Synthetic Samples
        │
        ▼
Verify Generated Data
        │
        ▼
Merge with Original Dataset
        │
        ▼
Balanced Training Dataset
```

### Why CTGAN?

Traditional oversampling methods simply duplicate existing records.

CTGAN instead learns the underlying probability distribution of minority classes and generates realistic synthetic network traffic.

This significantly improves:

- Recall
- F1-score
- Minority class representation
- Generalization capability

---

# 🧠 Deep Learning Model

The final intrusion detection model is implemented using **PyTorch**.

The classifier is a fully connected deep neural network optimized for structured tabular network traffic.

## Model Architecture

```text
Input Features
      │
      ▼
Linear Layer (512)
      │
Batch Normalization
      │
ReLU
      │
Dropout
      │
▼
Linear Layer (256)
      │
Batch Normalization
      │
ReLU
      │
Dropout
      │
▼
Linear Layer (128)
      │
Batch Normalization
      │
ReLU
      │
Dropout
      │
▼
Output Layer (3 Classes)
      │
Softmax
```

---

## Network Components

| Component | Purpose |
|----------|---------|
| Linear Layers | Learn feature representations |
| Batch Normalization | Stabilize training |
| ReLU | Introduce non-linearity |
| Dropout | Prevent overfitting |
| Softmax | Multi-class classification |

---

# ⚙️ Training Configuration

| Parameter | Value |
|-----------|-------|
| Framework | PyTorch |
| Optimizer | AdamW |
| Loss Function | CrossEntropyLoss |
| Epochs | 80 |
| Batch Size | 256 / 512 |
| Validation Strategy | Best Validation Accuracy |
| Output Classes | Attack, Normal, Other |

---

# 📐 Mathematical Formulation

The proposed classifier minimizes the Cross-Entropy Loss:

\[
L = - \sum_{i=1}^{N}\sum_{c=1}^{C} y_{ic}\log(\hat{y}_{ic})
\]

where

- \(y_{ic}\) is the true label
- \(\hat{y}_{ic}\) is the predicted probability

Weights are updated using the AdamW optimizer:

\[
\theta_{t+1}=\theta_t-\eta
\frac{\hat m_t}
{\sqrt{\hat v_t}+\epsilon}
-\eta\lambda\theta_t
\]

where

- η = Learning Rate
- λ = Weight Decay

---

# 🚀 Running the Project

## 1️⃣ Download Benchmark Datasets

Place all downloaded datasets inside

```text
dataset/
```

---

## 2️⃣ Preprocess the Datasets

```bash
python preprocessing/preprocess.py
```

Outputs

- Clean dataset
- Feature aligned dataset
- Label mapped dataset

---

## 3️⃣ Train CTGAN

```bash
python ctgan/train_ctgan.py
```

Outputs

- CTGAN Generator
- CTGAN Discriminator
- Synthetic attack samples

---

## 4️⃣ Verify Synthetic Data

```bash
python ctgan/verify_dataset.py
```

Checks

- Missing values
- Feature ranges
- Distribution similarity
- KS Test
- Duplicate records

---

## 5️⃣ Merge Synthetic Samples

```bash
python ctgan/merge_dataset.py
```

Creates

```text
Balanced Dataset
```

---

## 6️⃣ Train the CNN Classifier

```bash
python training/cnn_train.py
```

The training pipeline automatically:

- Computes training loss
- Computes validation loss
- Computes training accuracy
- Computes validation accuracy
- Saves the best checkpoint
- Saves all graphs

---

## 7️⃣ Evaluate the Model

```bash
python evaluation/test.py
```

Automatically generates:

- Classification Report
- Precision
- Recall
- F1-score
- Confusion Matrix
- Test Accuracy

---

# 📁 Generated Outputs

All generated outputs are automatically saved.

```text
final_models/
│
├── best_model.pth
├── final_model.pth
├── training_loss.png
├── validation_loss.png
├── training_accuracy.png
├── validation_accuracy.png
├── precision_recall_curve.png
├── confusion_matrix.png
├── train_report.txt
├── validation_report.txt
└── test_report.txt
```

These outputs can be directly used for research papers, reports, and presentations.

---

---

# 📊 Experimental Results

The proposed framework was evaluated on the integrated benchmark dataset after CTGAN-based augmentation and deep neural network training.

## Dataset Statistics

| Dataset Split | Samples |
|---------------|---------:|
| Training | 4,220,933 |
| Validation | 756,727 |
| Testing | 756,727 |

### Target Classes

- 🔴 Attack
- 🟢 Normal
- 🔵 Other

---

# ⚙️ Experimental Configuration

| Parameter | Value |
|-----------|-------|
| Framework | PyTorch |
| Model | Deep Neural Network (MLP) |
| Optimizer | AdamW |
| Loss Function | CrossEntropyLoss |
| Epochs | 80 |
| Batch Size | 256 / 512 |
| Data Augmentation | CTGAN |
| Feature Scaling | StandardScaler |
| Model Selection | Best Validation Accuracy |

---

# 📈 Model Performance

## Overall Performance

| Metric | Score |
|---------|-------:|
| Training Accuracy | **94.9%** |
| Validation Accuracy | **94.5%** |
| Testing Accuracy | **94.0%** |
| Best Validation Accuracy | **94.48%** |

---

## Test Classification Report

| Class | Precision | Recall | F1-Score |
|--------|----------:|-------:|----------:|
| Attack | 0.94 | 0.96 | 0.95 |
| Normal | 1.00 | 1.00 | 1.00 |
| Other | 0.79 | 0.71 | 0.75 |

Overall Test Accuracy

**94%**

---

# 📉 Training Curves

The training process automatically generates publication-ready graphs.

## Generated Graphs

- Training Loss
- Validation Loss
- Training Accuracy
- Validation Accuracy
- Precision Curve
- Recall Curve
- Precision–Recall Curve
- Confusion Matrix

Example:

```text
final_models/
│
├── training_loss.png
├── validation_loss.png
├── training_accuracy.png
├── validation_accuracy.png
├── precision_curve.png
├── recall_curve.png
├── precision_recall_curve.png
└── confusion_matrix.png
```

> Add the generated figures below after training:

<p align="center">

<img src="final_models/training_loss.png" width="48%">
<img src="final_models/training_accuracy.png" width="48%">

</p>

<p align="center">

<img src="final_models/validation_loss.png" width="48%">
<img src="final_models/validation_accuracy.png" width="48%">

</p>

<p align="center">

<img src="final_models/precision_recall_curve.png" width="48%">
<img src="final_models/confusion_matrix.png" width="48%">

</p>

---

# 📊 Performance Improvement

The effectiveness of CTGAN-based data augmentation is demonstrated by comparing the baseline model with the augmented model.

| Metric | Before CTGAN | After CTGAN |
|----------|-------------:|------------:|
| Training Accuracy | ~90% | **94.9%** |
| Validation Accuracy | ~90% | **94.5%** |
| Test Accuracy | ~90% | **94.0%** |
| Minority Class Recall | Lower | Improved |
| Minority Class F1-score | Lower | Improved |
| Dataset Balance | Imbalanced | Balanced |

The generated synthetic samples significantly improved the representation of minority attack classes, resulting in better Recall and F1-score without sacrificing overall accuracy.

---

# 🔍 Key Observations

- Integration of multiple benchmark datasets improved model generalization.
- StandardScaler accelerated convergence during training.
- CTGAN effectively reduced class imbalance.
- AdamW optimizer provided stable optimization.
- Batch Normalization and Dropout minimized overfitting.
- Validation accuracy remained consistent throughout training.
- The model achieved strong performance across all three traffic categories.

---

# 📚 Documentation

Additional documentation is available inside the **docs/** directory.

```text
docs/
│
├── PROJECT_WORKFLOW.md
├── DATASETS_AND_RESULTS.md
└── MATHEMATICAL_MODEL.md
```

These documents include:

- Complete implementation workflow
- Mathematical formulation
- Dataset descriptions
- Experimental setup
- Detailed results
- Performance analysis

---

# 🚀 Future Work

Future enhancements may include:

- Graph Neural Networks (GNN) for graph-based traffic modeling
- Transformer-based intrusion detection architectures
- Explainable Artificial Intelligence (XAI)
- Real-time intrusion detection on live network traffic
- Federated learning for distributed IDS deployment
- Integration of additional benchmark datasets such as TON_IoT, CICIoT2023, Edge-IIoT, and X-IIoTID
- REST API deployment using FastAPI
- Docker containerization
- Cloud-native deployment

---

# 🤝 Contributing

Contributions are welcome!

If you would like to improve the project:

1. Fork the repository
2. Create a new feature branch

```bash
git checkout -b feature-name
```

3. Commit your changes

```bash
git commit -m "Add new feature"
```

4. Push to GitHub

```bash
git push origin feature-name
```

5. Open a Pull Request

---

# 📜 Citation

If you use this project in your research or publication, please cite it as:

```bibtex
@misc{CyberIntrusionDetection2026,
  author = {Ritesh B M},
  title = {Cyber Intrusion Detection using Deep Learning and CTGAN},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/Ritesh-022/Cyber-Intrusion-Detection}
}
```

---

# 👨‍💻 Author

**Ritesh B M**

- 🎓 Engineering Student
- 💻 Deep Learning & Cybersecurity Enthusiast
- 🌐 GitHub: https://github.com/Ritesh-022

---

# 🙏 Acknowledgements

This project was inspired by ongoing research in deep learning-based intrusion detection and made possible through the availability of several benchmark cybersecurity datasets, including NSL-KDD, CIC-IDS2017, CIC-IDS2018, UNSW-NB15, NF-UQ-NIDS-v2, LUFlow, IoT Intrusion Detection, SDN Intrusion Detection, Network Traffic Dataset, and TII-SSRC-23.

Special thanks to the open-source community and the developers of PyTorch, Scikit-learn, CTGAN, NumPy, Pandas, and Matplotlib for providing the tools used throughout this work.

---

# ⭐ Support the Project

If you found this repository useful:

⭐ Star the repository

🍴 Fork the repository

📢 Share it with others

🤝 Contribute to future improvements

Your support helps improve and maintain the project.

---

# 📄 License

This project is licensed under the **MIT License**.

See the `LICENSE` file for more information.

---

<p align="center">

## 🛡️ Building Smarter Intrusion Detection Systems with Deep Learning

**Made with ❤️ using Python, PyTorch, and CTGAN**

</p>