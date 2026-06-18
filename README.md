# 🦴 Bone Mineral Density (BMD) Prediction from X-ray Images

**Intelligent Systems Course Project**  
**My Focus**: Deep Learning Pipeline – Image Augmentation, Preprocessing & ResNet34 CNN Implementation

An end-to-end **Machine Learning + Deep Learning** solution that predicts Bone Mineral Density from hand X-ray images and metadata (age, gender) to assist in early detection of osteoporosis.

---

## ✨ Project Highlights

- Developed a **Multi-Task ResNet34 CNN** using PyTorch that effectively fuses image features with patient metadata.
- Implemented **MixUp augmentation** to handle class imbalance and improve model generalization on limited medical data.
- Built and trained an **Artificial Neural Network (MLP)** as a strong baseline for comparison.
- Conducted thorough hyperparameter tuning, staged training, and detailed performance evaluation.
- Achieved competitive results on both **regression** (BMD value prediction) and **classification** (Normal vs Osteoporotic) tasks.

This project demonstrates practical application of modern deep learning techniques in **medical imaging**, combining computer vision with tabular metadata for improved diagnostic support.

---

## 🏗️ My Key Contributions

- **Image Augmentation & Preprocessing (DL Path)**: Designed robust augmentation strategies (RandomResizedCrop, ColorJitter, GaussianBlur, MixUp) to simulate real-world X-ray variations.
- **ResNet34 CNN Architecture**: Implemented a multi-task model with metadata fusion for simultaneous BMD regression and osteoporosis classification.
- **Staged Training Strategy**: Trained model heads first, then fine-tuned deeper layers with discriminative learning rates for better convergence.
- **ANN Baseline**: Developed a Multi-Layer Perceptron using flattened image pixels + metadata for comparative analysis.

**Full Implementation & Evaluation Report**: [`reports/BMD_Classification_Model_Report.pdf`](reports/BMD_Classification_Model_Report.pdf)

---

## 📂 Repository Structure

```bash
BMD-Xray-Prediction/
├── data/                  # Sample images + metadata (small subset)
├── src/
│   ├── models/
│   │   ├── cnn_resnet34.py        # Main model I developed
│   │   └── ann.py             # ANN baseline
├── reports/
│   └── BMD_Classification_Model_Report.pdf
├── results/               # Predictions as a csv file
│   └── predictions.csv
└── requirements.txt

🛠️ Tech Stack

Deep Learning: PyTorch, torchvision (ResNet34), MixUp augmentation
Machine Learning: TensorFlow/Keras (ANN), scikit-learn
Data Handling: pandas, numpy, scikit-image
Visualization: matplotlib, seaborn


🚀 How to Run
Bash# 1. Setup environment
pip install -r requirements.txt



# 2. Train CNN (main model)
python src/cnn_resnet34.py --model cnn

# 3. Train ANN baseline
python src/ann.py --model ann

📊 Results Summary
The ResNet34 CNN significantly outperformed the ANN baseline by effectively learning spatial features from X-ray images.

Better generalization on both regression and classification tasks
Strong handling of class imbalance through MixUp
Clear learning curves and meaningful feature utilization (bone density, joint structure)

Detailed metrics, confusion matrices, and visualizations are available in the full report.

🔍 What I Learned

Practical challenges of working with medical imaging data (limited samples, class imbalance, domain-specific preprocessing).
Importance of transfer learning and staged fine-tuning with ResNet architectures.
Value of multi-task learning when predicting related continuous and categorical targets.
How proper augmentation strategies can dramatically improve model robustness.


This project strengthened my skills in Deep Learning, Computer Vision, and applying AI to real healthcare problems.
Feel free to explore the code, notebooks, and detailed report!

