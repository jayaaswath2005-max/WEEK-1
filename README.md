# ⚡ Electric Vehicle Price Prediction using EfficientNet + PyTorch

Predicting the price of electric cars based on their specifications using a **hybrid EfficientNet regression model** built in **PyTorch**.  
This project takes structured (tabular) vehicle data and feeds it into a modified EfficientNet architecture that merges pretrained CNN features with tabular embeddings — creating a quirky yet powerful price prediction pipeline.

---

## 🌐 Dataset

**Dataset Name:** [EVs: One Electric Vehicle Dataset](https://www.kaggle.com/datasets/geoffnel/evs-one-electric-vehicle-dataset)  
**Author:** Geoff Nel  
**License:** CC0: Public Domain  
**Source:** Kaggle  

**File Used:** `ElectricCarData_Clean.csv`  
This dataset includes details like:
- Brand / Model  
- Acceleration, Top Speed, and Range  
- Efficiency, Fast Charge Speed  
- Number of Seats, Drive Train type  
- Price in Euros (`PriceEuro`) ← **target variable**

---

## 🧠 Project Overview

Electric vehicles (EVs) are the future, but predicting their price from specs is a fun and surprisingly tough regression challenge.  
Instead of using a traditional regressor like XGBoost or RandomForest, we’re experimenting with a **transfer-learning-inspired EfficientNet-B0**, which can be extended to multimodal data (image + tabular) in the future.

**Core idea:**  
Even without images, EfficientNet’s architecture gives us a flexible embedding pipeline. We fuse it with tabular data to simulate a hybrid model architecture.

---


- **Backbone:** EfficientNet-B0 (weights not pretrained)
- **Loss Function:** Mean Squared Error (MSE)
- **Optimizer:** Adam (`lr=1e-4`)
- **Scheduler:** None (manual training for simplicity)
- **Evaluation Metric:** Validation MSE

---

## 💻 Installation

Clone this repository and install the dependencies:

```bash
git clone https://github.com/yourusername/ev-price-predictor.git
cd ev-price-predictor
pip install -r requirements.txt
```

Or install manually 

```bash
pip install torch torchvision pandas scikit-learn tqdm
```

## 🏗️ Model Architecture

