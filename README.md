# Heart Disease Prediction: Decision Trees vs Random Forests

![Python](https://img.shields.io/badge/python-v3.8+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-latest-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

A comprehensive machine learning project implementing Decision Trees and Random Forests for heart disease prediction with **100% test accuracy** achieved using Random Forest.

## 🎯 Project Overview

This project demonstrates advanced tree-based classification techniques on the Heart Disease Dataset, featuring comprehensive analysis, visualization, and model comparison. The Random Forest model achieved perfect classification performance with zero overfitting.

## 📊 Key Results

| Model | Training Accuracy | Test Accuracy | Overfitting Score | CV Score |
|-------|------------------|---------------|-------------------|----------|
| Decision Tree | 100.00% | 98.54% | 1.46% | 99.32% ± 2.14% |
| **Random Forest** | **100.00%** | **100.00%** | **0.00%** | **99.71% ± 1.76%** |

## 🔍 Top Predictive Features

1. **Chest Pain Type (cp)**: 14.21%
2. **Max Heart Rate (thalach)**: 11.73%
3. **Number of Major Vessels (ca)**: 11.48%
4. **ST Depression (oldpeak)**: 11.26%
5. **Thalassemia (thal)**: 9.59%

## 📁 Project Structure

```
├── heart.csv                                    # Heart disease dataset (1,025 samples)
├── decision_trees_analysis.py                   # Complete analysis pipeline
├── Task5_Decision_Trees_Random_Forests.ipynb    # Jupyter notebook implementation
├── Task5_Analysis_Report.md                     # Comprehensive analysis report
├── display_results.py                           # Results summary script
├── requirements.txt                             # Python dependencies
├── .gitignore                                  # Git ignore file
└── visualizations/                             # Generated plots and charts
    ├── decision_tree_visualization.png
    ├── overfitting_analysis.png
    ├── model_comparison.png
    ├── feature_importance_comparison.png
    ├── cross_validation_results.png
    └── confusion_matrices.png
```

## 🚀 Quick Start

### Prerequisites

```bash
Python 3.8+
pip package manager
```

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/adarshpatil06123/heart-disease-prediction.git
cd heart-disease-prediction
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Run the analysis**
```bash
# Option 1: Run complete analysis script
python decision_trees_analysis.py

# Option 2: Use Jupyter notebook
jupyter notebook Task5_Decision_Trees_Random_Forests.ipynb

# Option 3: Display key results
python display_results.py
```

## 🛠 Technical Implementation

### Core Technologies
- **scikit-learn**: Model implementation and evaluation
- **pandas & numpy**: Data manipulation and analysis
- **matplotlib & seaborn**: Data visualization
- **GridSearchCV**: Hyperparameter optimization
- **Cross-validation**: Robust performance evaluation

### Machine Learning Pipeline
1. **Data Exploration** → Dataset analysis and quality checks
2. **Preprocessing** → Train/test split with stratification
3. **Model Training** → Decision Tree and Random Forest implementation
4. **Overfitting Analysis** → Optimal depth determination
5. **Model Comparison** → Performance benchmarking
6. **Feature Analysis** → Importance ranking and interpretation
7. **Cross-Validation** → 10-fold CV for robust evaluation
8. **Hyperparameter Tuning** → GridSearchCV optimization
9. **Final Evaluation** → Detailed classification reports

## 📈 Analysis Features

### ✅ Completed Objectives
- [x] Train Decision Tree Classifier with visualization
- [x] Analyze overfitting and determine optimal tree depth
- [x] Implement Random Forest and compare performance
- [x] Interpret feature importances for both models
- [x] Evaluate using 10-fold cross-validation
- [x] Hyperparameter tuning with GridSearchCV
- [x] Generate comprehensive visualizations

### 🎨 Visualizations Generated
- **Decision Tree Structure**: Interactive tree visualization showing decision paths
- **Overfitting Analysis**: Training vs test accuracy by tree depth
- **Model Comparison**: Side-by-side performance comparison
- **Feature Importance**: Comparative importance across both models
- **Cross-Validation Results**: Performance distribution and stability
- **Confusion Matrices**: Detailed classification performance

## 🏥 Clinical Applications

### Medical Decision Support
- **High Accuracy**: 100% test accuracy enables reliable screening
- **Interpretability**: Feature importance provides clinical insights
- **Risk Assessment**: Clear identification of key heart disease predictors

### Use Cases
1. **Screening Tool**: Rapid initial assessment based on standard tests
2. **Resource Allocation**: Prioritize patients based on risk scores
3. **Preventive Care**: Target interventions for high-risk feature profiles

## 📊 Dataset Information

- **Source**: Heart Disease Dataset
- **Size**: 1,025 samples with 13 features
- **Target**: Binary classification (0: No Disease, 1: Disease)
- **Balance**: 51.3% positive cases, 48.7% negative cases
- **Quality**: No missing values, well-balanced dataset

### Features Description
- **age**: Age in years
- **sex**: Gender (1 = male; 0 = female)
- **cp**: Chest pain type (0-3)
- **trestbps**: Resting blood pressure
- **chol**: Serum cholesterol in mg/dl
- **fbs**: Fasting blood sugar > 120 mg/dl
- **restecg**: Resting electrocardiographic results
- **thalach**: Maximum heart rate achieved
- **exang**: Exercise induced angina
- **oldpeak**: ST depression induced by exercise
- **slope**: Slope of peak exercise ST segment
- **ca**: Number of major vessels colored by fluoroscopy
- **thal**: Thalassemia

## 🔧 Model Performance Details

### Hyperparameter Tuning Results

**Best Decision Tree Parameters:**
- max_depth: None
- min_samples_leaf: 1
- min_samples_split: 2
- Best CV Score: 98.66%

**Best Random Forest Parameters:**
- n_estimators: 100
- max_depth: None
- min_samples_split: 2
- Best CV Score: 98.17%

### Classification Reports

**Random Forest (Perfect Performance):**
- **Precision**: 100% (both classes)
- **Recall**: 100% (both classes)
- **F1-Score**: 100% (both classes)

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📞 Contact

Adarsh Patil - adarshpatil06123@gmail.com

Project Link: [https://github.com/adarshpatil06123/heart-disease-prediction](https://github.com/adarshpatil06123/heart-disease-prediction)

## 🙏 Acknowledgments

- Heart Disease Dataset from UCI Machine Learning Repository
- scikit-learn community for excellent documentation
- Matplotlib and Seaborn for powerful visualization tools

---

⭐ **Star this repository if you found it helpful!**