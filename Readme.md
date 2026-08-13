# 🧠 Brain Tumor MRI Classification Using CNN

A deep learning project for **multi-class brain tumor classification from MRI images** using a Convolutional Neural Network (CNN) implemented with TensorFlow/Keras.

The project classifies brain MRI images into four tumor categories and includes model training, evaluation, error analysis, ROC-AUC analysis, prediction of unseen MRI images, and Grad-CAM visualization for model interpretability.

---

## 📌 Project Overview

Brain tumor classification from MRI images is an important application of **medical image processing and artificial intelligence**.

In this project, a CNN model is trained to automatically classify MRI images into four classes:

* `glioma`
* `meningioma`
* `notumor`
* `pituitary`

The model is trained using images from the `Training` directory, while the `Testing` directory is kept completely separate and is used as the final held-out test set.

---

## 🎯 Objectives

The main objectives of this project are:

* Develop a CNN model for brain MRI classification
* Preprocess and normalize MRI images
* Separate training, validation, and testing data
* Evaluate classification performance using multiple metrics
* Analyze incorrectly classified MRI images
* Generate ROC curves and calculate AUC
* Test the model on an unseen MRI image
* Use Grad-CAM to visualize image regions that contribute to the model's prediction

---

## 🗂️ Dataset Structure

The dataset is organized into training and testing directories:

```text
Data/
│
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
│
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

The `Training` directory is divided into:

* Training set: 85%
* Validation set: 15%

The `Testing` directory is **not included in the train/validation split** and is used only for final model evaluation.

---

## ⚙️ Technologies Used

* Python
* TensorFlow
* Keras
* OpenCV
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn

---

## 🧠 CNN Architecture

The model is implemented using `tensorflow.keras.Sequential`.

### Data Augmentation

The following augmentation techniques are applied during training:

* Random Horizontal Flip
* Random Rotation
* Random Zoom

### Convolutional Blocks

The CNN contains three convolutional blocks:

```text
Input: 224 × 224 × 3

↓
Random Flip
Random Rotation
Random Zoom

↓
Conv2D (32 filters)
Batch Normalization
ReLU
MaxPooling

↓
Conv2D (64 filters)
Batch Normalization
ReLU
MaxPooling

↓
Conv2D (128 filters)
Batch Normalization
ReLU
MaxPooling

↓
Flatten

↓
Dense (128)
ReLU

↓
Dropout (0.5)

↓
Dense (4)
Softmax
```

The final layer contains four neurons corresponding to the four tumor classes.

---

## 🔧 Image Preprocessing

MRI images are:

1. Loaded using OpenCV
2. Resized to `224 × 224`
3. Stored in BGR format for model input
4. Converted to `float32`
5. Normalized to the range `[0, 1]`

The same preprocessing procedure is used for training, testing, and prediction.

RGB conversion is performed only when displaying images to the user.

---

## 🏋️ Model Training

The model is compiled using:

```python
optimizer = Adam(learning_rate=0.001)
loss = categorical_crossentropy
metric = accuracy
```

Training uses:

* Batch size: `32`
* Maximum epochs: `30`
* Early Stopping
* Model Checkpoint

The best model is automatically saved during training.

---

## 📊 Model Evaluation

The model is evaluated using the independent `Testing` dataset.

The project generates:

### Accuracy and Loss

Training and validation curves are saved as:

```text
training_validation_curves.png
```

These curves allow comparison of:

* Training Accuracy
* Validation Accuracy
* Training Loss
* Validation Loss

---

## 📈 Confusion Matrix

A confusion matrix is generated to analyze predictions for each class.

```text
confusion_matrix.png
```

The matrix helps identify which tumor classes are most frequently confused by the model.

---

## 📋 Classification Report

The project calculates:

* Precision
* Recall
* F1-score
* Support

for each class.

The results are saved in:

```text
classification_report.txt
```

---

## 🔍 Error Analysis

Incorrectly classified MRI images are automatically detected.

For every incorrect prediction, the project records:

* Actual class
* Predicted class
* Prediction confidence
* Test image index

The misclassified images are saved in:

```text
results/
└── misclassified/
```

This allows visual inspection of model errors.

---

## 📉 ROC Curve and AUC

ROC curves are calculated separately for each class.

The project also calculates:

* AUC for each class
* Macro-average AUC

The resulting figure is saved as:

```text
roc_curve_auc.png
```

Numerical results are saved in:

```text
roc_auc_results.txt
```

---

## 📊 Final Performance Analysis

The project provides a final performance analysis containing:

### General Performance

* Test Loss
* Test Accuracy
* Number of test images
* Correct predictions
* Incorrect predictions
* Error rate

### Per-Class Performance

* Precision
* Recall
* F1-score

### Average Performance

* Macro Precision
* Macro Recall
* Macro F1-score
* Weighted Precision
* Weighted Recall
* Weighted F1-score

The results are saved in:

```text
final_analysis.txt
```

---

## 🧪 Unseen MRI Prediction

The project can also test the trained model on an individual MRI image from the independent `Testing` directory.

For the selected image, the model reports:

```text
True Class
Predicted Class
Confidence
Probability for each class
```

A probability visualization is also generated.

Output:

```text
new_mri_prediction.png
```

---

## 🔥 Grad-CAM Explainability

To improve model interpretability, **Grad-CAM (Gradient-weighted Class Activation Mapping)** is implemented.

Grad-CAM generates a heatmap showing which regions of the MRI image contributed most strongly to the model's predicted class.

The project generates:

1. Original MRI
2. Grad-CAM heatmap
3. MRI + Grad-CAM overlay

Output:

```text
gradcam_result.png
```

Grad-CAM helps provide a visual explanation of the CNN's decision instead of relying only on the predicted class and confidence score.

---

## 📁 Results

After running the project, the following files are generated:

```text
results/
│
├── best_model.keras
├── brain_tumor_cnn.keras
├── model_summary.txt
├── training_history.txt
├── training_validation_curves.png
├── confusion_matrix.png
├── classification_report.txt
├── error_analysis.txt
├── roc_curve_auc.png
├── roc_auc_results.txt
├── final_analysis.txt
├── final_results.txt
├── new_mri_prediction.txt
├── new_mri_prediction.png
├── gradcam_result.png
│
└── misclassified/
    ├── ...
    └── ...
```

---

## 🧪 Evaluation Metrics

The project evaluates the CNN using multiple metrics rather than relying only on accuracy:

| Metric           | Purpose                                |
| ---------------- | -------------------------------------- |
| Accuracy         | Overall classification performance     |
| Precision        | Correctness of positive predictions    |
| Recall           | Ability to identify samples of a class |
| F1-score         | Balance between precision and recall   |
| Confusion Matrix | Class-level prediction analysis        |
| ROC-AUC          | Class discrimination performance       |

---

## ⚠️ Important Note

This project is intended for **educational and research purposes**.

The model should **not be used as a clinical diagnostic system** or as a replacement for professional medical assessment.

---

## 🔮 Future Improvements

Possible future improvements include:

* Transfer learning using ResNet, EfficientNet, or MobileNet
* Hyperparameter optimization
* Larger and more diverse MRI datasets
* Class imbalance analysis
* Cross-validation
* More advanced data augmentation
* Comparison between multiple CNN architectures
* Improved Grad-CAM analysis
* Ensemble learning
* External validation on an independent dataset

---

## 👨‍💻 Author

**Alireza Alizadegan**

Biomedical Engineering Student

Interests:

* Medical Image Processing
* Deep Learning
* Artificial Intelligence in Healthcare
* Bioinformatics

---

## 📌 Project Category

**Biomedical Engineering → Medical Image Processing → Deep Learning → Brain MRI Classification**

This project is primarily a **Medical Image Processing / Deep Learning project**, rather than a Bioinformatics project.
