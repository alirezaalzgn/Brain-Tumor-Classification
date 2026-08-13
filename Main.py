# ============================================================
# BRAIN TUMOR CLASSIFICATION USING CNN
# ============================================================

# ============================================================
# 1. Imports
# ============================================================

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow import keras
from tensorflow.keras.utils import to_categorical

from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# 2. Configuration
# ============================================================

BASE_PATH = r"C:\Users\ASUS\Desktop\Python\Brain-Tumor-Classification\Data"

TRAIN_PATH = os.path.join(BASE_PATH, "Training")
TEST_PATH = os.path.join(BASE_PATH, "Testing")

RESULTS_DIR = "results"
MODELS_DIR = "models"

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001
RANDOM_STATE = 42

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

print("Results and models folders are ready.")


# ============================================================
# 3. Load Images
# ============================================================

def load_images_from_folder(folder_path, img_size):
    """
    Load images from class-based folders.

    OpenCV reads images in BGR format.
    The same BGR representation is used during training
    and prediction.
    """

    images = []
    labels = []

    class_names = sorted(
        [
            folder
            for folder in os.listdir(folder_path)
            if os.path.isdir(os.path.join(folder_path, folder))
        ]
    )

    for class_name in class_names:

        class_folder = os.path.join(folder_path, class_name)

        for filename in os.listdir(class_folder):

            img_path = os.path.join(class_folder, filename)

            image = cv.imread(img_path)

            if image is not None:

                image = cv.resize(
                    image,
                    (img_size, img_size)
                )

                images.append(image)
                labels.append(class_name)

    return np.array(images), np.array(labels), class_names


# ============================================================
# 4. Load Training and Testing Data
# ============================================================

X_train_full, y_train_raw, train_classes = load_images_from_folder(
    TRAIN_PATH,
    IMG_SIZE
)

X_test, y_test_raw, test_classes = load_images_from_folder(
    TEST_PATH,
    IMG_SIZE
)

print("\n========================================")
print("DATASET INFORMATION")
print("========================================")

print("Training data:", X_train_full.shape)
print("Testing data:", X_test.shape)

print("Training classes:", train_classes)
print("Testing classes:", test_classes)


# ============================================================
# 5. Check Classes
# ============================================================

if train_classes != test_classes:
    raise ValueError(
        "Training and Testing folders do not contain the same classes."
    )

class_names = train_classes
n_classes = len(class_names)

print("Number of classes:", n_classes)


# ============================================================
# 6. Label Encoding
# ============================================================

label_encoder = LabelEncoder()

y_train_encoded = label_encoder.fit_transform(y_train_raw)

y_test_encoded = label_encoder.transform(y_test_raw)

print("\nEncoded classes:")
print(label_encoder.classes_)


# ============================================================
# 7. Normalize Images
# ============================================================

X_train_full = X_train_full.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0


# ============================================================
# 8. One-Hot Encoding
# ============================================================

y_train_categorical = to_categorical(
    y_train_encoded,
    num_classes=n_classes
)

y_test_categorical = to_categorical(
    y_test_encoded,
    num_classes=n_classes
)


# ============================================================
# 9. Train / Validation Split
#
# Training folder:
#       ├── Training
#       │      ├── Train
#       │      └── Validation
#
# Testing folder:
#       └── Final unseen test set
# ============================================================

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_categorical,
    test_size=0.15,
    random_state=RANDOM_STATE,
    stratify=y_train_encoded
)

print("\n========================================")
print("DATASET SPLIT")
print("========================================")

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Final test samples:", len(X_test))


# ============================================================
# 10. TensorFlow Datasets
# ============================================================

train_dataset = tf.data.Dataset.from_tensor_slices(
    (X_train, y_train)
)

train_dataset = (
    train_dataset
    .shuffle(
        buffer_size=len(X_train),
        reshuffle_each_iteration=True
    )
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)


val_dataset = tf.data.Dataset.from_tensor_slices(
    (X_val, y_val)
)

val_dataset = (
    val_dataset
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)


test_dataset = tf.data.Dataset.from_tensor_slices(
    (X_test, y_test_categorical)
)

test_dataset = (
    test_dataset
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)


# ============================================================
# 11. CNN Model
# ============================================================

model = keras.Sequential([

    keras.layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 3)
    ),

    # -----------------------------
    # Data Augmentation
    # -----------------------------

    keras.layers.RandomFlip(
        "horizontal"
    ),

    keras.layers.RandomRotation(
        0.1
    ),

    keras.layers.RandomZoom(
        0.1
    ),

    # -----------------------------
    # Convolution Block 1
    # -----------------------------

    keras.layers.Conv2D(
        filters=32,
        kernel_size=(3, 3)
    ),

    keras.layers.BatchNormalization(),

    keras.layers.ReLU(),

    keras.layers.MaxPool2D(
        pool_size=(2, 2)
    ),

    # -----------------------------
    # Convolution Block 2
    # -----------------------------

    keras.layers.Conv2D(
        filters=64,
        kernel_size=(3, 3)
    ),

    keras.layers.BatchNormalization(),

    keras.layers.ReLU(),

    keras.layers.MaxPool2D(
        pool_size=(2, 2)
    ),

    # -----------------------------
    # Convolution Block 3
    # -----------------------------

    keras.layers.Conv2D(
        filters=128,
        kernel_size=(3, 3),
        name="last_conv"
    ),

    keras.layers.BatchNormalization(),

    keras.layers.ReLU(),

    keras.layers.MaxPool2D(
        pool_size=(2, 2)
    ),

    # -----------------------------
    # Classification
    # -----------------------------

    keras.layers.Flatten(),

    keras.layers.Dense(
        units=128,
        activation="relu"
    ),

    keras.layers.Dropout(
        rate=0.5
    ),

    keras.layers.Dense(
        units=n_classes,
        activation="softmax"
    )
])


# ============================================================
# 12. Model Summary
# ============================================================

print("\n========================================")
print("MODEL SUMMARY")
print("========================================")

model.summary()

summary_path = os.path.join(
    RESULTS_DIR,
    "model_summary.txt"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as f:

    model.summary(
        print_fn=lambda x: f.write(x + "\n")
    )


# ============================================================
# 13. Compile Model
# ============================================================

model.compile(

    optimizer=keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),

    loss="categorical_crossentropy",

    metrics=["accuracy"]
)


# ============================================================
# 14. Callbacks
# ============================================================

callbacks = [

    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(
            MODELS_DIR,
            "best_model.keras"
        ),
        monitor="val_loss",
        save_best_only=True
    )
]


# ============================================================
# 15. Training
# ============================================================

print("\n========================================")
print("MODEL TRAINING")
print("========================================")

history = model.fit(

    train_dataset,

    validation_data=val_dataset,

    epochs=EPOCHS,

    callbacks=callbacks
)


# ============================================================
# 16. Save Final Model
# ============================================================

final_model_path = os.path.join(
    MODELS_DIR,
    "brain_tumor_cnn.keras"
)

model.save(final_model_path)

print("\nFinal model saved:")
print(final_model_path)


# ============================================================
# 17. Save Training History
# ============================================================

history_path = os.path.join(
    RESULTS_DIR,
    "training_history.txt"
)

with open(
    history_path,
    "w",
    encoding="utf-8"
) as f:

    f.write("Brain Tumor CNN - Training History\n")
    f.write("=================================\n\n")

    for epoch in range(
        len(history.history["accuracy"])
    ):

        f.write(
            f"Epoch {epoch + 1}\n"
        )

        f.write(
            f"Train Accuracy: "
            f"{history.history['accuracy'][epoch]:.4f}\n"
        )

        f.write(
            f"Validation Accuracy: "
            f"{history.history['val_accuracy'][epoch]:.4f}\n"
        )

        f.write(
            f"Train Loss: "
            f"{history.history['loss'][epoch]:.4f}\n"
        )

        f.write(
            f"Validation Loss: "
            f"{history.history['val_loss'][epoch]:.4f}\n\n"
        )


# ============================================================
# 18. Training Curves
# ============================================================

plt.figure(figsize=(12, 5))

# Accuracy
plt.subplot(1, 2, 1)

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()


# Loss
plt.subplot(1, 2, 2)

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "training_validation_curves.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# ============================================================
# 19. Final Test Evaluation
# ============================================================

print("\n========================================")
print("FINAL TEST EVALUATION")
print("========================================")

test_loss, test_accuracy = model.evaluate(
    test_dataset,
    verbose=1
)

print(f"\nTest Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")


# ============================================================
# 20. Predictions
# ============================================================

y_pred_prob = model.predict(
    test_dataset,
    verbose=1
)

y_pred = np.argmax(
    y_pred_prob,
    axis=1
)

y_true = y_test_encoded


# ============================================================
# 21. Confusion Matrix
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred
)

print("\n========================================")
print("CONFUSION MATRIX")
print("========================================")

print(cm)


plt.figure(figsize=(7, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.title(
    "Confusion Matrix - Brain Tumor Classification"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "confusion_matrix.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# ============================================================
# 22. Classification Report
# ============================================================

report = classification_report(

    y_true,
    y_pred,

    target_names=label_encoder.classes_,

    zero_division=0
)

print("\n========================================")
print("CLASSIFICATION REPORT")
print("========================================")

print(report)


with open(
    os.path.join(
        RESULTS_DIR,
        "classification_report.txt"
    ),
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "Brain Tumor CNN - Classification Report\n"
    )

    f.write(
        "========================================\n\n"
    )

    f.write(report)


# ============================================================
# 23. Error Analysis
# ============================================================

print("\n========================================")
print("ERROR ANALYSIS")
print("========================================")

misclassified_dir = os.path.join(
    RESULTS_DIR,
    "misclassified"
)

os.makedirs(
    misclassified_dir,
    exist_ok=True
)

wrong_indices = np.where(
    y_pred != y_true
)[0]

correct_predictions = np.sum(
    y_pred == y_true
)

wrong_predictions = len(
    wrong_indices
)

print(
    "Total test images:",
    len(y_true)
)

print(
    "Correct predictions:",
    correct_predictions
)

print(
    "Wrong predictions:",
    wrong_predictions
)


error_report_path = os.path.join(
    RESULTS_DIR,
    "error_analysis.txt"
)

with open(
    error_report_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "Brain Tumor CNN - Error Analysis\n"
    )

    f.write(
        "================================\n\n"
    )

    f.write(
        f"Total test images: {len(y_true)}\n"
    )

    f.write(
        f"Correct predictions: "
        f"{correct_predictions}\n"
    )

    f.write(
        f"Wrong predictions: "
        f"{wrong_predictions}\n\n"
    )


for number, index in enumerate(
    wrong_indices
):

    actual_class = label_encoder.classes_[
        y_true[index]
    ]

    predicted_class = label_encoder.classes_[
        y_pred[index]
    ]

    confidence = (
        y_pred_prob[index][y_pred[index]]
        * 100
    )

    print(
        f"\nImage {number + 1}"
    )

    print(
        "Actual:",
        actual_class
    )

    print(
        "Predicted:",
        predicted_class
    )

    print(
        f"Confidence: {confidence:.2f}%"
    )


    with open(
        error_report_path,
        "a",
        encoding="utf-8"
    ) as f:

        f.write(
            f"Image {number + 1}\n"
        )

        f.write(
            f"Test Index: {index}\n"
        )

        f.write(
            f"Actual: {actual_class}\n"
        )

        f.write(
            f"Predicted: {predicted_class}\n"
        )

        f.write(
            f"Confidence: {confidence:.2f}%\n"
        )

        f.write(
            "---------------------------------\n"
        )


    wrong_image = (
        X_test[index] * 255
    ).astype(np.uint8)

    wrong_image_rgb = cv.cvtColor(
        wrong_image,
        cv.COLOR_BGR2RGB
    )


    plt.figure(figsize=(6, 5))

    plt.imshow(
        wrong_image_rgb
    )

    plt.axis("off")

    plt.title(
        f"Actual: {actual_class}\n"
        f"Predicted: {predicted_class}\n"
        f"Confidence: {confidence:.2f}%"
    )

    plt.tight_layout()


    filename = (
        f"{number + 1:03d}_"
        f"actual_{actual_class}_"
        f"predicted_{predicted_class}.png"
    )

    plt.savefig(
        os.path.join(
            misclassified_dir,
            filename
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 24. ROC Curve and AUC
# ============================================================

print("\n========================================")
print("ROC-AUC ANALYSIS")
print("========================================")

y_true_binary = label_binarize(
    y_true,
    classes=np.arange(n_classes)
)

fpr = {}
tpr = {}
roc_auc = {}

for i in range(n_classes):

    fpr[i], tpr[i], _ = roc_curve(
        y_true_binary[:, i],
        y_pred_prob[:, i]
    )

    roc_auc[i] = auc(
        fpr[i],
        tpr[i]
    )


# Macro-average ROC

all_fpr = np.unique(
    np.concatenate(
        [
            fpr[i]
            for i in range(n_classes)
        ]
    )
)

mean_tpr = np.zeros_like(
    all_fpr
)

for i in range(n_classes):

    mean_tpr += np.interp(
        all_fpr,
        fpr[i],
        tpr[i]
    )

mean_tpr /= n_classes

macro_auc = auc(
    all_fpr,
    mean_tpr
)


# Plot

plt.figure(figsize=(8, 7))

for i in range(n_classes):

    plt.plot(
        fpr[i],
        tpr[i],
        label=(
            f"{label_encoder.classes_[i]} "
            f"(AUC = {roc_auc[i]:.3f})"
        )
    )


plt.plot(
    all_fpr,
    mean_tpr,
    linestyle="--",
    linewidth=2,
    label=(
        f"Macro-average "
        f"(AUC = {macro_auc:.3f})"
    )
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle=":"
)

plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)

plt.title(
    "ROC Curve - Brain Tumor Classification"
)

plt.legend(
    loc="lower right"
)

plt.grid()

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "roc_curve_auc.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# Save ROC results

with open(
    os.path.join(
        RESULTS_DIR,
        "roc_auc_results.txt"
    ),
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "Brain Tumor CNN - ROC-AUC Results\n"
    )

    f.write(
        "=================================\n\n"
    )

    for i in range(n_classes):

        f.write(
            f"{label_encoder.classes_[i]} "
            f"AUC: {roc_auc[i]:.4f}\n"
        )

    f.write(
        f"\nMacro-Average AUC: "
        f"{macro_auc:.4f}\n"
    )


# ============================================================
# 25. Precision / Recall / F1 Analysis
# ============================================================

precision_per_class = precision_score(
    y_true,
    y_pred,
    average=None,
    zero_division=0
)

recall_per_class = recall_score(
    y_true,
    y_pred,
    average=None,
    zero_division=0
)

f1_per_class = f1_score(
    y_true,
    y_pred,
    average=None,
    zero_division=0
)


macro_precision = precision_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)


weighted_precision = precision_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

weighted_recall = recall_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

weighted_f1 = f1_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)


# ============================================================
# 26. Class Analysis
# ============================================================

best_class_index = np.argmax(
    f1_per_class
)

worst_class_index = np.argmin(
    f1_per_class
)

best_class = label_encoder.classes_[
    best_class_index
]

worst_class = label_encoder.classes_[
    worst_class_index
]


# Most common confusion

cm_without_diagonal = cm.copy()

np.fill_diagonal(
    cm_without_diagonal,
    0
)

max_confusion = np.unravel_index(
    np.argmax(cm_without_diagonal),
    cm_without_diagonal.shape
)

actual_confused = label_encoder.classes_[
    max_confusion[0]
]

predicted_confused = label_encoder.classes_[
    max_confusion[1]
]

confusion_count = cm_without_diagonal[
    max_confusion
]


# ============================================================
# 27. Final Analysis File
# ============================================================

error_rate = (
    wrong_predictions /
    len(y_true)
)


final_analysis_path = os.path.join(
    RESULTS_DIR,
    "final_analysis.txt"
)


with open(
    final_analysis_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "========================================\n"
    )

    f.write(
        "BRAIN TUMOR CNN - FINAL ANALYSIS\n"
    )

    f.write(
        "========================================\n\n"
    )


    f.write(
        "GENERAL PERFORMANCE\n"
    )

    f.write(
        "-------------------\n"
    )

    f.write(
        f"Test Loss: {test_loss:.4f}\n"
    )

    f.write(
        f"Test Accuracy: {test_accuracy:.4f}\n"
    )

    f.write(
        f"Test Accuracy (%): "
        f"{test_accuracy * 100:.2f}%\n"
    )

    f.write(
        f"Total Test Images: {len(y_true)}\n"
    )

    f.write(
        f"Correct Predictions: "
        f"{correct_predictions}\n"
    )

    f.write(
        f"Wrong Predictions: "
        f"{wrong_predictions}\n"
    )

    f.write(
        f"Error Rate: "
        f"{error_rate * 100:.2f}%\n\n"
    )


    f.write(
        "PER-CLASS PERFORMANCE\n"
    )

    f.write(
        "---------------------\n"
    )

    for i, class_name in enumerate(
        label_encoder.classes_
    ):

        f.write(
            f"\n{class_name}\n"
        )

        f.write(
            f"Precision: "
            f"{precision_per_class[i]:.4f}\n"
        )

        f.write(
            f"Recall: "
            f"{recall_per_class[i]:.4f}\n"
        )

        f.write(
            f"F1-score: "
            f"{f1_per_class[i]:.4f}\n"
        )


    f.write(
        "\nAVERAGE PERFORMANCE\n"
    )

    f.write(
        "-------------------\n"
    )

    f.write(
        f"Macro Precision: "
        f"{macro_precision:.4f}\n"
    )

    f.write(
        f"Macro Recall: "
        f"{macro_recall:.4f}\n"
    )

    f.write(
        f"Macro F1-score: "
        f"{macro_f1:.4f}\n"
    )

    f.write(
        f"Weighted Precision: "
        f"{weighted_precision:.4f}\n"
    )

    f.write(
        f"Weighted Recall: "
        f"{weighted_recall:.4f}\n"
    )

    f.write(
        f"Weighted F1-score: "
        f"{weighted_f1:.4f}\n\n"
    )


    f.write(
        "ROC-AUC RESULTS\n"
    )

    f.write(
        "---------------\n"
    )

    for i, class_name in enumerate(
        label_encoder.classes_
    ):

        f.write(
            f"{class_name} AUC: "
            f"{roc_auc[i]:.4f}\n"
        )

    f.write(
        f"\nMacro-Average AUC: "
        f"{macro_auc:.4f}\n\n"
    )


    f.write(
        "CLASS ANALYSIS\n"
    )

    f.write(
        "--------------\n"
    )

    f.write(
        f"Best Class: {best_class}\n"
    )

    f.write(
        f"Best Class F1-score: "
        f"{f1_per_class[best_class_index]:.4f}\n\n"
    )

    f.write(
        f"Weakest Class: {worst_class}\n"
    )

    f.write(
        f"Weakest Class F1-score: "
        f"{f1_per_class[worst_class_index]:.4f}\n\n"
    )


    f.write(
        "ERROR PATTERN\n"
    )

    f.write(
        "-------------\n"
    )

    f.write(
        f"Most Common Confusion: "
        f"{actual_confused} -> "
        f"{predicted_confused}\n"
    )

    f.write(
        f"Number of Cases: "
        f"{confusion_count}\n"
    )


# ============================================================
# 28. Prediction on an Unseen MRI
# ============================================================

sample_class = "meningioma"

sample_folder = os.path.join(
    TEST_PATH,
    sample_class
)

sample_files = [
    file
    for file in os.listdir(sample_folder)
    if os.path.isfile(
        os.path.join(sample_folder, file)
    )
]

if len(sample_files) == 0:

    print(
        "\nNo images found for sample prediction."
    )

    image = None

else:

    sample_filename = sample_files[0]

    image_path = os.path.join(
        sample_folder,
        sample_filename
    )

    image = cv.imread(
        image_path
    )


# ============================================================
# 29. Prediction
# ============================================================

if image is not None:

    image_resized = cv.resize(
        image,
        (IMG_SIZE, IMG_SIZE)
    )

    image_display = cv.cvtColor(
        image_resized,
        cv.COLOR_BGR2RGB
    )

    image_normalized = (
        image_resized.astype("float32")
        / 255.0
    )

    image_input = np.expand_dims(
        image_normalized,
        axis=0
    )


    prediction = model.predict(
        image_input,
        verbose=0
    )


    predicted_index = np.argmax(
        prediction[0]
    )

    predicted_class = label_encoder.classes_[
        predicted_index
    ]

    probabilities = prediction[0] * 100

    confidence = probabilities[
        predicted_index
    ]


    print("\n========================================")
    print("NEW MRI PREDICTION")
    print("========================================")

    for class_name, probability in zip(
        label_encoder.classes_,
        probabilities
    ):

        print(
            f"{class_name}: "
            f"{probability:.2f}%"
        )

    print(
        "\nTrue Class:",
        sample_class
    )

    print(
        "Predicted Class:",
        predicted_class
    )

    print(
        f"Confidence: "
        f"{confidence:.2f}%"
    )


    # Save prediction text

    with open(
        os.path.join(
            RESULTS_DIR,
            "new_mri_prediction.txt"
        ),
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "Brain Tumor MRI Prediction\n"
        )

        f.write(
            "===========================\n\n"
        )

        f.write(
            f"True Class: "
            f"{sample_class}\n\n"
        )

        for class_name, probability in zip(
            label_encoder.classes_,
            probabilities
        ):

            f.write(
                f"{class_name}: "
                f"{probability:.2f}%\n"
            )

        f.write(
            f"\nPredicted Class: "
            f"{predicted_class}\n"
        )

        f.write(
            f"Confidence: "
            f"{confidence:.2f}%\n"
        )


    # Prediction figure

    plt.figure(
        figsize=(12, 5)
    )


    plt.subplot(
        1,
        2,
        1
    )

    plt.imshow(
        image_display
    )

    plt.axis("off")

    plt.title(
        f"True: {sample_class}\n"
        f"Predicted: {predicted_class}"
    )


    plt.subplot(
        1,
        2,
        2
    )

    bars = plt.bar(
        label_encoder.classes_,
        probabilities
    )

    plt.ylabel(
        "Probability (%)"
    )

    plt.xlabel(
        "Class"
    )

    plt.title(
        "Prediction Probabilities"
    )

    plt.ylim(
        0,
        100
    )


    for bar, probability in zip(
        bars,
        probabilities
    ):

        plt.text(
            bar.get_x()
            + bar.get_width() / 2,

            bar.get_height() + 1,

            f"{probability:.2f}%",

            ha="center"
        )


    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "new_mri_prediction.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()


# ============================================================
# 30. Grad-CAM
# ============================================================

LAST_CONV_LAYER = "last_conv"


def make_gradcam_heatmap(
    image_input,
    model,
    last_conv_layer_name
):

    grad_model = tf.keras.models.Model(

        inputs=model.inputs,

        outputs=[
            model.get_layer(
                last_conv_layer_name
            ).output,

            model.output
        ]
    )


    with tf.GradientTape() as tape:

        conv_outputs, predictions = (
            grad_model(image_input)
        )

        predicted_index = tf.argmax(
            predictions[0]
        )

        predicted_score = predictions[
            :,
            predicted_index
        ]


    grads = tape.gradient(
        predicted_score,
        conv_outputs
    )


    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )


    conv_outputs = conv_outputs[0]


    heatmap = (
        conv_outputs
        @ pooled_grads[..., tf.newaxis]
    )


    heatmap = tf.squeeze(
        heatmap
    )


    heatmap = tf.maximum(
        heatmap,
        0
    )


    heatmap = (
        heatmap
        /
        (
            tf.reduce_max(heatmap)
            + tf.keras.backend.epsilon()
        )
    )


    return heatmap.numpy()


# ============================================================
# 31. Generate Grad-CAM
# ============================================================

if image is not None:

    heatmap = make_gradcam_heatmap(
        image_input,
        model,
        LAST_CONV_LAYER
    )


    heatmap_resized = cv.resize(
        heatmap,
        (IMG_SIZE, IMG_SIZE)
    )


    heatmap_uint8 = np.uint8(
        255 * heatmap_resized
    )


    heatmap_color = cv.applyColorMap(
        heatmap_uint8,
        cv.COLORMAP_JET
    )


    heatmap_color = cv.cvtColor(
        heatmap_color,
        cv.COLOR_BGR2RGB
    )


    overlay = (
        heatmap_color * 0.4
        +
        image_display * 0.6
    ).astype(np.uint8)


    plt.figure(
        figsize=(15, 5)
    )


    plt.subplot(
        1,
        3,
        1
    )

    plt.imshow(
        image_display
    )

    plt.axis("off")

    plt.title(
        "Original MRI"
    )


    plt.subplot(
        1,
        3,
        2
    )

    plt.imshow(
        heatmap_resized,
        cmap="jet"
    )

    plt.axis("off")

    plt.title(
        "Grad-CAM Heatmap"
    )


    plt.subplot(
        1,
        3,
        3
    )

    plt.imshow(
        overlay
    )

    plt.axis("off")

    plt.title(
        "MRI + Grad-CAM"
    )


    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "gradcam_result.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()


# ============================================================
# 32. Final Results Summary
# ============================================================

final_results_path = os.path.join(
    RESULTS_DIR,
    "final_results.txt"
)


with open(
    final_results_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "========================================\n"
    )

    f.write(
        "BRAIN TUMOR CLASSIFICATION USING CNN\n"
    )

    f.write(
        "FINAL RESULTS\n"
    )

    f.write(
        "========================================\n\n"
    )


    f.write(
        f"Number of Classes: "
        f"{n_classes}\n"
    )

    f.write(
        f"Classes: "
        f"{', '.join(label_encoder.classes_)}\n\n"
    )


    f.write(
        f"Training Samples: "
        f"{len(X_train)}\n"
    )

    f.write(
        f"Validation Samples: "
        f"{len(X_val)}\n"
    )

    f.write(
        f"Test Samples: "
        f"{len(X_test)}\n\n"
    )


    f.write(
        f"Test Loss: "
        f"{test_loss:.4f}\n"
    )

    f.write(
        f"Test Accuracy: "
        f"{test_accuracy:.4f}\n"
    )

    f.write(
        f"Test Accuracy (%): "
        f"{test_accuracy * 100:.2f}%\n\n"
    )


    f.write(
        f"Macro Precision: "
        f"{macro_precision:.4f}\n"
    )

    f.write(
        f"Macro Recall: "
        f"{macro_recall:.4f}\n"
    )

    f.write(
        f"Macro F1: "
        f"{macro_f1:.4f}\n"
    )

    f.write(
        f"Macro AUC: "
        f"{macro_auc:.4f}\n\n"
    )


    f.write(
        "Classification Report\n"
    )

    f.write(
        "---------------------\n"
    )

    f.write(
        report
    )


# ============================================================
# 33. Finished
# ============================================================

print("\n========================================")
print("PROJECT COMPLETED")
print("========================================")

print(
    "Results folder:",
    os.path.abspath(RESULTS_DIR)
)

print(
    "Models folder:",
    os.path.abspath(MODELS_DIR)
)

print(
    "\nCNN Brain Tumor Classification completed successfully!"
)