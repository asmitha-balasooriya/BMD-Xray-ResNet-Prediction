import os
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

# ML / DL
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, Concatenate
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import Callback
from sklearn.model_selection import train_test_split
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_curve, auc, precision_recall_curve)
from sklearn.preprocessing import StandardScaler

# For reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ---- Config ----
IMAGE_DIR = "X-rays"
IMG_SIZE = (64, 64)
FLATTENED = IMG_SIZE[0] * IMG_SIZE[1]
TEST_SIZE = 0.20
EPOCHS = 75  # increased for parity with CNN
BATCH_SIZE = 32
REF_BMD = 0.86
REF_SD = 0.12

# ---- Load or use existing merged dataframe ----
if 'train_df' not in globals():
    meta_path = 'train.csv'
    gt_path = 'train_groundtruth_BMD_only.csv'
    meta = pd.read_csv(meta_path)
    gt = pd.read_csv(gt_path)
    train_df = pd.merge(meta, gt, on='image')

# --- Cleaning and Feature Engineering ---
if 'interview_age' in train_df.columns:
    train_df = train_df.rename(columns={'interview_age': 'age_years'})
elif 'interview_age_x' in train_df.columns:
    train_df = train_df.rename(columns={'interview_age_x': 'age_years'})
elif 'interview_age_y' in train_df.columns and 'age_years' not in train_df.columns:
    train_df = train_df.rename(columns={'interview_age_y': 'age_years'})

if 'Gender' not in train_df.columns:
    if 'Gender_x' in train_df.columns:
        train_df = train_df.rename(columns={'Gender_x': 'Gender'})
    elif 'Gender_y' in train_df.columns:
        train_df = train_df.rename(columns={'Gender_y': 'Gender'})

required_cols = ['image', 'age_years', 'Gender', 'BMD']
train_df = train_df[required_cols].dropna().reset_index(drop=True)

if train_df['age_years'].max() > 120:
    train_df['age_years'] /= 12.0

train_df['Gender_enc'] = train_df['Gender'].map({'M': 0, 'F': 1}).fillna(0).astype(int)
train_df['T_score'] = (train_df['BMD'].astype(float) - REF_BMD) / REF_SD
train_df['BMD_class'] = (train_df['T_score'] < -1.0).astype(int)

print("Class distribution:")
print(train_df['BMD_class'].value_counts())

# ---- Load images ----
def load_and_preprocess_image(fname, image_dir=IMAGE_DIR, size=IMG_SIZE):
    path = os.path.join(image_dir, fname)
    if not os.path.exists(path): return None
    img = Image.open(path).convert('L').resize(size)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr

images, meta_list, bmd_vals, classes = [], [], [], []
for _, row in train_df.iterrows():
    arr = load_and_preprocess_image(row['image'])
    if arr is None: continue
    images.append(arr.flatten())
    meta_list.append([row['age_years'], row['Gender_enc']])
    bmd_vals.append(float(row['BMD']))
    classes.append(int(row['BMD_class']))

X_img = np.vstack(images)
X_meta = np.array(meta_list)
y_bmd = np.array(bmd_vals)
y_class = np.array(classes)

X_img_train, X_img_test, X_meta_train, X_meta_test, y_bmd_train, y_bmd_test, y_class_train, y_class_test = train_test_split(
    X_img, X_meta, y_bmd, y_class, test_size=TEST_SIZE, random_state=SEED, stratify=y_class)

meta_scaler = StandardScaler()
X_meta_train_scaled = meta_scaler.fit_transform(X_meta_train)
X_meta_test_scaled = meta_scaler.transform(X_meta_test)

bmd_scaler = StandardScaler()
y_bmd_train_scaled = bmd_scaler.fit_transform(y_bmd_train.reshape(-1, 1)).ravel()
y_bmd_test_scaled = bmd_scaler.transform(y_bmd_test.reshape(-1, 1)).ravel()

# ---- Model ----
img_input = Input(shape=(FLATTENED,))
x = Dense(256, activation='relu')(img_input)
x = Dense(128, activation='relu')(x)

meta_input = Input(shape=(X_meta_train_scaled.shape[1],))
m = Dense(16, activation='relu')(meta_input)

merged = Concatenate()([x, m])
z = Dense(64, activation='relu')(merged)

bmd_output = Dense(1, activation='linear', name='bmd_output')(z)
class_output = Dense(1, activation='sigmoid', name='class_output')(z)

model = Model(inputs=[img_input, meta_input], outputs=[bmd_output, class_output])
model.compile(
    optimizer='adam',
    loss={'bmd_output': 'mse', 'class_output': 'binary_crossentropy'},
    loss_weights={'bmd_output': 1.0, 'class_output': 1.0},
    metrics={'bmd_output': ['mae'], 'class_output': ['accuracy']}
)

# ---- Class weights ----
class_counts = pd.Series(y_class_train).value_counts()
n_samples = len(y_class_train)
weights = n_samples / (2 * class_counts.sort_index().values)
class_weight_dict = {0: weights[0], 1: weights[1]}
sample_weights_class = np.array([class_weight_dict[c] for c in y_class_train])
sample_weight_list = [np.ones(len(y_bmd_train_scaled)), sample_weights_class]

# ---- Custom Callback ----
class MetricsCallback(Callback):
    def __init__(self, val_data):
        super().__init__()
        self.X_val, self.y_val_bmd, self.y_val_class = val_data
        self.best_f1 = -1
        self.best_acc = -1
        self.history = []

    def on_epoch_end(self, epoch, logs=None):
        pred_bmd_scaled, pred_prob = self.model.predict(self.X_val, verbose=0)
        pred_bmd = bmd_scaler.inverse_transform(pred_bmd_scaled).ravel()
        pred_class = (pred_prob.ravel() >= 0.5).astype(int)

        mse_val = mean_squared_error(y_bmd_test, pred_bmd)
        mae_val = mean_absolute_error(y_bmd_test, pred_bmd)
        r2_val = r2_score(y_bmd_test, pred_bmd)
        acc = accuracy_score(y_class_test, pred_class)
        prec = precision_score(y_class_test, pred_class, zero_division=0)
        rec = recall_score(y_class_test, pred_class, zero_division=0)
        f1 = f1_score(y_class_test, pred_class, zero_division=0)

        print(f"Epoch {epoch+1}: Val_MSE={mse_val:.4f}, R2={r2_val:.3f}, Acc={acc:.3f}, Prec={prec:.3f}, Rec={rec:.3f}, F1={f1:.3f}")

        if (f1 > self.best_f1) or (f1 == self.best_f1 and acc > self.best_acc):
            self.best_f1, self.best_acc = f1, acc
            model.save("best_ann_model_v5.keras")   # <-- changed extension
            print(f"-> New best model saved (F1={f1:.3f}, Acc={acc:.3f})")

        self.history.append((epoch, mse_val, mae_val, r2_val, acc, prec, rec, f1))

metrics_callback = MetricsCallback(val_data=([X_img_test, X_meta_test_scaled], y_bmd_test_scaled, y_class_test))

# ---- Train ----
history = model.fit([X_img_train, X_meta_train_scaled],
                    [y_bmd_train_scaled, y_class_train],
                    validation_split=0.1,
                    epochs=EPOCHS,
                    batch_size=BATCH_SIZE,
                    sample_weight=sample_weight_list,
                    callbacks=[metrics_callback],
                    verbose=2)

# ---- Evaluation ----
best_model = tf.keras.models.load_model("best_ann_model_v5.keras")
pred_bmd_scaled, pred_prob = best_model.predict([X_img_test, X_meta_test_scaled])
pred_bmd = bmd_scaler.inverse_transform(pred_bmd_scaled).ravel()
pred_class = (pred_prob.ravel() >= 0.5).astype(int)

mse_val = mean_squared_error(y_bmd_test, pred_bmd)
mae_val = mean_absolute_error(y_bmd_test, pred_bmd)
r2_val = r2_score(y_bmd_test, pred_bmd)
acc = accuracy_score(y_class_test, pred_class)
prec = precision_score(y_class_test, pred_class, zero_division=0)
rec = recall_score(y_class_test, pred_class, zero_division=0)
f1 = f1_score(y_class_test, pred_class, zero_division=0)
cm = confusion_matrix(y_class_test, pred_class)

print("\n=== Final Best Model (ANN - v5) ===")
print(f"Regression: MSE={mse_val:.4f}, MAE={mae_val:.4f}, R2={r2_val:.3f}")
print(f"Classification: Acc={acc:.3f}, Prec={prec:.3f}, Rec={rec:.3f}, F1={f1:.3f}")
print("Confusion Matrix:\n", cm)

# ---- Plots ----
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal','Low'], yticklabels=['Normal','Low'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix (ANN v5)')
plt.tight_layout()
plt.show()

# ROC Curve
fpr, tpr, _ = roc_curve(y_class_test, pred_prob)
roc_auc = auc(fpr, tpr)
plt.figure()
plt.plot(fpr, tpr, label=f'ROC curve (AUC = {roc_auc:.3f})')
plt.plot([0,1], [0,1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve (ANN v5)')
plt.legend()
plt.show()

# Precision-Recall Curve
precisions, recalls, _ = precision_recall_curve(y_class_test, pred_prob)
plt.figure()
plt.plot(recalls, precisions)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve (ANN v5)')
plt.show()

# Regression Residuals
residuals = y_bmd_test - pred_bmd
plt.figure()
sns.histplot(residuals, bins=30, kde=True)
plt.title("Regression Residual Distribution (ANN v5)")
plt.xlabel("Prediction Error (True - Predicted BMD)")
plt.show()

# Learning Curves
hist_df = pd.DataFrame(metrics_callback.history, columns=['Epoch','MSE','MAE','R2','Acc','Prec','Rec','F1'])
plt.figure(figsize=(8,5))
plt.plot(hist_df['Epoch'], hist_df['Acc'], label='Accuracy')
plt.plot(hist_df['Epoch'], hist_df['F1'], label='F1 Score')
plt.xlabel('Epoch')
plt.ylabel('Score')
plt.title('Learning Curve (ANN v5)')
plt.legend()
plt.show()

# Predicted vs Actual BMD Scatter Plot
plt.figure(figsize=(6,6))
plt.scatter(y_bmd_test, pred_bmd, alpha=0.6, edgecolors='k')
plt.plot([y_bmd_test.min(), y_bmd_test.max()],
         [y_bmd_test.min(), y_bmd_test.max()],
         'r--', label='Perfect Prediction (y = x)')
plt.xlabel('Actual BMD')
plt.ylabel('Predicted BMD')
plt.title('Predicted vs Actual BMD (ANN v5)')
plt.legend()
plt.tight_layout()
plt.show()

# ---- Summary Table ----
summary = pd.DataFrame([{
    'Model': 'ANN (MLP - Improved v5)',
    'Best F1': round(f1, 3),
    'Accuracy': round(acc, 3),
    'Precision': round(prec, 3),
    'Recall': round(rec, 3),
    'MSE': round(mse_val, 4),
    'MAE': round(mae_val, 4),
    'R2': round(r2_val, 3),
    'ROC_AUC': round(roc_auc, 3)
}])
print("\n=== Best Model Summary ===")
display(summary)
summary.to_csv("ann_v5_summary.csv", index=False)

