# ResNet34 + better head + mixup + discriminative LR
import os, time
import numpy as np
import pandas as pd
from copy import deepcopy
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_absolute_error, r2_score, confusion_matrix, ConfusionMatrixDisplay, mean_squared_error, roc_curve, auc, precision_recall_curve

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

# -------------------------
# Config
# -------------------------
DATA_DIR = "./"
IMG_DIR = os.path.join(DATA_DIR, "X-rays")    

TRAIN_CSV = os.path.join(DATA_DIR, "train_groundtruth_BMD_only.csv")
VAL_CSV = os.path.join(DATA_DIR, "val_groundtruth_BMD_only.csv")
TEST_CSV = os.path.join(DATA_DIR, "test_public.csv")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

# Hyperparams
BATCH_SIZE = 16
NUM_WORKERS = 0
STAGE1_EPOCHS = 12
STAGE2_EPOCHS = 63
LAMBDA_REG_STAGE1 = 1.0
LAMBDA_REG_STAGE2 = 3.0
BASE_LR_HEAD = 1e-3
LR_LAYER2 = 2e-5
LR_LAYER3 = 5e-5
LR_LAYER4 = 1e-4
WEIGHT_DECAY = 1e-5
MIXUP_PROB = 0.3    # probability to apply mixup per batch
MIXUP_ALPHA = 0.2

# -------------------------
# Load CSVs
# -------------------------
train_df = pd.read_csv(TRAIN_CSV)
val_df = pd.read_csv(VAL_CSV)
test_df = pd.read_csv(TEST_CSV)
print("Samples: train", len(train_df), "val", len(val_df), "test", len(test_df))

# -------------------------
# Preprocessing
# -------------------------
# Encode gender
le = LabelEncoder()
for df in [train_df, val_df, test_df]:
    df["Gender"] = le.fit_transform(df["Gender"].astype(str))

# Scale age using train stats
age_scaler = StandardScaler()
train_df["interview_age"] = age_scaler.fit_transform(train_df[["interview_age"]])
val_df["interview_age"] = age_scaler.transform(val_df[["interview_age"]])
test_df["interview_age"] = age_scaler.transform(test_df[["interview_age"]])

# Scale BMD using z-score (StandardScaler)
bmd_scaler = StandardScaler()
train_df["BMD_scaled"] = bmd_scaler.fit_transform(train_df[["BMD"]])
val_df["BMD_scaled"] = bmd_scaler.transform(val_df[["BMD"]])

# Classification label: low if below median of train BMD
bmd_threshold = train_df["BMD"].median()
train_df["predicted_class"] = (train_df["BMD"] < bmd_threshold).astype(int)
val_df["predicted_class"] = (val_df["BMD"] < bmd_threshold).astype(int)

# -------------------------
# Dataset & transforms
# -------------------------
train_tfms = transforms.Compose([
    transforms.RandomResizedCrop(128, scale=(0.9, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.08, contrast=0.08),
    transforms.RandomApply([transforms.GaussianBlur(3)], p=0.25),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
val_tfms = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

class BMD_Dataset(Dataset):
    def __init__(self, df, img_dir, transform=None, train=True, use_scaled_regression=True):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        self.train = train
        self.use_scaled_regression = use_scaled_regression

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, str(row["image"]))
        image = Image.open(img_path).convert("RGB")
        if self.transform: image = self.transform(image)
        age = torch.tensor(row["interview_age"], dtype=torch.float32)
        gender = torch.tensor(row["Gender"], dtype=torch.float32)
        img_name = row["image"]
        if self.train:
            cls = torch.tensor(row["predicted_class"], dtype=torch.long)
            bmd = torch.tensor(row["BMD_scaled"] if self.use_scaled_regression else row["BMD"], dtype=torch.float32)
            return image, age, gender, cls, bmd, img_name
        else:
            return image, age, gender, img_name

train_dataset = BMD_Dataset(train_df, IMG_DIR, train_tfms, train=True, use_scaled_regression=True)
val_dataset = BMD_Dataset(val_df, IMG_DIR, val_tfms, train=True, use_scaled_regression=True)

class_counts = train_df["predicted_class"].value_counts().to_dict()
print("Train class counts:", class_counts)
weights = [1.0 / class_counts[c] for c in train_df["predicted_class"]]
sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler, num_workers=NUM_WORKERS)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

# -------------------------
# Model (ResNet34 backbone, improved fusion head)
# -------------------------
class MultiTaskResNet34(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        base = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        # freeze all initially
        for p in base.parameters(): p.requires_grad = False
        in_feat = base.fc.in_features
        base.fc = nn.Identity()
        self.cnn = base

        self.meta = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(),
            nn.Dropout(0.12)
        )

        # Two-stage fusion head (deeper)
        self.fusion = nn.Sequential(
            nn.Linear(in_feat + 32, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.25)
        )

        self.class_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 2)
        )

        self.reg_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1)
        )

    def forward(self, img, age, gender):
        img_feat = self.cnn(img)              # (batch, in_feat)
        meta_feat = self.meta(torch.stack([age, gender], dim=1))
        x = torch.cat([img_feat, meta_feat], dim=1)
        x = self.fusion(x)
        cls = self.class_head(x)
        reg = self.reg_head(x).squeeze(1)
        return cls, reg

model = MultiTaskResNet34(pretrained=True).to(DEVICE)
print(model)

# -------------------------
# Losses, MixUp util, metrics
# -------------------------
cls_counts_arr = np.array([class_counts.get(0,1), class_counts.get(1,1)], dtype=np.float32)
cls_weights = (1.0 / cls_counts_arr)
cls_weights = (cls_weights / cls_weights.sum()) * 2.0
cls_weights = torch.tensor(cls_weights, dtype=torch.float32).to(DEVICE)

criterion_cls = nn.CrossEntropyLoss(weight=cls_weights)
criterion_reg = nn.L1Loss()    # uses scaled BMD targets internally

def mixup_data(x, y_cls, y_reg, alpha=MIXUP_ALPHA):
    '''returns mixed inputs, pairs of targets and lambda'''
    if alpha <= 0:
        return x, y_cls, y_reg, 1.0, None, None
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a_cls, y_b_cls = y_cls, y_cls[index]
    y_a_reg, y_b_reg = y_reg, y_reg[index]
    return mixed_x, y_a_cls, y_b_cls, lam, y_a_reg, y_b_reg

# validation helper that returns denormalized metrics
def validate(model, loader, lambda_reg, use_scaled=True):
    model.eval()
    cls_losses, reg_losses = [], []
    y_true, y_pred, y_prob = [], [], []
    reg_true_scaled, reg_pred_scaled = [], []
    all_img_names = []
    with torch.no_grad():
        for imgs, ages, genders, cls, bmd, img_names in loader:
            imgs = imgs.to(DEVICE); ages = ages.to(DEVICE); genders = genders.to(DEVICE)
            cls_batch = cls.to(DEVICE); bmd = bmd.to(DEVICE)
            out_cls, out_reg = model(imgs, ages, genders)
            cls_losses.append(criterion_cls(out_cls, cls_batch).item())
            reg_losses.append(criterion_reg(out_reg, bmd).item())
            preds = out_cls.argmax(dim=1).cpu().numpy()
            probs = torch.softmax(out_cls, dim=1)[:,1].cpu().numpy()
            y_pred.extend(preds)
            y_true.extend(cls_batch.cpu().numpy())
            y_prob.extend(probs)
            reg_pred_scaled.extend(out_reg.cpu().numpy())
            reg_true_scaled.extend(bmd.cpu().numpy())
            all_img_names.extend(img_names)

    if use_scaled:
        reg_true = bmd_scaler.inverse_transform(np.array(reg_true_scaled).reshape(-1,1)).flatten()
        reg_pred = bmd_scaler.inverse_transform(np.array(reg_pred_scaled).reshape(-1,1)).flatten()
    else:
        reg_true = np.array(reg_true_scaled).flatten()
        reg_pred = np.array(reg_pred_scaled).flatten()

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    r2 = r2_score(reg_true, reg_pred)
    mae = mean_absolute_error(reg_true, reg_pred)
    mse = mean_squared_error(reg_true, reg_pred)
    rmse = np.sqrt(mse)
    val_loss = np.mean(cls_losses) + lambda_reg * np.mean(reg_losses)
    cm = confusion_matrix(y_true, y_pred)
    return {"val_loss": val_loss, "acc": acc, "prec": prec, "rec": rec, "f1": f1, "r2": r2, "mae": mae, "mse": mse, "rmse": rmse, "cm": cm,
            "reg_true": reg_true, "reg_pred": reg_pred, "y_true": np.array(y_true), "y_prob": np.array(y_prob), "img_names": all_img_names}

# -------------------------
# Training regime: stage1 (heads) then stage2 (unfreeze layer2..4)
# -------------------------
# Stage1: freeze cnn, train heads
for n,p in model.named_parameters():
    if "cnn" in n:
        p.requires_grad = False
    else:
        p.requires_grad = True

optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=BASE_LR_HEAD, weight_decay=WEIGHT_DECAY)
scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)

history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": [], "val_r2": [], "val_mae": []}
# Tracking best F1 score
best_f1 = -1e9
best_acc = -1
best_state = None

print("\n=== Stage 1: training heads only ===")
for epoch in range(STAGE1_EPOCHS):
    model.train()
    epoch_loss = 0.0
    t0 = time.time()
    for imgs, ages, genders, cls, bmd, _ in train_loader:
        imgs = imgs.to(DEVICE); ages = ages.to(DEVICE); genders = genders.to(DEVICE)
        cls = cls.to(DEVICE); bmd = bmd.to(DEVICE)
        # MixUp sometimes
        if (np.random.rand() < MIXUP_PROB):
            mixed_x, y_a_cls, y_b_cls, lam, y_a_reg, y_b_reg = mixup_data(imgs, cls, bmd, MIXUP_ALPHA)
            mixed_x = mixed_x.to(DEVICE)
            out_cls, out_reg = model(mixed_x, ages, genders)
            loss_cls = lam * criterion_cls(out_cls, y_a_cls.to(DEVICE)) + (1 - lam) * criterion_cls(out_cls, y_b_cls.to(DEVICE))
            loss_reg = lam * criterion_reg(out_reg, y_a_reg.to(DEVICE)) + (1 - lam) * criterion_reg(out_reg, y_b_reg.to(DEVICE))
        else:
            out_cls, out_reg = model(imgs, ages, genders)
            loss_cls = criterion_cls(out_cls, cls)
            loss_reg = criterion_reg(out_reg, bmd)
        loss = loss_cls + LAMBDA_REG_STAGE1 * loss_reg
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        epoch_loss += loss.item()
    val_metrics = validate(model, val_loader, LAMBDA_REG_STAGE1, use_scaled=True)
    scheduler.step(val_metrics["val_loss"])
    history["train_loss"].append(epoch_loss / len(train_loader))
    history["val_loss"].append(val_metrics["val_loss"])
    history["val_acc"].append(val_metrics["acc"])
    history["val_f1"].append(val_metrics["f1"])
    history["val_r2"].append(val_metrics["r2"])
    history["val_mae"].append(val_metrics["mae"])
    print(f"Stage1 Epoch {epoch+1}/{STAGE1_EPOCHS} | train_loss {epoch_loss/len(train_loader):.4f} | Val Acc {val_metrics['acc']:.3f} | Prec {val_metrics['prec']:.3f} | Rec {val_metrics['rec']:.3f} | F1 {val_metrics['f1']:.3f} | R2 {val_metrics['r2']:.4f} | MAE {val_metrics['mae']:.4f} | MSE {val_metrics['mse']:.4f} | RMSE {val_metrics['rmse']:.4f} | time {time.time()-t0:.1f}s")

# Stage2: unfreeze layer2, layer3, layer4; discriminative LR
print("\n=== Stage 2: unfreeze layer2..4 & fine-tune ===")
for name, p in model.cnn.named_parameters():
    # unfreeze layer2..layer4 parameters
    if name.startswith("layer2") or name.startswith("layer3") or name.startswith("layer4"):
        p.requires_grad = True
    else:
        p.requires_grad = False

# build param groups
param_groups = [
    {'params': [p for n,p in model.named_parameters() if 'layer2' in n and p.requires_grad], 'lr': LR_LAYER2},
    {'params': [p for n,p in model.named_parameters() if 'layer3' in n and p.requires_grad], 'lr': LR_LAYER3},
    {'params': [p for n,p in model.named_parameters() if 'layer4' in n and p.requires_grad], 'lr': LR_LAYER4},
    {'params': [p for n,p in model.named_parameters() if 'cnn' not in n and p.requires_grad], 'lr': BASE_LR_HEAD}
]
# remove empty groups
param_groups = [g for g in param_groups if len(g['params'])>0]
optimizer = optim.Adam(param_groups, weight_decay=WEIGHT_DECAY)
scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=4, factor=0.5)

for epoch in range(STAGE2_EPOCHS):
    model.train()
    epoch_loss = 0.0
    t0 = time.time()
    for imgs, ages, genders, cls, bmd, _ in train_loader:
        imgs = imgs.to(DEVICE); ages = ages.to(DEVICE); genders = genders.to(DEVICE)
        cls = cls.to(DEVICE); bmd = bmd.to(DEVICE)
        # MixUp sometimes
        if (np.random.rand() < MIXUP_PROB):
            mixed_x, y_a_cls, y_b_cls, lam, y_a_reg, y_b_reg = mixup_data(imgs, cls, bmd, MIXUP_ALPHA)
            mixed_x = mixed_x.to(DEVICE)
            out_cls, out_reg = model(mixed_x, ages, genders)
            loss_cls = lam * criterion_cls(out_cls, y_a_cls.to(DEVICE)) + (1 - lam) * criterion_cls(out_cls, y_b_cls.to(DEVICE))
            loss_reg = lam * criterion_reg(out_reg, y_a_reg.to(DEVICE)) + (1 - lam) * criterion_reg(out_reg, y_b_reg.to(DEVICE))
        else:
            out_cls, out_reg = model(imgs, ages, genders)
            loss_cls = criterion_cls(out_cls, cls)
            loss_reg = criterion_reg(out_reg, bmd)
        loss = loss_cls + LAMBDA_REG_STAGE2 * loss_reg
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        epoch_loss += loss.item()
    val_metrics = validate(model, val_loader, LAMBDA_REG_STAGE2, use_scaled=True)
    scheduler.step(val_metrics["val_loss"])
    history["train_loss"].append(epoch_loss / len(train_loader))
    history["val_loss"].append(val_metrics["val_loss"])
    history["val_acc"].append(val_metrics["acc"])
    history["val_f1"].append(val_metrics["f1"])
    history["val_r2"].append(val_metrics["r2"])
    history["val_mae"].append(val_metrics["mae"])
    print(f"Stage2 Epoch {epoch+1}/{STAGE2_EPOCHS} | train_loss {epoch_loss/len(train_loader):.4f} | Val Acc {val_metrics['acc']:.3f} | Prec {val_metrics['prec']:.3f} | Rec {val_metrics['rec']:.3f} | F1 {val_metrics['f1']:.3f} | R2 {val_metrics['r2']:.4f} | MAE {val_metrics['mae']:.4f} | MSE {val_metrics['mse']:.4f} | RMSE {val_metrics['rmse']:.4f} | time {time.time()-t0:.1f}s")
    if val_metrics["f1"] > best_f1 or (val_metrics["f1"] == best_f1 and val_metrics["acc"] > best_acc):
        best_f1 = val_metrics["f1"]
        best_acc = val_metrics["acc"]
        best_state = deepcopy(model.state_dict())
        print("  -> New best (stage2) by F1 saved")

print("\nTraining finished. Best val F1 (denorm):", best_f1)

if best_state is None:
    best_state = deepcopy(model.state_dict())
torch.save(best_state, "best_multitask_resnet34_v1.pth")
print("Saved best model to best_multitask_resnet34_v1.pth")

# -------------------------
# Plots
# -------------------------
epochs = list(range(1, len(history["train_loss"])+1))
plt.figure(figsize=(12,4))
plt.subplot(1,3,1)
plt.plot(epochs, history["train_loss"], label="train_loss")
plt.plot(epochs, history["val_loss"], label="val_loss")
plt.xlabel("Epoch"); plt.title("Loss"); plt.legend()
plt.subplot(1,3,2)
plt.plot(epochs, history["val_f1"], label="val_f1")
plt.xlabel("Epoch"); plt.title("Val F1"); plt.legend()
plt.subplot(1,3,3)
plt.plot(epochs, history["val_r2"], label="val_r2")
plt.xlabel("Epoch"); plt.title("Val R2 (denorm)"); plt.legend()
plt.tight_layout()
plt.show()

# Load best model and get metrics
model.load_state_dict(best_state)
best_metrics = validate(model, val_loader, LAMBDA_REG_STAGE2, use_scaled=True)

# Confusion matrix
cm = best_metrics["cm"]
ConfusionMatrixDisplay(cm).plot(cmap="Blues")
plt.title("Confusion Matrix (best model)")
plt.show()

# ROC Curve
fpr, tpr, _ = roc_curve(best_metrics["y_true"], best_metrics["y_prob"])
roc_auc = auc(fpr, tpr)
plt.figure()
plt.plot(fpr, tpr, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc='lower right')
plt.show()

# Precision-Recall Curve
precision, recall, _ = precision_recall_curve(best_metrics["y_true"], best_metrics["y_prob"])
plt.figure()
plt.plot(recall, precision, label='Precision-Recall curve')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend(loc='lower left')
plt.show()

# True vs Predicted BMD
plt.figure(figsize=(8, 6))
plt.scatter(best_metrics["reg_true"], best_metrics["reg_pred"], alpha=0.5)
plt.plot([min(best_metrics["reg_true"]), max(best_metrics["reg_true"])], [min(best_metrics["reg_true"]), max(best_metrics["reg_true"])], 'r--')
plt.xlabel('True BMD')
plt.ylabel('Predicted BMD')
plt.title('True vs Predicted BMD')
plt.show()

# Residuals Plot
residuals = best_metrics["reg_true"] - best_metrics["reg_pred"]
plt.figure(figsize=(8, 6))
plt.scatter(best_metrics["reg_pred"], residuals, alpha=0.5)
plt.axhline(0, color='r', linestyle='--')
plt.xlabel('Predicted BMD')
plt.ylabel('Residuals')
plt.title('Residuals Plot')
plt.show()

# Histogram of Residuals
plt.figure(figsize=(8, 6))
sns.histplot(residuals, kde=True)
plt.title('Histogram of Residuals')
plt.show()

# Present representative examples (correct and misclassified)
y_true = best_metrics["y_true"]
y_pred = np.argmax(np.c_[1 - best_metrics["y_prob"], best_metrics["y_prob"]], axis=1)  # recompute if needed
y_prob = best_metrics["y_prob"]
img_names = best_metrics["img_names"]

correct_mask = y_pred == y_true
wrong_mask = ~correct_mask

# Confidence: for pred 1, prob; for pred 0, 1-prob
conf = np.where(y_pred == 1, y_prob, 1 - y_prob)

# Correct high confidence examples
correct_idx = np.where(correct_mask)[0]
if len(correct_idx) > 0:
    correct_high_conf_sorted = correct_idx[np.argsort(-conf[correct_idx])[:2]]
    print("Correct high confidence examples:")
    for i in correct_high_conf_sorted:
        name = img_names[i]
        print(f"Image: {name}, True label: {y_true[i]}, Predicted: {y_pred[i]}, Confidence: {conf[i]:.4f}")
        img = Image.open(os.path.join(IMG_DIR, name))
        plt.imshow(img)
        plt.title(f"Correct: {name}, Conf {conf[i]:.2f}")
        plt.axis('off')
        plt.show()

# Misclassified examples (high confidence errors)
wrong_idx = np.where(wrong_mask)[0]
if len(wrong_idx) > 0:
    wrong_high_conf_sorted = wrong_idx[np.argsort(-conf[wrong_idx])[:2]]
    print("Misclassified high confidence examples:")
    for i in wrong_high_conf_sorted:
        name = img_names[i]
        print(f"Image: {name}, True label: {y_true[i]}, Predicted: {y_pred[i]}, Confidence: {conf[i]:.4f}")
        img = Image.open(os.path.join(IMG_DIR, name))
        plt.imshow(img)
        plt.title(f"Misclassified: {name}, Conf {conf[i]:.2f}")
        plt.axis('off')
        plt.show()

# Nice table for best model metrics
print("\nBest Model Performance on Validation Set:")
print(f"{'Metric':<15} {'Value':<10}")
print("-" * 25)
print(f"{'Accuracy':<15} {best_metrics['acc']:.4f}")
print(f"{'Precision':<15} {best_metrics['prec']:.4f}")
print(f"{'Recall':<15} {best_metrics['rec']:.4f}")
print(f"{'F1 Score':<15} {best_metrics['f1']:.4f}")
print(f"{'R2':<15} {best_metrics['r2']:.4f}")
print(f"{'MAE':<15} {best_metrics['mae']:.4f}")
print(f"{'MSE':<15} {best_metrics['mse']:.4f}")
print(f"{'RMSE':<15} {best_metrics['rmse']:.4f}")

# -------------------------
# Test predictions (denormalize)
# -------------------------
test_dataset = BMD_Dataset(test_df, IMG_DIR, val_tfms, train=False, use_scaled_regression=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

model.load_state_dict(best_state)
model.to(DEVICE)
model.eval()

preds_scaled = []
probs_low = []
with torch.no_grad():
    for imgs, ages, genders, _ in test_loader:
        imgs = imgs.to(DEVICE); ages = ages.to(DEVICE); genders = genders.to(DEVICE)
        out_cls, out_reg = model(imgs, ages, genders)
        probs = torch.softmax(out_cls, dim=1)[:,1].cpu().numpy()
        probs_low.extend(probs.tolist())
        preds_scaled.extend(out_reg.cpu().numpy().tolist())

preds_scaled = np.array(preds_scaled).reshape(-1,1)
preds_bmd = bmd_scaler.inverse_transform(preds_scaled).flatten()

out_df = pd.DataFrame({"image": test_df["image"], "Pred_BMD": preds_bmd, "Prob_LowBMD": np.array(probs_low).flatten()})
out_df.to_csv("submission.csv", index=False)
print("Saved test predictions to submission.csv")
print(out_df.head())
