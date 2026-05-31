import torch
import torch.nn as nn
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader, Subset
import random, os

# ── Config ────────────────────────────────────────────────────────
DATA_DIR   = "train"
SAVE_PATH  = "models/deepfake_model.pth"
IMG_SIZE   = 224
BATCH      = 32
EPOCHS     = 8
LR         = 0.0003
SAMPLES    = 4000   # 2000 REAL + 2000 FAKE

# ── Transforms ────────────────────────────────────────────────────
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# ── Load dataset ──────────────────────────────────────────────────
print("Loading dataset...")
full_ds = datasets.ImageFolder(DATA_DIR, transform=train_tf)
print(f"Class mapping: {full_ds.class_to_idx}")
# FAKE=0, REAL=1

# Pick balanced subset: 2000 FAKE + 2000 REAL
fake_idx = [i for i,(_,l) in enumerate(full_ds.samples) if l == 0]
real_idx = [i for i,(_,l) in enumerate(full_ds.samples) if l == 1]
random.shuffle(fake_idx); random.shuffle(real_idx)
half = SAMPLES // 2
subset_idx = fake_idx[:half] + real_idx[:half]
random.shuffle(subset_idx)

# 90/10 split
split = int(0.9 * len(subset_idx))
train_idx = subset_idx[:split]
val_idx   = subset_idx[split:]

train_ds = Subset(full_ds, train_idx)
val_ds   = Subset(datasets.ImageFolder(DATA_DIR, transform=val_tf), val_idx)

train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=0)
print(f"Train: {len(train_ds)}  Val: {len(val_ds)}")

# ── Model ─────────────────────────────────────────────────────────
print("Building model...")
model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)

# Freeze all layers first
for p in model.parameters():
    p.requires_grad = False

# Unfreeze last 2 blocks + classifier
for p in model.features[6].parameters(): p.requires_grad = True
for p in model.features[7].parameters(): p.requires_grad = True
for p in model.features[8].parameters(): p.requires_grad = True

# Replace classifier
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
model = model.to(device)

# ── Training ──────────────────────────────────────────────────────
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()), lr=LR
)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

best_val_acc = 0.0
os.makedirs("models", exist_ok=True)

for epoch in range(1, EPOCHS + 1):
    # Train
    model.train()
    correct = total = 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(imgs), labels)
        loss.backward()
        optimizer.step()
        preds = model(imgs).argmax(1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    train_acc = correct / total * 100

    # Validate
    model.eval()
    vc = vt = 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs).argmax(1)
            vc += (preds == labels).sum().item()
            vt += labels.size(0)
    val_acc = vc / vt * 100

    print(f"Epoch {epoch}/{EPOCHS}  Train: {train_acc:.1f}%  Val: {val_acc:.1f}%")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), SAVE_PATH)
        print(f"  ✅ Best model saved! Val acc: {val_acc:.1f}%")

    scheduler.step()

print(f"\nTraining complete! Best val accuracy: {best_val_acc:.1f}%")
print(f"Model saved to: {SAVE_PATH}")
