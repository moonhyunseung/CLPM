import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import random
import os

from clpm import CLPMDEC

# --- Utils & Network ---
def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

class FashionCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    def forward(self, x): return self.classifier(self.features(x))

def run_epoch(model, loader, optimizer, device, train=True):
    model.train() if train else model.eval()
    total_correct, total_count = 0, 0
    
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        if train:
            optimizer.zero_grad()
            logits = model(images)
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                logits = model(images)
        
        total_correct += int((logits.argmax(dim=1) == targets).sum())
        total_count += images.size(0)
    return total_correct / total_count

# --- Continual Learning Runner ---
def run_continual_experiment(opt_name, loaders, device):
    train_A, test_A, train_B, test_B = loaders
    model = FashionCNN().to(device)
    
    if opt_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    else:
        optimizer = CLPMDEC(model.parameters(), lr=1e-3, a=0.5, b=1.0, lam=1.0)

    print(f"\n[Phase 1] {opt_name.upper()} learning Task A (Classes 0-4)...")
    for epoch in range(5):
        run_epoch(model, train_A, optimizer, device, train=True)
    acc_A_init = run_epoch(model, test_A, optimizer, device, train=False)

    print(f"[Phase 2] Domain Shift! {opt_name.upper()} learning Task B (Classes 5-9)...")
    for epoch in range(5):
        run_epoch(model, train_B, optimizer, device, train=True)
        
    acc_A_final = run_epoch(model, test_A, optimizer, device, train=False)
    acc_B_final = run_epoch(model, test_B, optimizer, device, train=False)
    
    return acc_A_init, acc_A_final, acc_B_final

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on {device}")

    # Data Splitting
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    full_train = datasets.FashionMNIST(root='./data', train=True, transform=transform, download=True)
    full_test = datasets.FashionMNIST(root='./data', train=False, transform=transform, download=True)

    idx_A_tr = [i for i, t in enumerate(full_train.targets) if t in [0,1,2,3,4]]
    idx_B_tr = [i for i, t in enumerate(full_train.targets) if t in [5,6,7,8,9]]
    idx_A_te = [i for i, t in enumerate(full_test.targets) if t in [0,1,2,3,4]]
    idx_B_te = [i for i, t in enumerate(full_test.targets) if t in [5,6,7,8,9]]

    loaders = (
        DataLoader(Subset(full_train, idx_A_tr), batch_size=128, shuffle=True),
        DataLoader(Subset(full_test, idx_A_te), batch_size=128, shuffle=False),
        DataLoader(Subset(full_train, idx_B_tr), batch_size=128, shuffle=True),
        DataLoader(Subset(full_test, idx_B_te), batch_size=128, shuffle=False)
    )

    results = {}
    for opt in ["adamw", "clpm"]:
        results[opt] = run_continual_experiment(opt, loaders, device)

    # Print Report
    print("\n" + "="*70)
    print("🏆 CONTINUAL LEARNING SHOWDOWN: ADAMW vs CLPM 🏆")
    print(f"{'Optimizer':<10} | {'A (Init)':<12} | {'A (Final)':<12} | {'B (New)':<12} | {'Drop':<10}")
    print("-" * 70)
    for opt, (a_init, a_fin, b_fin) in results.items():
        print(f"{opt.upper():<10} | {a_init:<12.4f} | {a_fin:<12.4f} | {b_fin:<12.4f} | -{(a_init-a_fin):.4f}")

if __name__ == "__main__":
    main()
