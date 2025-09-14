# train.py
import os
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torch import optim
from sklearn.metrics import accuracy_score, f1_score
from dataset import CarConditionDataset
from model import MultiTaskCarModel
from tqdm import tqdm

def train_one_epoch(model, loader, optimizer, device):
    model.train()
    losses = []
    for imgs, labels in tqdm(loader):
        imgs = imgs.to(device)
        clean = labels['clean'].to(device)
        intact = labels['intact'].to(device)
        out = model(imgs)
        loss_clean = F.cross_entropy(out['clean'], clean)
        loss_intact = F.cross_entropy(out['intact'], intact)
        loss = loss_clean + loss_intact
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return sum(losses)/len(losses) if losses else 0.0

def valid_epoch(model, loader, device):
    model.eval()
    preds_clean, trues_clean = [], []
    preds_intact, trues_intact = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            out = model(imgs)
            pc = torch.argmax(out['clean'], dim=1).cpu().numpy()
            pi = torch.argmax(out['intact'], dim=1).cpu().numpy()
            preds_clean.extend(pc.tolist())
            preds_intact.extend(pi.tolist())
            trues_clean.extend(labels['clean'].numpy().tolist())
            trues_intact.extend(labels['intact'].numpy().tolist())
    # metrics
    acc_clean = accuracy_score(trues_clean, preds_clean) if len(trues_clean)>0 else 0.0
    f1_clean = f1_score(trues_clean, preds_clean, average='binary', zero_division=0) if len(trues_clean)>0 else 0.0
    acc_intact = accuracy_score(trues_intact, preds_intact) if len(trues_intact)>0 else 0.0
    f1_intact = f1_score(trues_intact, preds_intact, average='binary', zero_division=0) if len(trues_intact)>0 else 0.0
    return {'acc_clean': acc_clean, 'f1_clean': f1_clean, 'acc_intact': acc_intact, 'f1_intact': f1_intact}

def main():
    root = 'dataset'  # path
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train_ds = CarConditionDataset(root, split='train')
    val_ds = CarConditionDataset(root, split='val')
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0)

    model = MultiTaskCarModel(backbone_name='resnet34').to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    best_metric = 0.0
    for epoch in range(1, 6):
        loss = train_one_epoch(model, train_loader, optimizer, device)
        metrics = valid_epoch(model, val_loader, device)
        print(f"Epoch {epoch} loss {loss:.4f} metrics {metrics}")
        # simple selection metric: average f1
        sel = 0.5*(metrics['f1_clean'] + metrics['f1_intact'])
        if sel > best_metric:
            best_metric = sel
            torch.save(model.state_dict(), 'best_model.pth')
            print("Saved best model")

if __name__ == '__main__':
    main()
