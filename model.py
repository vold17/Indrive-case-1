# model.py
import torch
import torch.nn as nn
import timm

class MultiTaskCarModel(nn.Module):
    def __init__(self, backbone_name='resnet34', pretrained=True,
                 n_clean_classes=2, n_intact_classes=2, dropout=0.4):
        super().__init__()
        # use timm to get backbone
        backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0, global_pool='avg')
        feat_dim = backbone.num_features
        self.backbone = backbone
        self.shared_pool = nn.Identity()  # already global pooled by timm

        # heads
        self.clean_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, n_clean_classes)
        )
        self.intact_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, n_intact_classes)
        )

    def forward(self, x):
        feats = self.backbone(x)  # shape (B, feat_dim)
        clean_logits = self.clean_head(feats)
        intact_logits = self.intact_head(feats)
        return {'clean': clean_logits, 'intact': intact_logits}
