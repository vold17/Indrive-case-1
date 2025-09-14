# dataset.py
import os
from PIL import Image
from torch.utils.data import Dataset
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2

class CarConditionDataset(Dataset):
    """
    Expect folder structure:
    dataset/
      images/
        img1.jpg
        img2.jpg
      labels.csv  (columns: filename, clean (0/1 or 0/1/2), intact (0/1))
    or Roboflow export where labels are in csv.
    """
    def __init__(self, root, split='train', transforms=None):
        self.root = root
        img_dir = os.path.join(root, 'images')
        labels_csv = os.path.join(root, 'labels.csv')
        import pandas as pd
        df = pd.read_csv(labels_csv)
        if 'split' in df.columns:
            df = df[df['split']==split]
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir

        # default transforms
        if transforms is None:
            self.transforms = A.Compose([
                A.Resize(320, 320),
                A.RandomRotate90(p=0.3),
                A.HorizontalFlip(p=0.5),
                A.OneOf([
                    A.RandomBrightnessContrast(),
                    A.HueSaturationValue(),
                ], p=0.5),
                A.Normalize(),
                ToTensorV2(),
            ])
        else:
            self.transforms = transforms

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.loc[idx]
        img_path = os.path.join(self.img_dir, row['filename'])
        img = Image.open(img_path).convert('RGB')
        img = np.array(img)
        img = self.transforms(image=img)['image']
        # Labels: allow int or float
        clean = int(row['clean'])    # 0 = dirty, 1 = clean (or multiclass)
        intact = int(row['intact'])  # 0 = damaged, 1 = intact
        return img, {'clean': clean, 'intact': intact}
