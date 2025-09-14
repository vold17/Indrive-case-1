# infer.py
import torch
from PIL import Image
import numpy as np
from model import MultiTaskCarModel

def preprocess(img_path):
    # accepts path or file-like object
    if hasattr(img_path, 'read'):
        img = Image.open(img_path).convert('RGB').resize((320,320))
    else:
        img = Image.open(img_path).convert('RGB').resize((320,320))
    arr = np.array(img).astype('float32')/255.0
    # normalize ImageNet
    mean = np.array([0.485,0.456,0.406])
    std = np.array([0.229,0.224,0.225])
    arr = (arr - mean)/std
    arr = np.transpose(arr, (2,0,1))
    import torch
    return torch.tensor(arr).unsqueeze(0)

def predict(model, img_tensor, device='cpu'):
    model.eval()
    with torch.no_grad():
        img_tensor = img_tensor.to(device)
        out = model(img_tensor)
        import torch.nn.functional as F
        p_clean = F.softmax(out['clean'], dim=1).cpu().numpy()[0]
        p_intact = F.softmax(out['intact'], dim=1).cpu().numpy()[0]
        return p_clean, p_intact

if __name__ == '__main__':
    import sys
    model = MultiTaskCarModel()
    try:
        model.load_state_dict(torch.load('best_model.pth', map_location='cpu'))
    except Exception as e:
        print("Warning: could not load best_model.pth (not trained yet). Using random weights.")
    img_path = sys.argv[1] if len(sys.argv)>1 else 'dataset/images/car_clean_intact.jpg'
    t = preprocess(img_path)
    pc, pi = predict(model, t, device='cpu')
    print("Clean probs:", pc, "Intact probs:", pi)
    label_clean = 'clean' if pc.argmax()==1 else 'dirty'
    label_intact = 'intact' if pi.argmax()==1 else 'damaged'
    print(f"Predicted: {label_clean} | {label_intact}")
