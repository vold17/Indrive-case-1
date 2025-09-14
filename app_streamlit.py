# app_streamlit.py
import streamlit as st
from PIL import Image
from infer import preprocess, predict
from model import MultiTaskCarModel
import torch
import io

@st.cache_resource
def load_model():
    m = MultiTaskCarModel()
    try:
        m.load_state_dict(torch.load('best_model.pth', map_location='cpu'))
    except:
        pass
    m.eval()
    return m

st.title("Car condition demo")
st.write("Upload photo (no plate). Model predicts: clean/dirty and intact/damaged.")
uploaded = st.file_uploader("Upload image", type=['jpg','png','jpeg'])
if uploaded:
    img = Image.open(uploaded).convert('RGB')
    st.image(img, caption='Input', use_column_width=True)
    model = load_model()
    t = preprocess(uploaded)
    pc, pi = predict(model, t, device='cpu')
    st.write("Clean probs:", pc.tolist())
    st.write("Intact probs:", pi.tolist())
    idxc = int(pc.argmax()); idxi = int(pi.argmax())
    labels_clean = ['dirty','clean']
    labels_intact = ['damaged','intact']
    st.success(f"Predicted: {labels_clean[idxc]} | {labels_intact[idxi]}")
