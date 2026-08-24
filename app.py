"""
Orman Yangını / Duman Tespit Sistemi - Streamlit GUI
------------------------------------------------------
Kullanım: best_model_v2.pth dosyasını bu script ile aynı klasöre koy, sonra:
    pip install streamlit torch torchvision opencv-python-headless pillow
    streamlit run app.py
"""

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
import cv2
import numpy as np
from PIL import Image

# ============================================================
# SAYFA AYARLARI
# ============================================================
st.set_page_config(page_title="Orman Yangını Tespit Sistemi", page_icon="🔥", layout="wide")

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_PATH = 'best_model_v2.pth'
DECISION_THRESHOLD = 0.35  # Test aşamasında bulduğumuz, recall'u önceliklendiren eşik değer
BLUR_THRESHOLD = 100       # Bu değerin altı "düşük kaliteli/bulanık" kabul edilecek

CLASS_NAMES = ['fire', 'nofire']  # ImageFolder alfabetik sıraladığı için bu sabit


# ============================================================
# MODELİ YÜKLEME (Streamlit'in cache mekanizmasıyla, her tıklamada tekrar yüklenmesin diye)
# ============================================================
@st.cache_resource
def load_model():
    model = models.resnet18(weights=None)  # ağırlıkları zaten kendi dosyamızdan yükleyeceğiz
    num_features = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(num_features, 2))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


model = load_model()

# Grad-CAM için hook'lar (uygulama başlarken bir kere takılır)
activations = None
gradients = None

def forward_hook(module, input, output):
    global activations
    activations = output.detach()

def backward_hook(module, grad_input, grad_output):
    global gradients
    gradients = grad_output[0].detach()

model.layer4[-1].register_forward_hook(forward_hook)
model.layer4[-1].register_full_backward_hook(backward_hook)


# ============================================================
# YARDIMCI FONKSİYONLAR
# ============================================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def blur_score(pil_image):
    """Laplacian varyansı ile görsel netliğini ölçer. Düşük değer = bulanık."""
    img_array = np.array(pil_image.convert('L'))  # gri tonlamaya çevir
    return cv2.Laplacian(img_array, cv2.CV_64F).var()


def predict(pil_image):
    """Görseli modele verip fire olasılığını döndürür."""
    img_resized = pil_image.convert('RGB').resize((224, 224))
    img_tensor = transform(img_resized).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(img_tensor)
        probs = F.softmax(output, dim=1)[0]
        fire_prob = probs[0].item()  # 0. indeks = fire sınıfı

    return fire_prob, img_tensor


def generate_gradcam(img_tensor, target_class):
    """Verilen tensor ve hedef sınıf için Grad-CAM ısı haritası üretir."""
    output = model(img_tensor)
    model.zero_grad()
    one_hot = torch.zeros_like(output)
    one_hot[0][target_class] = 1
    output.backward(gradient=one_hot)

    pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])
    acts = activations.clone()
    for i in range(acts.shape[1]):
        acts[:, i, :, :] *= pooled_gradients[i]

    heatmap = torch.mean(acts, dim=1).squeeze()
    heatmap = torch.relu(heatmap)
    heatmap /= (torch.max(heatmap) + 1e-8)
    return heatmap.cpu().numpy()


def overlay_heatmap(pil_image, heatmap):
    """Isı haritasını orijinal görselin üstüne bindirir."""
    img_resized = pil_image.convert('RGB').resize((224, 224))
    img_np = np.array(img_resized)

    heatmap_resized = cv2.resize(heatmap, (224, 224))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    overlay = (0.5 * img_np + 0.5 * heatmap_colored).astype(np.uint8)
    return overlay


# ============================================================
# ARAYÜZ
# ============================================================
st.title("🔥 Orman Yangını / Duman Tespit Sistemi")
st.caption("ResNet18 tabanlı transfer learning modeli · Grad-CAM ile açıklanabilirlik · Bulanıklık augmentation ile dayanıklılaştırılmış")

with st.sidebar:
    st.header("Model Bilgisi")
    st.markdown(f"""
    - **Mimari:** ResNet18 (transfer learning)
    - **Test Accuracy:** %94.6 (varsayılan eşik) → %95.6 (v2, blur-augmented)
    - **Karar eşiği:** {DECISION_THRESHOLD} (recall öncelikli — bir yangını kaçırmamak, yanlış alarmdan daha önemli kabul edildi)
    - **Cihaz:** {DEVICE}
    """)
    st.info("Bu bir portföy/öğrenme projesidir, gerçek acil durum kararları için kullanılmamalıdır.")

uploaded_file = st.file_uploader("Bir orman/manzara görseli yükle", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    pil_image = Image.open(uploaded_file)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Yüklenen Görsel")
        st.image(pil_image, use_container_width=True)

    # --- Kalite kontrolü ---
    quality_score = blur_score(pil_image)
    if quality_score < BLUR_THRESHOLD:
        st.warning(
            f"⚠️ Bu görsel düşük netlikte görünüyor (netlik skoru: {quality_score:.1f}). "
            "Model tahmini bu koşullarda daha az güvenilir olabilir."
        )

    # --- Tahmin ---
    fire_prob, img_tensor = predict(pil_image)
    is_fire = fire_prob >= (1 - DECISION_THRESHOLD)  # threshold fire olasılığı için tanımlıydı, softmax sırasına göre ayarlandı
    # Not: fire_prob zaten doğrudan 'fire' sınıfının olasılığı, threshold ile doğrudan karşılaştırıyoruz:
    is_fire = fire_prob >= DECISION_THRESHOLD

    with col2:
        st.subheader("Tahmin Sonucu")
        if is_fire:
            st.error(f"🔥 YANGIN/DUMAN TESPİT EDİLDİ — Güven: %{fire_prob*100:.1f}")
        else:
            st.success(f"✅ Yangın/duman tespit edilmedi — Güven: %{(1-fire_prob)*100:.1f}")

        st.progress(fire_prob, text=f"Yangın olasılığı: %{fire_prob*100:.1f}")

    # --- Grad-CAM ---
    st.subheader("🔍 Model neye bakarak karar verdi? (Grad-CAM)")
    target_class = 0 if is_fire else 1
    heatmap = generate_gradcam(img_tensor, target_class)
    overlay_img = overlay_heatmap(pil_image, heatmap)

    col3, col4 = st.columns(2)
    with col3:
        st.image(pil_image.convert('RGB').resize((224, 224)), caption="Orijinal (224x224)", use_container_width=True)
    with col4:
        st.image(overlay_img, caption="Model odak bölgesi", use_container_width=True)

    st.caption(
        "Not: Isı haritası, modelin son konvolüsyon katmanının düşük çözünürlüğü (7x7) nedeniyle "
        "kaba bir lokalizasyon sağlar; piksel hassasiyetinde bir sınır çizimi değildir."
    )

else:
    st.info("Başlamak için soldan ya da yukarıdan bir görsel yükle.")