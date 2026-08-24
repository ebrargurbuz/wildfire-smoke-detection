# 🔥 Orman Yangını / Duman Tespit Sistemi

ResNet18 tabanlı transfer learning modeli ile görsellerden orman yangını / duman tespiti. Sınıflandırma
doğruluğunun ötesinde, modelin **neden** o kararı verdiğini (Grad-CAM), **ne zaman güvenilmez** olduğunu
(dayanıklılık testleri) ve **hangi varsayımların yanlış çıktığını** (önyargı araştırması) da belgeleyen
uçtan uca bir proje.

![Python](https://img.shields.io/badge/Python-3.13-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet18-red)
![Streamlit](https://img.shields.io/badge/GUI-Streamlit-orange)

## 📊 Sonuçlar

| Metrik                                                           | Değer                   |
| ---------------------------------------------------------------- | ----------------------- |
| Test Accuracy (temiz görseller)                                  | %95.6                   |
| Test Accuracy (şiddetli bulanıklıkta, blur augmentation sonrası) | %93.9 (v1'de %83.9 idi) |
| Recall — fire sınıfı (threshold=0.35)                            | %93.7                   |
| F1-score — fire sınıfı                                           | 0.949                   |

## 🧠 Proje Akışı

1. **Veri hazırlama** — [The Wildfire Dataset](https://www.kaggle.com/datasets/elmadafri/the-wildfire-dataset) (Kaggle), yüksek çözünürlüklü görseller preprocessing ile 256x256'ya küçültülerek ~250 kat veri yükleme hızlanması sağlandı.
2. **Baseline model** — ResNet18 transfer learning, overfitting gözlemlendi (train acc %100, val acc platoda).
3. **Regularization** — Dropout + weight decay + checkpointing ile overfitting kontrol altına alındı.
4. **Threshold optimizasyonu** — Varsayılan %50 eşik yerine, recall'u önceliklendiren %35 eşiği seçildi (bir yangını kaçırmak, yanlış alarmdan çok daha maliyetli).
5. **Grad-CAM ile açıklanabilirlik** — Modelin karar bölgelerini görselleştirme; bir gerçek dünya örneğinde modelin doğru tahmin ettiği ama yanlış bölgeye baktığı ("doğru cevap, yanlış sebep") tespit edildi.
6. **Dayanıklılık testi** — Bulanıklaştırılmış görsellerde ciddi performans kaybı tespit edildi (%94.6 → %84), blur augmentation ile modelin hem dayanıklılığı hem de temiz veri performansı artırıldı.
7. **Önyargı araştırması** — Parlaklık ve renk tonu hipotezleri istatistiksel olarak test edildi; ikisi de doğrulanmadı, gerçek zayıflığın veri setinin sahne çeşitliliğindeki sınırlılıktan kaynaklandığı sonucuna varıldı.
8. **GUI** — Streamlit tabanlı arayüz: görsel yükleme, tahmin, Grad-CAM görselleştirmesi, netlik uyarısı.

## 🖥️ Kurulum ve Çalıştırma

### Notebook (model eğitimi ve analiz)

`wildfire_smoke_detection.ipynb` dosyasını Google Colab'da açıp GPU runtime ile baştan çalıştırabilirsiniz. Kaggle API anahtarı (`kaggle.json`) gerektirir.

### GUI (Streamlit)

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

`best_model_v2.pth` dosyasının `app.py` ile aynı klasörde olması gerekir (notebook'u çalıştırdıktan sonra üretilir).

## 📁 Repo Yapısı

```
├── wildfire_smoke_detection.ipynb   # Veri hazırlama, model eğitimi, analiz, tüm deneyler
├── app.py                            # Streamlit GUI
├── requirements.txt                  # GUI için gerekli kütüphaneler
└── README.md
```

## ⚠️ Bilinen Sınırlamalar

- Grad-CAM lokalizasyonu kaba (son konvolüsyon katmanının 7x7 çözünürlüğü nedeniyle)
- Model, küçük/uzak duman sütunlarında ve şehir/bina içeren sahnelerde daha az güvenilir olabilir
- Veri seti nispeten küçük (1887 train görseli) ve sahne çeşitliliği sınırlı
- Bu bir portföy/öğrenme projesidir, gerçek acil durum kararları için kullanılmamalıdır

## 🔮 Gelecek Çalışma

- Şehir/altyapı içeren sahneler ve ince/uzak duman örnekleriyle veri setini genişletmek
- Segmentation tabanlı bir yaklaşıma (U-Net) geçerek duman bölgesini piksel hassasiyetinde işaretlemek
- Daha yüksek çözünürlüklü ara katmanlardan Grad-CAM üretmeyi denemek

## 🛠️ Kullanılan Teknolojiler

PyTorch · torchvision · ResNet18 · OpenCV · scikit-learn · Streamlit · Grad-CAM
