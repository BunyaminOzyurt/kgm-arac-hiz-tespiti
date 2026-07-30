# Araç Hız Tespiti (Vehicle Speed Detection) — YOLOv8 + Perspektif Dönüşümü

Karayolları stajı kapsamında hazırlanan ek yapay zeka projesi. Sabit kameradan çekilmiş otoyol görüntüsünde araçları tespit edip takip ederek, gerçek dünya hızlarını (km/h) tahmin eden bir sistem geliştirildi.

## Proje Özeti

- **Görev:** Video üzerinde araç tespiti, takibi (tracking) ve hız tahmini
- **Model:** YOLOv8n (Ultralytics), önceden eğitilmiş COCO ağırlıkları (araç sınıfları: car, motorcycle, bus, truck)
- **Takip:** Ultralytics'in yerleşik ByteTrack tabanlı `model.track()` fonksiyonu
- **Video kaynağı:** Roboflow'un "How to Estimate Speed with Computer Vision" tutorial'ı için halka açık şekilde paylaştığı `vehicles.mp4` örnek videosu (otoyol, sabit kamera, 3840x2160 @ 25 FPS) — `supervision` Python paketinin resmi `download_assets()` fonksiyonuyla indirildi
- **Kalibrasyon:** Roboflow'un bu video için ölçüp paylaştığı SOURCE/TARGET perspektif noktaları kullanıldı (yol kesimi: 24m genişlik x 249m uzunluk)

## Yöntem

1. **Tespit ve takip** — Her video karesinde YOLOv8n ile araçlar tespit edildi, `persist=True` ile kareler arasında her araca kalıcı bir ID atanarak takip sağlandı.
2. **Perspektif dönüşümü** — Kameranın açısı nedeniyle görüntüdeki piksel mesafesi, kameraya olan uzaklığa göre değişkenlik gösterir (yakındaki nesneler uzaktakilere göre daha fazla piksel kat eder). Bu sorunu çözmek için OpenCV'nin `getPerspectiveTransform` fonksiyonu ile görüntü koordinatları gerçek dünya (metre) koordinatlarına dönüştürüldü.
3. **Hız hesaplama** — Her aracın son 1 saniyelik gerçek-dünya konum değişimi, kat ettiği mesafe / geçen süre formülüyle km/h'ye çevrildi. Ölçümün stabil olması için anlık kare farkı yerine 1 saniyelik pencere üzerinden ortalama alındı.
4. **Görselleştirme** — Her aracın üzerine kutu, ID ve anlık hız etiketi çizilerek sonuç videosu (`vehicles_speed_result.mp4`) kaydedildi.

## Sonuçlar

Test videosunda tespit edilen araçlar için tahmin edilen hızlar **100-150 km/h** aralığında çıktı — bu, videonun bir otoyol/ekspres yol görüntüsü olduğu düşünüldüğünde makul bir aralıktır.

## Kısıtlar ve Notlar

- Kalibrasyon (SOURCE/TARGET noktaları) bu videoya özeldir — farklı bir kamera açısı/videosu için yeniden ölçülmesi gerekir.
- Yol düz (eğimsiz) kabul edilmiştir; gerçek yollarda eğim, hız tahmininde küçük sapmalara yol açabilir.
- Araçların birbirini geçici olarak kapatması (occlusion) durumunda takip ID'si karışabilir, bu da anlık hız değerinde dalgalanmaya neden olabilir.
- Gerçek bir uygulamada (örn. radar/lazer ölçüm ile karşılaştırmalı doğrulama yapılmadığı için) bu sistem bir kanıt-of-concept olarak değerlendirilmelidir, resmi hız tespiti için kullanılamaz.

## Proje Yapısı

```
.
├── 00_download_video.py       # Roboflow'un resmi vehicles.mp4 videosunu indirir
├── 02_speed_estimation.py     # YOLOv8 + perspektif dönüşümü ile hız tahmini
└── vehicles_speed_result.mp4  # Örnek çıktı videosu (kutular + hız etiketleri)
```

## Kurulum ve Çalıştırma

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install ultralytics opencv-python supervision

python 00_download_video.py
python 02_speed_estimation.py
```

## Kaynak / Metodoloji Referansı

Perspektif dönüşümü ve hız hesaplama mantığı, Roboflow'un "How to Estimate Speed with Computer Vision" (Piotr Skalski, Ocak 2024) başlıklı açık kaynak makalesindeki yaklaşım temel alınarak, `supervision` kütüphanesine bağımlı olmadan sadece `ultralytics` ve `opencv` ile yeniden uygulanmıştır.
