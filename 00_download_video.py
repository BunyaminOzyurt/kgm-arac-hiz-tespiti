"""
Roboflow'un supervision kütüphanesi, tam bu tutorial için hazırladığı
'vehicles.mp4' videosunu indirmek için resmi bir fonksiyon sağlıyor.
Bu, en garanti/güncel yöntem.

Önce: pip install supervision
"""

from supervision.assets import download_assets, VideoAssets

download_assets(VideoAssets.VEHICLES)
print("İndirildi: vehicles.mp4 (bulunduğun klasöre kaydedildi)")
