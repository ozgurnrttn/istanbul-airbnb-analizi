# İstanbul'da Bir Airbnb İlanının Fiyatını Ne Belirliyor?

Inside Airbnb'nin İstanbul verisi (30 Haziran 2026 taraması, 26.631 ilan, 90 sütun) üzerinde üç adım:
ham veriyi analize hazırlamak, fiyatın nasıl dağıldığına bakmak, fiyatı tahmin eden bir model kurup
görülmemiş ev sahipleriyle sınamak.

**Rapor:** https://ozgurnurettinozturk.com/istanbul-airbnb-analizi

<!-- ozet -->
## Özet

| | |
|---|---|
| **Sorun** | İstanbul'daki Airbnb ilanlarında gecelik fiyatın neye göre belirlendiğini anlamak ve yeni bir ilanın fiyatını tahmin etmek. |
| **Yaklaşım** | 26.631 ilanın 90 sütunluk ham verisini temizledim, fiyat sütununun nasıl hesaplandığını kontrol ettim ve modeli hiç görmediği ev sahiplerinin ilanlarıyla sınayarak bir fiyat tahmin modeli kurdum. |
| **Bulgu** | Fiyat sütunu iki ayrı pazarı aynı adla tutuyor: ilanların %40'ı en az 100 gece istiyor ve bu ilanlarda fiyat aylık kiranın günlüğü. Bu ayrım yapılmadan her ortalama yanlış çıkıyor. Ayrımdan sonra modelin medyan hatası, görmediği ev sahiplerinde %22. |
| **Önerilen aksiyon** | Fiyat analizlerinde kısa ve uzun konaklama ilanlarını baştan ayırmak; modeli rastgele satırlarla değil ev sahibine göre ayrılmış veriyle doğrulamak, çünkü rastgele bölme hatayı %16 gösterip olduğundan iyimser kalıyor. |
<!-- /ozet -->

## Öne çıkanlar

- **Veride iki ayrı pazar var.** İlanların %40'ı en az 100 gece koşulu koymuş. Bu ilanlarda fiyat,
  uzun bir konaklamanın geceye bölünmüş hali: medyan ₺670, kısa konaklamalarda ₺4.302.
  İkisi ayrılmadan alınan medyan (₺2.853) hiçbir pazarı anlatmıyor.
- **Fiyatı en çok büyüklük belirliyor.** Kapasite, oda ve yatak bilgisi karıştırıldığında modelin
  R² değeri 0,57 düşüyor; konumda 0,16, olanaklarda 0,15.
- **Model orta dilimde iyi, uçlarda zayıf.** En ucuz %20'de tahmin ortalama %29 fazla,
  en pahalı %20'de %23 eksik.
- **Rastgele bölme iyimser gösteriyor.** Aynı ev sahibinin ilanları hem eğitimde hem testte
  olunca R² 0,76 çıkıyor; ev sahibine göre gruplanınca 0,64.

![Temizlik öncesi ve sonrası fiyat dağılımı](figs/fig2.png)

## Modeller

Hedef log(fiyat). Beş katlı çapraz doğrulama, katlar ev sahibine göre ayrıldı (`GroupKFold`).

| Model | R² | Medyan hata | ±%25 içinde |
|---|---|---|---|
| Taban: ilçe × oda tipi medyanı | 0,10 | %35,3 | %37,2 |
| Ridge | 0,50 | %26,1 | %48,0 |
| Gradyan artırma (HistGradientBoosting) | 0,64 | %21,6 | %56,2 |
| Gradyan artırma, rastgele bölme | 0,76 | %16,1 | %67,5 |

![Model hangi bilgiye yaslanıyor](figs/fig5.png)

## Temizlik adımları

| Adım | Kalan ilan |
|---|---|
| Ham veri | 26.631 |
| Fiyatı olmayanlar çıkarıldı | 23.943 |
| Uzun konaklama teklifleri (28+ gece) ayrıldı | 15.226 |
| Aynı ev sahibinin birebir aynı ilanları teke indirildi | 14.923 |
| Fiyatın en uç %1'i çıkarıldı | 14.774 |

Ayrıca: tamamen boş 13 sütun atıldı, `"$4,296.25"` biçimindeki fiyat sayıya çevrildi (birim TL),
banyo sayısı metinden çıkarıldı, olanak listesi sayıya ve işaretlere dönüştürüldü, 90 mülk tipi
5 gruba indirildi, ilçe adları düzeltildi, izin numarası alanı sınıflandırıldı.

![İlanların en az konaklama koşulu](figs/fig1.png)

## Çalıştırma

1. [Inside Airbnb](https://insideairbnb.com/get-the-data/) sayfasından İstanbul'un ayrıntılı
   `listings.csv.gz` dosyasını indir, açıp `data/listings.csv` olarak kaydet.
2. Çalıştır:

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace istanbul_airbnb.ipynb
```

`istanbul_airbnb.py` aynı defterin jupytext (percent) biçimidir; değişiklikleri okumak için daha rahat.
Çıktılar: `outputs/summary.json` ve `outputs/listings_clean.parquet`.

Başka bir tarama tarihiyle rakamlar değişir; buradaki sonuçlar 30 Haziran 2026 taramasına aittir.

## Sınırlar

- Fiyatlar ilan fiyatı; gerçekleşen rezervasyon fiyatı ya da doluluk bilinmiyor.
- Tek tarama: mevsim etkisi görülemiyor.
- Model, fotoğraf kalitesi ve manzara gibi veride olmayan şeyleri bilemiyor.
- İlanların %44'ü 10'dan fazla ilanı olan ev sahiplerine ait; bu yüzden doğrulama ev sahibine göre gruplandı.

Veri: [Inside Airbnb](https://insideairbnb.com), CC BY 4.0.
