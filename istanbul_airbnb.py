# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # İstanbul Airbnb ilanları: temizleme, keşifsel analiz ve fiyat modeli
#
# **Soru:** İstanbul'da bir Airbnb ilanının gecelik fiyatını ne belirliyor?
#
# **Veri:** Inside Airbnb, İstanbul, 30 Haziran 2026 taraması (`listings.csv`, CC BY 4.0).
#
# Defter üç bölümden oluşuyor: (1) ham veriyi analize hazır hale getirmek, (2) temiz veride
# fiyatın nasıl dağıldığına bakmak, (3) fiyatı tahmin eden bir model kurup dürüstçe sınamak.

# %%
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

RAW = Path("data/listings.csv")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
SEED = 42
ACCENT, GRAY = "#6d28d9", "#8a8799"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e1ec", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "font.size": 10})
S = {}  # rapor sayfasına gidecek özet rakamlar

# %% [markdown]
# ## 1. Ham veriye ilk bakış

# %%
raw = pd.read_csv(RAW, low_memory=False)
print(raw.shape)
S["ham"] = {"satir": len(raw), "sutun": raw.shape[1]}
eksik = (raw.isna().mean() * 100).round(1).sort_values(ascending=False)
eksik[eksik > 0].head(30)

# %% [markdown]
# İlk gözlemler:
#
# - 13 sütun tamamen boş.
# - `price` metin olarak gelmiş ve %10'u boş.
# - `beds` ve `bathrooms` sütunlarının neredeyse yarısı boş.
# - Değerlendirme puanlarının %37'si boş.
#
# Boşlukların rastgele olup olmadığına bakmadan hiçbirini doldurmayacağım.

# %%
bos_sutun = [c for c in raw if raw[c].isna().all()]
S["ham"]["bos_sutun"] = len(bos_sutun)
print(len(bos_sutun), bos_sutun)

# %% [markdown]
# ## 2. Temizleme
#
# ### 2.1 Fiyat: metinden sayıya, dolardan liraya
#
# `price` sütunu `$4,296.25` biçiminde. Dolar işareti yanıltıcı: fiyat teklifinin ham hali
# (`price_quote_raw`) aynı tutarları `₺` ile gösteriyor. Yani birim Türk lirası.

# %%
df = raw.drop(columns=bos_sutun).copy()
df["fiyat"] = df["price"].str.replace(r"[$,]", "", regex=True).astype(float)
quote = df["price_quote_raw"].dropna()
S["fiyat"] = {"eksik": int(df["fiyat"].isna().sum()), "eksik_yuzde": round(df["fiyat"].isna().mean() * 100, 1),
              "teklifte_tl_yuzde": round(quote.str.contains("₺").mean() * 100, 1),
              "teklifte_dolar": int(quote.str.contains(r"\$").sum())}
print(S["fiyat"])
print(raw["price"].dropna().head(3).tolist(), "->", df["fiyat"].dropna().head(3).tolist())

# %% [markdown]
# ### 2.2 Eksik fiyat rastgele değil
#
# Inside Airbnb her ilanın `source` sütununda bilginin bu taramadan mı (`city scrape`) yoksa
# önceki taramadan mı (`previous scrape`) geldiğini yazıyor. Eksikler neredeyse tamamen ikinci grupta.

# %%
kaynak = df.groupby("source").agg(ilan=("id", "size"), fiyat_eksik=("fiyat", lambda s: s.isna().mean() * 100),
                                  yatak_eksik=("beds", lambda s: s.isna().mean() * 100),
                                  banyo_eksik=("bathrooms", lambda s: s.isna().mean() * 100)).round(1)
S["kaynak"] = {k: {a: (int(b) if a == "ilan" else float(b)) for a, b in v.items()} for k, v in kaynak.to_dict("index").items()}
kaynak

# %% [markdown]
# Önceki taramadan taşınan ilanlarda yatak ve banyo sayısı hiç yok, fiyatın dörtte biri eksik.
# Bu yüzden eksik fiyatı tahminle doldurmuyorum; fiyatı olmayan ilanlar fiyat analizine girmiyor.

# %% [markdown]
# ### 2.3 En önemli tuzak: fiyat her ilanda aynı şeyi ölçmüyor
#
# Fiyat, ilanın kabul ettiği en kısa konaklama için alınmış bir tekliften hesaplanıyor.
# Teklifin giriş ve çıkış tarihleri veride var; aradaki gece sayısına bakalım.

# %%
giris = pd.to_datetime(df["price_quote_checkin_date"])
cikis = pd.to_datetime(df["price_quote_checkout_date"])
df["teklif_gece"] = (cikis - giris).dt.days
df["giris_gunu"] = giris.dt.dayofweek
print(df["teklif_gece"].value_counts(dropna=False).head(8))
print(df["minimum_nights"].value_counts().head(6))

# %%
mn = df["minimum_nights"]
S["min_gece"] = {"1": round((mn == 1).mean() * 100, 1), "2_27": round(mn.between(2, 27).mean() * 100, 1),
                 "28_99": round(mn.between(28, 99).mean() * 100, 1), "100_ustu": round((mn >= 100).mean() * 100, 1),
                 "tam_100": int((mn == 100).sum())}
print(S["min_gece"])
fig, ax = plt.subplots(figsize=(7, 3))
kutu = pd.cut(mn, [0, 1, 2, 3, 7, 27, 99, 2000], labels=["1", "2", "3", "4–7", "8–27", "28–99", "100+"])
kutu.value_counts(sort=False).plot.bar(ax=ax, color=ACCENT, width=0.6)
ax.set(xlabel="En az konaklama (gece)", ylabel="İlan", title="İlanların en az konaklama koşulu")
ax.tick_params(axis="x", rotation=0)
plt.tight_layout()

# %% [markdown]
# İlanların %40'ı en az 100 gece koşulu koymuş. Bu ilanlarda fiyat teklifi 100 gecelik bir
# konaklama için alınmış ve geceye bölünmüş; yani gecelik fiyat yerine aylık kiranın günlüğü.
#
# İki grubun "gecelik fiyatı" aynı sütunda duruyor ama kıyaslanamaz:

# %%
fiyatli = df[df["fiyat"].notna()].copy()
fiyatli["uzun"] = fiyatli["teklif_gece"] >= 28
kars = fiyatli.groupby("uzun")["fiyat"].agg(ilan="size", medyan="median").round(0)
ev = fiyatli[fiyatli["room_type"] == "Entire home/apt"].groupby("uzun")["fiyat"].median().round(0)
S["iki_pazar"] = {"kisa_ilan": int(kars.loc[False, "ilan"]), "uzun_ilan": int(kars.loc[True, "ilan"]),
                  "kisa_medyan": float(kars.loc[False, "medyan"]), "uzun_medyan": float(kars.loc[True, "medyan"]),
                  "hepsi_medyan": float(round(fiyatli["fiyat"].median())),
                  "ev_kisa_medyan": float(ev[False]), "ev_uzun_medyan": float(ev[True])}
print(S["iki_pazar"])
kars

# %% [markdown]
# Kısa konaklamada medyan ₺4.302, uzun konaklamada ₺670. Hepsini birlikte alınca çıkan ₺2.853
# hiçbir ilan grubunu temsil etmiyor. Analizin geri kalanını **kısa konaklama** ilanlarıyla
# (teklifi 28 geceden kısa olanlar) yapıyorum.
#
# ### 2.4 100 gece koşulu nereden geliyor?
#
# Türkiye'de 1 Ocak 2024'te yürürlüğe giren 7464 sayılı kanun, 100 gün ve daha kısa süreli konut
# kiralamaları için Kültür ve Turizm Bakanlığı'ndan izin belgesi istiyor. `license` sütunu serbest
# metin; önce onu sınıflandırıyorum.

# %%
def izin_turu(s):
    if pd.isna(s):
        return "boş"
    if "Non-real" in s:
        return "konut dışı (otel vb.)"
    if "xempt" in s:
        return "muaf"
    if re.fullmatch(r"(\d{4}-)?34-\d+", s.strip()):
        return "34-… biçiminde numara"
    return "diğer"


df["izin"] = df["license"].map(izin_turu)
izin = pd.crosstab(df["izin"], mn >= 100)
izin["100+ gece payı %"] = (izin[True] / izin.sum(axis=1) * 100).round(1)
S["izin"] = {k: {"ilan": int(r[False] + r[True]), "yuz_gece_yuzde": float(r["100+ gece payı %"])} for k, r in izin.iterrows()}
S["izin_yer_tutucu"] = int((df["license"] == "12-3456").sum())
print("'12-3456' yazan ilan:", S["izin_yer_tutucu"])
izin

# %% [markdown]
# İzin numarası boş olan ilanların %99'u en az 100 gece koşulu koymuş; 34 ile başlayan numarası
# olanlarda bu oran %2. Veri nedeni söylemiyor, ama örüntü kanunla uyumlu: izin belgesi olmayan
# ilanlar kapsam dışında kalacak kadar uzun kiralamaya geçmiş görünüyor.
#
# Serbest metin olduğu için alan temiz değil: 149 ilanda numara olarak `12-3456` yazılmış.

# %% [markdown]
# ### 2.5 Metin sütunlarını sayıya çevirme

# %%
# Banyo: "1.5 shared baths", "Half-bath", "Private half-bath" ...
bt = df["bathrooms_text"].str.lower()
df["banyo"] = pd.to_numeric(bt.str.extract(r"(\d+\.?\d*)")[0], errors="coerce")
df.loc[bt.str.contains("half", na=False) & df["banyo"].isna(), "banyo"] = 0.5
df["ortak_banyo"] = bt.str.contains("shared", na=False).astype(int)
S["banyo"] = {"sayisal_eksik_yuzde": round(raw["bathrooms"].isna().mean() * 100, 1),
              "metinden_sonra_eksik_yuzde": round(df["banyo"].isna().mean() * 100, 1),
              "metin_cesidi": int(df["bathrooms_text"].nunique())}
print(S["banyo"])

# Evet/hayır sütunları
for c in ["host_is_superhost", "host_has_profile_pic", "host_identity_verified", "has_availability"]:
    df[c] = df[c].map({"t": 1, "f": 0})

# Olanaklar: metin içinde JSON listesi
olanak = df["amenities"].map(json.loads)
df["olanak_sayisi"] = olanak.map(len)
tum = pd.Series([a for l in olanak for a in l])
S["olanak"] = {"farkli": int(tum.nunique()), "medyan": float(df["olanak_sayisi"].median())}
SECILI = {"klima": "Air conditioning", "mutfak": "Kitchen", "camasir_mak": "Washer", "asansor": "Elevator",
          "otopark": "Free parking on premises", "havuz": "pool", "jakuzi": "hot tub", "deniz_manzara": "Sea view",
          "bulasik_mak": "Dishwasher", "evcil": "Pets allowed", "kendi_giris": "Self check-in"}
for ad, anahtar in SECILI.items():
    if anahtar[0].islower():  # "pool" gibi alt metin: "Private pool", "Shared outdoor pool" ...
        df["o_" + ad] = olanak.map(lambda l: int(any(anahtar in a.lower() for a in l)))
    else:
        df["o_" + ad] = olanak.map(lambda l: int(anahtar in l))
print(S["olanak"], df[[c for c in df if c.startswith("o_")]].mean().round(3).to_dict())

# %%
# Mülk tipi: 90 farklı değer -> 5 grup
def mulk_grubu(p):
    p = p.lower()
    if "hotel" in p or "hostel" in p or "bed and breakfast" in p or "aparthotel" in p:
        return "otel/pansiyon"
    if "serviced apartment" in p:
        return "rezidans"
    if "villa" in p or p in ("entire home", "private room in home", "entire townhouse", "entire guesthouse", "entire cottage", "entire bungalow"):
        return "müstakil ev/villa"
    if "rental unit" in p or "condo" in p or "loft" in p:
        return "daire"
    return "diğer"


df["mulk"] = df["property_type"].map(mulk_grubu)
S["mulk"] = {"farkli_tip": int(df["property_type"].nunique()), "gruplar": df["mulk"].value_counts().to_dict()}
print(S["mulk"])

# İlçe adları Türkçe karakterlerle
ILCE = {"Beyoglu": "Beyoğlu", "Sisli": "Şişli", "Kadikoy": "Kadıköy", "Besiktas": "Beşiktaş", "Uskudar": "Üsküdar",
        "Kagithane": "Kağıthane", "Bagcilar": "Bağcılar", "Sile": "Şile", "Atasehir": "Ataşehir", "Arnavutkoy": "Arnavutköy",
        "Avcilar": "Avcılar", "Bakirkoy": "Bakırköy", "Umraniye": "Ümraniye", "Basaksehir": "Başakşehir",
        "Kucukcekmece": "Küçükçekmece", "Beylikduzu": "Beylikdüzü", "Sariyer": "Sarıyer", "Eyup": "Eyüpsultan",
        "Buyukcekmece": "Büyükçekmece", "Gaziosmanpasa": "Gaziosmanpaşa", "Cekmekoy": "Çekmeköy", "Gungoren": "Güngören",
        "Bayrampasa": "Bayrampaşa", "Catalca": "Çatalca", "Bahcelievler": "Bahçelievler"}
df["ilce"] = df["neighbourhood_cleansed"].replace(ILCE)

# Ev sahibinin konumu: aynı şehir dört ayrı yazılmış
print(df["host_location"].value_counts().head(4).to_dict())
hl = df["host_location"].str.lower().str.replace("i̇", "i")
df["ev_sahibi_istanbulda"] = np.where(hl.isna(), np.nan, hl.str.contains("stanbul", na=False).astype(float))
S["konum_yazimi"] = int(df.loc[hl.str.contains("stanbul", na=False), "host_location"].nunique())

# Taksim Meydanı'na kuş uçuşu uzaklık (km)
lat0, lon0 = np.radians(41.0370), np.radians(28.9850)
la, lo = np.radians(df["latitude"]), np.radians(df["longitude"])
df["taksim_km"] = 2 * 6371 * np.arcsin(np.sqrt(np.sin((la - lat0) / 2) ** 2 + np.cos(lat0) * np.cos(la) * np.sin((lo - lon0) / 2) ** 2))
df["yorum_var"] = (df["number_of_reviews"] > 0).astype(int)
assert (df["review_scores_rating"].isna() == (df["number_of_reviews"] == 0)).all()  # puan yoksa yorum da yok

# %% [markdown]
# Değerlendirme puanlarındaki %37 boşluk da rastgele değil: puanı olmayan her ilan, hiç yorumu
# olmayan bir ilan. Bunları ortalamayla doldurmak yeni ilanlara sahte bir puan vermek olurdu;
# boş bırakıp ayrı bir "yorumu var mı" sütunu ekledim.
#
# ### 2.6 Analiz kümesi: kısa konaklama, tekrarsız, uç değerler ayıklanmış

# %%
adim = [("Ham veri", len(df))]
k = df[df["fiyat"].notna()]
adim.append(("Fiyatı olmayanlar çıkarıldı", len(k)))
k = k[k["teklif_gece"] < 28]
adim.append(("Uzun konaklama teklifleri (28+ gece) ayrıldı", len(k)))
k = k.drop_duplicates(["host_id", "name", "room_type", "accommodates", "fiyat"])
adim.append(("Aynı ev sahibinin birebir aynı ilanları teke indirildi", len(k)))
alt, ust = k["fiyat"].quantile([0.005, 0.995])
k = k[k["fiyat"].between(alt, ust)].copy()
adim.append(("Fiyatın en uç %1'i çıkarıldı", len(k)))
S["adimlar"] = [{"adim": a, "ilan": int(n)} for a, n in adim]
S["fiyat_sinir"] = {"alt": float(round(alt)), "ust": float(round(ust)), "ham_maks": float(round(df["fiyat"].max()))}
for c in ["bedrooms", "beds", "banyo"]:
    S.setdefault("kirpilan", {})[c] = int((k[c] > 10).sum())
    k[c] = k[c].clip(upper=10)
print(S["fiyat_sinir"], S["kirpilan"])
pd.DataFrame(adim, columns=["Adım", "Kalan ilan"])

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3))
axes[0].hist(np.log10(fiyatli["fiyat"]), bins=80, color=GRAY)
axes[0].set(title="Önce: tüm fiyatlar (log ölçek)", xlabel="log10(₺)", ylabel="İlan")
axes[1].hist(np.log10(k["fiyat"]), bins=60, color=ACCENT)
axes[1].set(title="Sonra: kısa konaklama, temizlenmiş", xlabel="log10(₺)")
plt.tight_layout()

# %% [markdown]
# Soldaki iki tepeli dağılım iki ayrı pazarın üst üste binmiş hali. Temizlikten sonra tek tepe kalıyor.

# %% [markdown]
# ## 3. Keşifsel analiz

# %%
S["ozet"] = {"ilan": len(k), "medyan": float(k["fiyat"].median()), "q1": float(k["fiyat"].quantile(0.25)),
             "q3": float(k["fiyat"].quantile(0.75)), "ev_sahibi": int(k["host_id"].nunique())}
ODA = {"Entire home/apt": "Evin tamamı", "Private room": "Özel oda", "Hotel room": "Otel odası", "Shared room": "Paylaşımlı oda"}
k["oda"] = k["room_type"].map(ODA)
oda = k.groupby("oda")["fiyat"].agg(ilan="size", medyan="median").sort_values("ilan", ascending=False)
S["oda"] = [{"ad": a, "ilan": int(r.ilan), "medyan": float(round(r.medyan))} for a, r in oda.iterrows()]
print(S["ozet"])
oda.round(0)

# %%
ilce = k.groupby("ilce").agg(ilan=("id", "size"), medyan=("fiyat", "median"), kisi=("accommodates", "median"),
                             kisi_basi=("fiyat", lambda s: (s / k.loc[s.index, "accommodates"]).median()))
buyuk = ilce[ilce["ilan"] >= 100].sort_values("medyan", ascending=False)
S["ilce"] = [{"ad": a, "ilan": int(r.ilan), "medyan": float(round(r.medyan)), "kisi": float(r.kisi), "kisi_basi": float(round(r.kisi_basi))}
             for a, r in buyuk.iterrows()]
S["ilce_pay"] = {"ilk3": round(ilce["ilan"].nlargest(3).sum() / len(k) * 100, 1), "ilk3_ad": ilce["ilan"].nlargest(3).index.tolist()}
fig, ax = plt.subplots(figsize=(7, 5))
buyuk["medyan"].sort_values().plot.barh(ax=ax, color=ACCENT, width=0.6)
ax.set(xlabel="Medyan gecelik fiyat (₺)", ylabel="", title="İlçelere göre medyan fiyat (en az 100 ilan)")
plt.tight_layout()
buyuk.round(0)

# %% [markdown]
# Adalar ve Şile açık ara önde; ikisi de sayfiye. Geri kalanında ilçe farkının bir kısmı büyüklükten
# geliyor: Şişli'nin medyanı Kadıköy'den ₺1.500 yüksek, ama Şişli'de tipik ilan 4 kişilik, Kadıköy'de
# 2 kişilik. Kişi başına bakınca ikisi aynı (₺1.390 ve ₺1.405). İlçe tek başına okunursa büyüklük
# etkisini de taşıyor; bu yüzden etkileri ayırmak için modele ihtiyaç var.

# %%
kap = k.assign(kisi=k["accommodates"].clip(upper=8)).groupby("kisi")["fiyat"].agg(ilan="size", medyan="median")
S["kapasite"] = [{"kisi": int(a), "ilan": int(r.ilan), "medyan": float(round(r.medyan))} for a, r in kap.iterrows()]
hs = k.groupby("host_id").size()
S["ev_sahibi"] = {"tek_ilanli_yuzde": round((hs == 1).mean() * 100, 1), "on_ustu_ilan_payi": round(hs[hs >= 10].sum() / len(k) * 100, 1),
                  "en_buyuk": int(hs.max())}
print(S["ev_sahibi"])
kap.round(0)

# %% [markdown]
# Fiyat kapasiteyle düzenli artıyor: 2 kişilik ilanın medyanı ₺2.921, 6 kişiliğin ₺7.006.
#
# Kısa konaklama ilanlarının %44'ü, on ve daha fazla ilanı olan ev sahiplerine ait; en büyük ev
# sahibinin 325 ilanı var. Aynı ev sahibinin ilanları birbirine çok benziyor (aynı bina, aynı
# fiyatlama). Bu, modelin nasıl sınanacağını belirliyor.

# %% [markdown]
# ## 4. Fiyat modeli
#
# Hedef: gecelik fiyatın logaritması. Fiyattan türeyen sütunları (`estimated_revenue_l365d`,
# teklif toplamı) modele almıyorum; alırsam model cevabı görmüş olur.

# %%
KAT = ["ilce", "room_type", "mulk", "izin"]
SAY = ["accommodates", "bedrooms", "beds", "banyo", "ortak_banyo", "latitude", "longitude", "taksim_km",
       "olanak_sayisi"] + [c for c in k if c.startswith("o_")] + [
       "host_is_superhost", "host_listings_count", "hosts_time_as_host_years", "ev_sahibi_istanbulda",
       "minimum_nights", "teklif_gece", "giris_gunu", "availability_365",
       "number_of_reviews", "reviews_per_month", "review_scores_rating", "yorum_var"]
X, y, grup = k[KAT + SAY].copy(), np.log(k["fiyat"]), k["host_id"]
print(X.shape, "eksik:", X.isna().mean()[lambda s: s > 0].round(3).to_dict())

dogrusal = make_pipeline(
    ColumnTransformer([("kat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), KAT),
                       ("say", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), SAY)]),
    Ridge(alpha=3.0))
agac = make_pipeline(
    ColumnTransformer([("kat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), KAT)],
                      remainder="passthrough", verbose_feature_names_out=False),
    HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
                                  l2_regularization=1.0, categorical_features=list(range(len(KAT))), random_state=SEED))


class Taban:
    """İlçe × oda tipinin medyan fiyatı; grup görülmediyse oda tipinin medyanı."""

    def fit(self, X, y):
        d = X.assign(y=y)
        self.g = d.groupby(["ilce", "room_type"])["y"].median()
        self.o = d.groupby("room_type")["y"].median()
        self.m = y.median()
        return self

    def predict(self, X):
        p = pd.Series(list(zip(X["ilce"], X["room_type"])), index=X.index).map(self.g)
        return p.fillna(X["room_type"].map(self.o)).fillna(self.m).to_numpy()


def olc(y, p):
    hata = np.abs(np.exp(p - y) - 1)
    return {"r2": r2_score(y, p), "medyan_hata": float(np.median(hata) * 100), "yuzde25_icinde": float((hata <= 0.25).mean() * 100)}


def cv(model, bolme, gruplar=None):
    tahmin = pd.Series(index=y.index, dtype=float)
    for tr, te in bolme.split(X, y, gruplar):
        model.fit(X.iloc[tr], y.iloc[tr])
        tahmin.iloc[te] = model.predict(X.iloc[te])
    return olc(y, tahmin), tahmin


# %% [markdown]
# ### Doğrulama: rastgele bölme mi, ev sahibine göre bölme mi?
#
# Rastgele bölmede aynı ev sahibinin benzer ilanları hem eğitimde hem testte olur; model fiyatı
# tahmin etmek yerine ev sahibini tanır. Gerçek soru "hiç görmediğim bir ev sahibinin ilanını
# fiyatlayabilir miyim?" olduğu için ilanları ev sahibine göre gruplayarak bölüyorum (5 kat).

# %%
gk, rk = GroupKFold(n_splits=5), KFold(n_splits=5, shuffle=True, random_state=SEED)
sonuc, tahminler = {}, {}
for ad, m in [("taban", Taban()), ("dogrusal", dogrusal), ("agac", agac)]:
    sonuc[ad], tahminler[ad] = cv(m, gk, grup)
    print(ad, {a: round(b, 3) for a, b in sonuc[ad].items()})
rastgele, _ = cv(agac, rk)
print("agac, rastgele bölme:", {a: round(b, 3) for a, b in rastgele.items()})
S["model"] = {ad: {a: round(float(b), 3) for a, b in v.items()} for ad, v in sonuc.items()}
S["model"]["agac_rastgele"] = {a: round(float(b), 3) for a, b in rastgele.items()}
pd.DataFrame(S["model"]).T

# %% [markdown]
# Üç şey görülüyor:
#
# - İlçe ve oda tipinin medyanını söyleyen taban, fiyatı neredeyse hiç açıklamıyor (R² 0,10).
# - Gradyan artırmalı ağaçlar doğrusal modelden belirgin iyi (R² 0,64 ve 0,49); tahminlerin yarısı
#   gerçek fiyatın ±%22'si içinde.
# - Aynı model rastgele bölmeyle ölçülünce R² 0,76 çıkıyor. Aradaki fark modelin başarısı değil;
#   ev sahibini tanımasından geliyor.

# %%
p = tahminler["agac"]
fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(np.exp(y), np.exp(p), s=4, alpha=0.25, color=ACCENT, linewidths=0)
lim = [k["fiyat"].min(), k["fiyat"].max()]
ax.plot(lim, lim, color=GRAY, linewidth=1)
ax.set(xscale="log", yscale="log", xlabel="Gerçek fiyat (₺)", ylabel="Tahmin (₺)", title="Görülmemiş ev sahiplerinde tahmin")
plt.tight_layout()

# Hata hangi fiyat diliminde büyüyor?
dilim = pd.qcut(k["fiyat"], 5, labels=["en ucuz %20", "2", "3", "4", "en pahalı %20"])
hata = (np.exp(p - y) - 1)
dl = pd.DataFrame({"dilim": dilim, "hata": hata}).groupby("dilim", observed=True)["hata"].agg(
    medyan_sapma=lambda s: s.median() * 100, medyan_mutlak=lambda s: s.abs().median() * 100).round(1)
S["dilim"] = [{"ad": str(a), "sapma": float(r.medyan_sapma), "mutlak": float(r.medyan_mutlak)} for a, r in dl.iterrows()]
dl

# %% [markdown]
# Model ortalamaya çekiyor: en ucuz beşte birlik dilimde fiyatı medyan %29 fazla, en pahalı dilimde
# %23 eksik tahmin ediyor. Ortadaki üç dilimde sapma küçük.
#
# ### Fiyatı ne belirliyor?
#
# Değişkenleri anlam gruplarına ayırıp her grubu test verisinde birlikte karıştırıyorum
# (permütasyon önemi). Bir grup karıştırılınca R² ne kadar düşüyorsa model o gruba o kadar yaslanıyor.

# %%
GRUP = {
    "Büyüklük": ["accommodates", "bedrooms", "beds", "banyo"],
    "Konum": ["ilce", "latitude", "longitude", "taksim_km"],
    "Konaklama tipi": ["room_type", "mulk", "ortak_banyo"],
    "Olanaklar": ["olanak_sayisi"] + [c for c in SAY if c.startswith("o_")],
    "Ev sahibi": ["host_is_superhost", "host_listings_count", "hosts_time_as_host_years", "ev_sahibi_istanbulda", "izin"],
    "Yorumlar": ["number_of_reviews", "reviews_per_month", "review_scores_rating", "yorum_var"],
    "Teklifin koşulları": ["minimum_nights", "teklif_gece", "giris_gunu", "availability_365"],
}
assert sorted(sum(GRUP.values(), [])) == sorted(KAT + SAY)
rng = np.random.default_rng(SEED)
dusus = {g: [] for g in GRUP}
for tr, te in gk.split(X, y, grup):
    agac.fit(X.iloc[tr], y.iloc[tr])
    Xt, yt = X.iloc[te], y.iloc[te]
    temel = r2_score(yt, agac.predict(Xt))
    for g, kolonlar in GRUP.items():
        for _ in range(3):
            Xp = Xt.copy()
            Xp[kolonlar] = Xt[kolonlar].to_numpy()[rng.permutation(len(Xt))]
            dusus[g].append(temel - r2_score(yt, agac.predict(Xp)))
onem = pd.Series({g: np.mean(v) for g, v in dusus.items()}).sort_values(ascending=False)
S["onem"] = [{"ad": g, "dusus": round(float(v), 3)} for g, v in onem.items()]
fig, ax = plt.subplots(figsize=(7, 3))
onem.sort_values().plot.barh(ax=ax, color=ACCENT, width=0.6)
ax.set(xlabel="Grup karıştırılınca R² düşüşü", title="Model hangi bilgiye yaslanıyor?")
plt.tight_layout()
onem.round(3)

# %% [markdown]
# Büyüklük açık ara önde; konum ve olanaklar onu izliyor. Konaklama tipi ve ev sahibi bilgisi çok az
# şey ekliyor. Bir uyarı: değişkenler birbiriyle ilişkili (örneğin oda tipi büyüklükle), bu yüzden
# bu sıralama "modelin neye yaslandığını" gösterir, nedensel etkiyi değil.

# %%
# Büyüklük sabitken konum: aynı kapasitedeki ilanlarda merkeze uzaklık
iki = k[(k["room_type"] == "Entire home/apt") & k["accommodates"].between(2, 4)]
uz = iki.groupby(pd.cut(iki["taksim_km"], [0, 2, 5, 10, 20, 200], labels=["0–2", "2–5", "5–10", "10–20", "20+"]), observed=True)["fiyat"].agg(ilan="size", medyan="median")
S["uzaklik"] = [{"ad": str(a), "ilan": int(r.ilan), "medyan": float(round(r.medyan))} for a, r in uz.iterrows()]
uz.round(0)

# %% [markdown]
# 2–4 kişilik evlerde Taksim'e uzaklık tek başına fiyatı sıralamıyor: 5–10 km kuşağı merkezden pahalı.
# Konumun etkisi "merkeze yakınlık" kadar basit değil; Boğaz hattı ve sayfiye ilçeleri de pahalı.

# %%
S["veri"] = {"tarama": "2026-06-30", "kaynak": "Inside Airbnb"}
(OUT / "summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=2), encoding="utf-8")
k.drop(columns=["description", "host_about", "amenities", "price_quote_raw", "picture_url", "host_picture_url"]).to_parquet(OUT / "listings_clean.parquet", index=False)
print("özet ve temiz veri kaydedildi:", len(k), "ilan")

# %% [markdown]
# ## Sonuç
#
# - Ham verideki "gecelik fiyat" iki ayrı şeyi ölçüyordu; ayırmadan yapılan her analiz yanlış çıkardı.
# - Eksik değerlerin hiçbiri rastgele değildi: fiyat ve yatak sayısı tarama kaynağına, puanlar yorum
#   olup olmamasına bağlıydı.
# - Model, hiç görmediği ev sahiplerinin ilanlarında fiyatı medyan %22 sapmayla tahmin ediyor.
#   Rastgele bölmeyle ölçülseydi olduğundan iyi görünecekti (%16).
# - Modelin en çok yaslandığı bilgi büyüklük; konum ve olanaklar ikinci sırada. Ev sahibi bilgisi
#   çok az şey ekliyor.
#
# **Sınırlar:** Tek bir günün taraması; fiyatlar ilan fiyatı, gerçekleşen satış fiyatı değil. Teklifler
# farklı giriş günlerine ait. Uzun konaklama pazarı bu modelin dışında.
