# Olist siparişlerinde düşük puan tahmini

**FET445 Veri Madenciliği · Sudenaz Ebrar Çoban**

## Temel bulgu

Eğitim kümesinde en yüksek ortalama doğrulama AP değerini **HGB-T** elde etti (0,4820 ± 0,0103). Bu deneyde HistGradientBoosting 135 sütun kullandı. Testte AP 0,4841, ROC-AUC 0,7621, kesinlik %43,68 ve duyarlılık %50,53 oldu. Model, 2.454 düşük puanlı siparişin 1.240 tanesini saptadı. 1.214 olay gözden kaçtı ve 1.599 yanlış alarm üretildi.

Testte Dummy AP 0,128046 olduğundan AP hedefi 0,256092 olarak hesaplandı. Öğrenen modellerin sekiz sürümünden **8 tanesi** bu hedefi ve en az %50 duyarlılığı birlikte karşıladı. 

Birincil modelin AP değeri Dummy değerinin 3,78 katıdır. Duyarlılık hedefi ile gözlenen duyarlılık arasındaki fark 0,53 yüzde puandır. Bu sonuç, farklı bir sipariş grubunda aynı eşiğin %50 duyarlılığı garanti edeceği anlamına gelmez.

## Deney düzeni

Teslimat sonrasında 1–2 yıldızlı yorum olasılığı incelendi. Olist verisinde 95.824 sipariş ve 27 kaynak öznitelik vardır. Hedef ile satın alma zaman damgası dışarıda bırakıldı. Sabit tohum 42 ile hedefe göre tabakalı bölme 76.659 eğitim ve 19.165 test gözlemi verdi. Eğitimde karıştırılmış beş katlı StratifiedKFold kullanıldı. Veri ve sıralı indeks özetleri ekip kayıtlarıyla eşleşti.

Medyan ve kategori düzeyleri yalnızca ilgili eğitim katında öğrenildi. Seyrek kategoriler 100 gözlem sınırıyla birleştirildi. Her Pipeline içinde ANOVA koşulu sabit ve geçersiz sütunları eledi, ardından SelectKBest ile F skoruna göre 10, 20, 30, 50 veya 75 gösterge ve sayısal sütun seçti. LR girdileri ölçeklendi. F değerleri tek değişkenli ayrışmayı ölçer. Etkileşimler gözden kaçabilir. Çoklu sınama düzeltmesi uygulanmadığından p değerleri çıkarımsal kanıt olarak kullanılmadı.

Model başına iki hiperparametre paketi, filtresiz ve beş filtreli koşulda tarandı. Dummy sabit sınıf önsellerini kullandı. 49 adayın 245 kat eğitimi arama.csv içinde özetlendi. k=0 filtresiz koşulu belirtir. Karşılaştırmada temel ölçü, projenin PR-AUC olarak kullandığı Average Precision (AP) değeridir. Ortalamalar beş katın aritmetik ortalaması, SS ise ddof=0 ile hesaplanan standart sapmadır.

En yüksek ortalama doğrulama AP değerleriyle seçilen sürümlerde eşik, kat dışında üretilmiş eğitim olasılıklarında en az %50 duyarlılık koşuluyla kesinliği en yüksek yapan değerdir. Eşitlikte önce yüksek duyarlılık, sonra yüksek eşik tercih edildi. Dummy 0,5 eşiğini kullandı. Dokuz karar test değerlendirmesinden önce egitim_plani.json dosyasına yazıldı. Test değerlerine göre karar güncellenmedi.

## Eğitim ve doğrulama

DT karar ağacını, LR lojistik regresyonu, RF Random Forest’ı, HGB HistGradientBoosting’i gösterir. T tüm sütunları, A ANOVA alt kümesini belirtir. Süre, tam eğitim kümesindeki tek Pipeline uyumunun saniye cinsinden duvar saati ölçümüdür.

| Deney | Sütun | Ayar | Eşik | Eğitim AP | CV AP ± SS | Fark | Süre (sn) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dummy | 135 | 1 | 0,500000 | 0,1281 | 0,1281 ± 0,0000 | 0,0000 | 0,623 |
| DT-T | 135 | 1 | 0,580352 | 0,4768 | 0,4537 ± 0,0075 | 0,0231 | 2,426 |
| DT-A | 50 | 1 | 0,573838 | 0,4762 | 0,4541 ± 0,0068 | 0,0220 | 2,320 |
| LR-T | 135 | 1 | 0,542512 | 0,4278 | 0,4240 ± 0,0087 | 0,0038 | 2,223 |
| LR-A | 30 | 1 | 0,530048 | 0,4254 | 0,4248 ± 0,0065 | 0,0006 | 1,423 |
| RF-T | 135 | 2 | 0,491743 | 0,7191 | 0,4726 ± 0,0088 | 0,2465 | 32,129 |
| RF-A | 30 | 1 | 0,533964 | 0,5708 | 0,4733 ± 0,0095 | 0,0975 | 20,231 |
| HGB-T | 135 | 2 | 0,172599 | 0,5704 | 0,4820 ± 0,0103 | 0,0884 | 6,054 |
| HGB-A | 75 | 1 | 0,172477 | 0,5224 | 0,4806 ± 0,0095 | 0,0418 | 1,773 |

En geniş eğitim–doğrulama AP farkı **RF-T** deneyinde görüldü (0,7191 − 0,4726 = 0,2465). Bu fark, modelin eğitim örneklerine daha fazla uyum sağladığına işaret eder. Aşırı öğrenme değerlendirmesinde fark ile doğrulama performansı birlikte ele alınmalıdır. Küçük fark tek başına güçlü tahmin anlamına gelmez.

![Eğitim ve doğrulama](figures/07_asiri_ogrenme.png)

### Hiperparametre araması

Aşağıdaki iki paket hem T hem A sürümlerinde aynı sırayla denendi. Tüm algoritmalarda random_state=42 olarak belirlendi. Kalan ayarlarda ilgili scikit-learn sürümünün varsayılan değerleri kullanıldı.

| Model | Ayar 1 | Ayar 2 |
|---|---|---|
| DT | `max_depth=8, min_samples_split=400, min_samples_leaf=30, class_weight=balanced` | `max_depth=6, min_samples_split=400, min_samples_leaf=80, class_weight=balanced` |
| LR | `C=0.01, solver=lbfgs, max_iter=1500, class_weight=balanced` | `C=1.0, solver=lbfgs, max_iter=1500, class_weight=balanced` |
| RF | `n_estimators=60, max_depth=12, min_samples_leaf=15, max_features=sqrt, class_weight=balanced, n_jobs=1` | `n_estimators=60, max_depth=18, min_samples_leaf=5, max_features=sqrt, class_weight=balanced, n_jobs=1` |
| HGB | `max_iter=90, learning_rate=0.08, max_leaf_nodes=15, l2_regularization=2.0, early_stopping=False` | `max_iter=90, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, early_stopping=False` |

## Sabit test kümesindeki sonuçlar

| Deney | AP | ROC-AUC | Doğruluk | Kesinlik | Duyarlılık | F1 | AP / Dummy | Sağlanan hedef |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Dummy | 0,1280 | 0,5000 | 0,8720 | 0,0000 | 0,0000 | 0,0000 | 1,00 | Hiçbiri |
| DT-T | 0,4621 | 0,7537 | 0,8369 | 0,3969 | 0,5269 | 0,4527 | 3,61 | İkisi de |
| DT-A | 0,4574 | 0,7505 | 0,8375 | 0,3975 | 0,5212 | 0,4510 | 3,57 | İkisi de |
| LR-T | 0,4199 | 0,7548 | 0,8358 | 0,3919 | 0,5110 | 0,4436 | 3,28 | İkisi de |
| LR-A | 0,4212 | 0,7490 | 0,8375 | 0,3954 | 0,5094 | 0,4452 | 3,29 | İkisi de |
| RF-T | 0,4797 | 0,7580 | 0,8471 | 0,4200 | 0,5094 | 0,4604 | 3,75 | İkisi de |
| RF-A | 0,4743 | 0,7550 | 0,8498 | 0,4272 | 0,5077 | 0,4640 | 3,70 | İkisi de |
| HGB-T | 0,4841 | 0,7621 | 0,8532 | 0,4368 | 0,5053 | 0,4685 | 3,78 | İkisi de |
| HGB-A | 0,4828 | 0,7647 | 0,8517 | 0,4322 | 0,5053 | 0,4659 | 3,77 | İkisi de |

Dummy tüm siparişleri çoğunluk sınıfına atayarak %87,20 doğruluk sağladı ancak düşük puanlı hiçbir siparişi yakalayamadı. Bu nedenle dengesiz sınıflarda doğruluğun yanında pozitif sınıfın kesinliği ve duyarlılığı da incelendi. Pozitif tahmini olmayan durumda kesinlik ve F1 sıfır olarak kaydedildi. Hedefler yuvarlanmamış skorlarla denetlendi.

![Test ölçütleri](figures/01_performans.png)

## ANOVA ile öznitelik seçimi

Farklar ANOVA sonrası değerden filtresiz değer çıkarılarak hesaplandı. Aynı ayar sütununda, ANOVA sürümünün hiperparametreleri filtresiz sürümde de kullanıldı.

| Model | k | CV AP farkı | Aynı ayarda CV AP farkı ± SS | Artış görülen kat | Test AP farkı | Test duyarlılık farkı |
|---|---:|---:|---:|---:|---:|---:|
| DT | 50 | 0,00041 | 0,00041 ± 0,00104 | 4/5 | -0,00473 | -0,00570 |
| LR | 30 | 0,00079 | 0,00079 ± 0,00320 | 2/5 | 0,00131 | -0,00163 |
| RF | 30 | 0,00065 | 0,00214 ± 0,00208 | 4/5 | -0,00542 | -0,00163 |
| HGB | 75 | -0,00138 | 0,00115 ± 0,00223 | 3/5 | -0,00134 | 0,00000 |

ANOVA sonrasında ortalama doğrulama AP değeri 3 modelde arttı, 1 modelde azaldı. Test AP değeri ise 1 modelde arttı. Daha az sütun kullanılması, sıralama başarısının da artacağını garanti etmez. Katların eğitim bölümleri örtüştüğünden küçük farklardan istatistiksel üstünlük çıkarılamaz.

Karar ağacında doğrulama AP farkı 0,00041, test AP farkı -0,00473 oldu. Lojistik regresyonda 30 sütunla test AP farkı 0,00131 düzeyinde kaldı. Bu iki modelde filtre öncesi ve sonrasında aynı hiperparametre paketi seçildi.

Random Forest için eğitim–doğrulama farkı 0,2465 değerinden 0,0975 değerine, HistGradientBoosting için 0,0884 değerinden 0,0418 değerine indi. Her iki topluluk modelinde ayar paketi de değiştiği için farktaki düşüş yalnızca filtreye bağlanamaz. HistGradientBoosting için aynı ayarda ANOVA etkisi 0,00115 iken ayrı ayrı ayarlanan sürümlerde -0,00138 oldu. Bu karşılaştırma, öznitelik seçiminin sonucunun model karmaşıklığına bağlı olabileceğini gösterir.

Tam eğitim kümesinde en yüksek F skoruna sahip ilk beş sütun `num__is_late`, `num__delivery_days`, `num__delay_days`, `num__carrier_days`, `num__n_items` oldu. Bu sıralama nedensellik veya etkinin yönü hakkında bilgi vermez.

![ANOVA farkları](figures/04_anova.png)

## Sınırlılıklar ve yeniden üretim

Aynı beş kat ayar aramasında ve OOF eşiği belirlemede kullanıldı. Dolayısıyla CV sonuçları seçim iyimserliği içerebilir. Ortak test önceki proje deneylerinde de kullanıldı. Sonuçlar yeni, dış bir örneklemde doğrulanmış sayılmaz. Rastgele bölme zamansal değişimi sınamaz. Teslimat süresi ve gecikme alanları nedeniyle tahminler sipariş anına genellenemez.

Taramanın toplam duvar saati 811,0 saniyedir. Katlar en fazla dört iş parçacığında paralel yürütüldü. Süreler bilgisayar yüküne bağlıdır. Çalışma ortamında scikit-learn 1.10.0 kullanıldı. 1.10.0 sürümü, LR için C parametresinin ileride kaldırılacağı uyarısını verir. Yeniden üretimde egitim_plani.json içindeki ortam sürümleri ve ayarlar kullanılabilir.

Kaynak sürüm `31058ec948618607121b8ba742426d82628980d6`  
Veri SHA-256 `b778a4cef4b6ad04dbccca7c8ec0d81e4f4e5cc53ca4b94c57ffd4cb47654df7`  
Bölme SHA-256 `d3f8b0ef91ba2bf86202f54245fc7a10bbf6a4c86dba8b4278fc952940cf4d55`

Veri kaynağı [Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) ve proje ekibinin 01 numaralı defterde ürettiği orders_clean.csv dosyasıdır.

## Ek grafikler

![ROC eğrileri](figures/02_roc.png)

![PR eğrileri](figures/03_pr.png)

![Matrisler](figures/05_matrisler.png)

![Eğitim süreleri](figures/06_sureler.png)
