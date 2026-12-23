# Olist · Müşteri memnuniyetsizliği tahmini

**Elif Bozdemir · DataTrio · FET445 Veri Madenciliği · İstanbul Topkapı Üniversitesi**

**Random Forest tüm özniteliklerle testte 0,48068 Average Precision (AP) elde etti.** Eğitimde F1’e göre belirlenen ana eşik yanlış alarmları azalttı ancak düşük puanlı siparişlerin %46,21’ini yakaladı. Önceden belirlenen recall koşullu alternatif bu oranı %51,87’ye çıkardı. Test sonuçları model veya karar kuralı seçiminde kullanılmadı.

Hedef, teslim edilen bir siparişin 1–2 yıldız almasıdır. Ortak CSV’nin 95.824 satırı, sınıf dağılımını koruyarak 76.659 eğitim ve 19.165 test siparişine ayrıldı. Sabit tohum 42’dir. Beş katlı doğrulamada ön işleme ve varsa öznitelik seçimi yalnızca ilgili öğrenme bölümünde yapıldı. Testteki 2.454 düşük puanlı sipariş, örneklemin %12,805’ini oluşturuyor.

### Dokuz deney · Eğitim verisinde beş katlı doğrulama

| Model | Seçim | Sütun | AP | ROC-AUC | F1 | Recall | Precision | Süre (sn) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random Forest | Yok | 135 | 0,4760 ± 0,0078 | 0,7603 ± 0,0057 | 0,4575 ± 0,0054 | 0,5135 ± 0,0116 | 0,4127 ± 0,0059 | 443,19 |
| Extra Trees | Yok | 135 | 0,4698 ± 0,0092 | 0,7591 ± 0,0050 | 0,4665 ± 0,0052 | 0,4704 ± 0,0053 | 0,4628 ± 0,0091 | 550,00 |
| Random Forest | RF gömülü | 16 | 0,4626 ± 0,0076 | 0,7555 ± 0,0065 | 0,4499 ± 0,0046 | 0,5240 ± 0,0108 | 0,3943 ± 0,0073 | 400,00 |
| Extra Trees | RF gömülü | 16 | 0,4597 ± 0,0076 | 0,7530 ± 0,0046 | 0,4529 ± 0,0041 | 0,5036 ± 0,0107 | 0,4119 ± 0,0091 | 219,16 |
| Karar ağacı | Yok | 135 | 0,4455 ± 0,0041 | 0,7438 ± 0,0049 | 0,4432 ± 0,0104 | 0,5224 ± 0,0101 | 0,3855 ± 0,0196 | 161,07 |
| Karar ağacı | RF gömülü | 16 | 0,4401 ± 0,0051 | 0,7433 ± 0,0041 | 0,4316 ± 0,0093 | 0,5383 ± 0,0109 | 0,3608 ± 0,0164 | 242,45 |
| Lojistik regresyon | Yok | 135 | 0,4258 ± 0,0084 | 0,7529 ± 0,0029 | 0,4222 ± 0,0039 | 0,5429 ± 0,0080 | 0,3455 ± 0,0025 | 44,33 |
| Lojistik regresyon | RF gömülü | 16 | 0,4093 ± 0,0084 | 0,7451 ± 0,0047 | 0,4275 ± 0,0036 | 0,5363 ± 0,0073 | 0,3556 ± 0,0074 | 43,43 |
| Dummy | Yok | 135 | 0,1281 ± 0,0000 | 0,5000 ± 0,0000 | 0,0000 ± 0,0000 | 0,0000 ± 0,0000 | 0,0000 ± 0,0000 | 7,46 |

**Değerlendirme.** Değerler ortalama ± katlar arası standart sapmadır. F1, recall ve precision varsayılan karar kuralına aittir. Tüm öznitelikli Random Forest, ortalama 0,47599 AP ile CV birincisi oldu. Hiperparametre seçimi aynı katlarda yapıldığından bu değerler iyimser olabilir. Sütun sayısı tam eğitimdeki dönüşüme aittir. Dummy girdileri kararında kullanmaz.

![Kat ortalamaları ve standart sapmalar](figures/02_cv_ortalama_std.png)

### Seçimin etkisi ve aşırı öğrenme

| Model | AP farkı | Eğitim − CV AP · tümü | Eğitim − CV AP · seçimli | Süre farkı (sn) |
| --- | --- | --- | --- | --- |
| Lojistik regresyon | -0,01649 | 0,00216 | -0,00117 | -0,90 |
| Karar ağacı | -0,00543 | 0,01589 | 0,01763 | 81,38 |
| Random Forest | -0,01343 | 0,11783 | 0,10892 | -43,18 |
| Extra Trees | -0,01005 | 0,24508 | 0,20720 | -330,84 |

**Değerlendirme.** Farklar seçimli sonuçtan tüm sütunlu sonuç çıkarılarak hesaplandı. 27 ham değişken kodlama ile 135 sütuna çıktı. RF SelectFromModel tam eğitimde 16 sütun tuttu. On kat çifti için ortalama Jaccard benzerliği 0,96471 idi. Seçim her modelde beş katın tamamında AP’yi düşürdü. Random Forest’ta AP 0,47599’dan 0,46256’ya geriledi ancak recall %51,35’ten %52,40’a çıktı. Eğitim ve doğrulama farkı iki topluluk modelinde de küçüldü. Extra Trees’te 0,20720 düzeyinde kaldığı için aşırı öğrenme riski sürüyor. Karar ağacında süre arttı. Aramalar ayrı optimize edildi ve önbellekten etkilendi. Ortak seçim hazırlığı 83,21 saniye sürdü ve model sürelerine eklenmedi.

![Seçimin etkisi](figures/07_cv_secim.png)

![Eğitim ve doğrulama farkları](figures/08_cv_egitim.png)

![Hesaplama süreleri](figures/09_sureler.png)

![Seçim kararlılığı](figures/12_secim_kararliligi.png)

### Beş model · Bağımsız testte önceden belirlenen ana kararlar

| Model | Kural | AP | ROC-AUC | F1 | Recall | Precision | Accuracy | AP − Dummy | Uyarlama (sn) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dummy | Varsayılan | 0,12805 | 0,50000 | 0,00000 | 0,00000 | 0,00000 | 0,87195 | 0,00000 | 0,26 |
| Lojistik regresyon | Varsayılan | 0,42349 | 0,75427 | 0,42815 | 0,56031 | 0,34643 | 0,80835 | 0,29545 | 1,12 |
| Karar ağacı | Varsayılan | 0,44978 | 0,74690 | 0,44774 | 0,52282 | 0,39152 | 0,83486 | 0,32173 | 1,27 |
| Random Forest | Maksimum F1 | 0,48068 | 0,76116 | 0,47547 | 0,46210 | 0,48964 | 0,86945 | 0,35263 | 17,02 |
| Extra Trees | Varsayılan | 0,47147 | 0,75776 | 0,46324 | 0,47881 | 0,44864 | 0,85792 | 0,34343 | 39,24 |

**Değerlendirme.** Her ailede eğitim CV’si tüm öznitelikli hattı seçti. Beş hat da 27 ham, kodlama sonrası 135 sütun kullandı. Tam eğitimde tek uyarlama sürelerinin toplamı 58,92 saniyedir. Dummy düşük puanlı hiçbir siparişi bulamadığı hâlde %87,20 doğruluk elde etti. Sınıf dengesizliğinde accuracy tek başına yeterli değildir. Random Forest’ın AP’si Dummy’nin 3,75 katı ve CV ortalamasından 0,00469 yüksektir. Bu fark tek bir test bölmesinde gözlenmiştir.

### Proje hedefleri

AP hedefi testteki pozitif sınıf oranının iki katı, yani **0,25609** değeridir. Diğer hedef, en az %50 recall sağlanırken precision değerinin temel oranın belirgin biçimde üzerinde kalmasıdır. Precision için ek bir sayısal marj tanımlanmadı. Dört öğrenen model de AP hedefini geçti. Lojistik regresyon ve karar ağacı kendi varsayılan kararlarıyla iki hedefi birlikte karşıladı. Extra Trees ve Random Forest’ın ana kuralı recall hedefinin altında kaldı. Dummy hiçbir hedefi karşılamadı.

![Model AP değerleri](figures/01_test_ap.png)

![ROC eğrileri](figures/03_test_roc.png)

![Precision-recall eğrileri](figures/04_test_pr.png)

### Random Forest · Eğitimde sabitlenen üç eşik

| Kural | Eşik | Precision | Recall | F1 | Accuracy | TN | FP | FN | TP | İki hedef |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Varsayılan | 0,500000000 | 0,40402 | 0,52486 | 0,45658 | 0,84002 | 14811 | 1900 | 1166 | 1288 | Evet |
| Maksimum F1 | 0,605773499 | 0,48964 | 0,46210 | 0,47547 | 0,86945 | 15529 | 1182 | 1320 | 1134 | Hayır |
| Recall koşullu | 0,509539221 | 0,41385 | 0,51874 | 0,46040 | 0,84430 | 14908 | 1803 | 1181 | 1273 | Evet |

**Değerlendirme.** Varsayılan kural olasılık 0,50’yi aştığında pozitif sınıfı seçer. Eğitim OOF eşiklerinde eşitlik pozitiftir. Ana eşik, varsayılana göre 718 yanlış alarmı önledi ancak 154 ek düşük puanlı siparişi kaçırdı. Recall koşullu alternatif, ana karara göre 139 ek düşük puanlı siparişi 621 ek yanlış alarm karşılığında buldu. Varsayılan ve alternatif iki hedefi de karşıladı. Ana karar değişmedi. Üç kural aynı olasılıkları kullandığı için AP ve ROC-AUC aynıdır.

![Random Forest karışıklık matrisleri](figures/05_rf_matris.png)

![Üç sabit eşik](figures/06_rf_kararlar.png)

### Hata analizi · Random Forest ana kararı

| Grup | Sipariş | Geciken | Çok satıcılı | Medyan teslimat (gün) | Medyan ürün adedi | Medyan kargo (BRL) |
| --- | --- | --- | --- | --- | --- | --- |
| Doğru negatif | 15529 | %2,15 | %0,03 | 9,47 | 1 | 16,64 |
| Yanlış pozitif | 1182 | %32,15 | %12,10 | 15,82 | 2 | 33,05 |
| Yanlış negatif | 1320 | %4,85 | %0,15 | 11,03 | 1 | 17,15 |
| Doğru pozitif | 1134 | %69,40 | %9,79 | 28,99 | 1 | 23,20 |

**Değerlendirme.** Gerçek puanı 3–5 yıldız olan siparişler arasında yanlış alarmlarda gecikme ve çok satıcılı sipariş oranları doğru negatiflerden yüksekti. Gerçek puanı 1–2 yıldız olanların kaçırılan bölümünde medyan teslimat 11,03 gün, doğru yakalanan bölümünde 28,99 gündü. Kaçırılan siparişlerin %95,15’i zamanında teslim edilmişti. Hata grupları aynı gerçek sınıftaki doğru kararlarla karşılaştırıldı. Bu betimleyici farklar yeniden optimizasyonda kullanılmadı.

### Öznitelik önemleri ve sınırlılıklar

Tam eğitimde Gini önemlerinin %31,28’i gecikme süresine, %15,90’ı teslimat süresine, %14,62’si gecikme göstergesine aittir. Bu üç ilişkili değişkenin toplam payı %61,81’dir. Kategorilere ait sütunlar gerçek kodlayıcı adlarıyla ham değişkenlere eşlendi. Örneğin ürün kategorisinin toplulaştırılmış payı %1,76 oldu. Çok sayıda bölünme noktası olan değişkenler avantaj kazanabilir. İlişkili sütunlar aynı bilgiyi paylaşabilir. Önemler yön veya nedensel etki göstermez.

- Teslim edilmiş ve değerlendirilmiş siparişlerle sınırlı örneklem, değerlendirme bırakmayan müşterileri temsil etmeyebilir.
- Gecikme, taşıma ve teslimat süreleri ancak teslimat sonrasında bilinir. Sonuçlar sipariş anındaki tahmin başarısı olarak kullanılamaz. Yorumun zamanıyla girdilerin erişilebilirliği uygulama öncesinde denetlenmelidir.
- Rastgele tabakalı tek bir bölme gelecekteki siparişleri, dönemsel değişimi veya müşteri ve satıcı gruplarına genellemeyi sınamaz. Model farkları için istatistiksel üstünlük iddiasında bulunulamaz.
- Ana eşik beş dış ve beş iç katlı eğitim OOF tahminlerinde F1’i en yükseğe çıkardı. Bu eşik, müdahale kapasitesi veya yanlış karar maliyetleri için ayrıca optimize edilmedi.

![Kodlanmış sütun önemleri](figures/10_rf_kodlanmis.png)

![Ham öznitelik önemleri](figures/11_rf_ham.png)

## Dosyalar ve yeniden üretilebilirlik

[Grup raporuna eklenecek akademik bölüm, kaynaklar ve temiz klon adımları](elif_rapor.md)

- [Dokuz CV deneyi](cv_deneyler.csv), [eşleştirilmiş seçim farkları](cv_secim_farki.csv), [seçim sıklığı](secim_sikligi.csv) ve [kat benzerlikleri](secim_kararliligi.csv)
- [Beş ana test kararı](final_test.csv), [tüm kararlar ve CV karşılaştırması](model_karsilastirma.csv), [sınıflandırma raporları](siniflandirma_raporu.csv) ve [karışıklık matrisleri](karisiklik_matrisleri.csv)
- [Eğitim OOF eşikleri](oof_esikler.csv), [üç sabit kuralın test sonuçları](rf_esikler.csv) ve [toplu hata profilleri](rf_hata_profili.csv)
- [Kodlanmış sütunlar](rf_onem_kodlanmis.csv), [ham değişkenler](rf_onem_ham.csv), [deney özeti ve parametreler](sonuclar.json) ve [Elif’in defteri](../../notebooks/08_elif_random_forest.ipynb)

Bu klasör sadece toplu sonuçlar içerir. Tablolar ve görseller doğrudan okunabilir. Model eğitimini tekrar başlatmadan dışa aktarmak için aynı sürümlerin ve yerel doğrulama kayıtlarının bulunduğu ortamda defterin 19. bölümündeki `export_delivery` işlevi kullanılabilir. Ham CSV, örnek bazlı tahminler ve özel deney kayıtları teslim paketine dahil değildir. Testi yeniden çalıştırmaya gerek yoktur.

`cv_` alanları eğitim içi ölçümleri, `test_` alanları sabitlenmiş kararlarla bağımsız test ölçümlerini gösterir. `gain_` sütunları ilgili aşamadaki Dummy farkını, `gap_` sütunları kat içi eğitimden doğrulamaya düşüşü gösterir. Varsayılan Dummy’nin precision değeri pozitif tahmin olmadığı için sıfır kabul edildi. Süreler saniyedir. Kimlikler ve sürümler `sonuclar.json` içinde yer alır.
