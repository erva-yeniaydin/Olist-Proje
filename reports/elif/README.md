# Olist siparişlerinde düşük puan tahmini

**Elif Bozdemir · DataTrio · FET445 Veri Madenciliği · İstanbul Topkapı Üniversitesi**

**Tüm öznitelikleri kullanan Random Forest, bağımsız testte 0,48068 Average Precision (AP) elde etti.** F1’e göre seçilen ana eşikte model düşük puanlı siparişlerin %46,21’ini yakaladı ve %50 duyarlılık hedefine ulaşamadı. Önceden belirlenen alternatif eşik, %51,87 duyarlılıkla iki proje hedefini de karşıladı.

Amaç, teslimat tamamlandığında hangi siparişlerin 1–2 yıldız alacağını tahmin etmekti. Sınıf oranları korunarak 95.824 sipariş, 76.659 eğitim ve 19.165 test örneğine ayrıldı (`random_state=42`). Test kümesindeki 2.454 düşük puanlı siparişin oranı %12,805’ti.

## Beş katlı çapraz doğrulama

Ön işleme ve öznitelik seçimi her katın yalnızca eğitim bölümünde yapıldı. Değerler beş katın ortalamasını ve standart sapmasını gösterir. F1, duyarlılık (recall) ve kesinlik (precision) varsayılan karara aittir.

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

En yüksek ortalama çapraz doğrulama (CV) AP’si 0,47599 ile tüm öznitelikleri kullanan Random Forest’a aitti. Aynı katlarda hiperparametre seçimi yapılması bu değerleri iyimser gösterebilir. Sütun sayıları tam eğitim kümesine aittir. Dummy yalnızca sınıf oranlarını kullanır.

![Kat ortalamaları ve standart sapmalar](figures/02_cv_ortalama_std.png)

### Öznitelik seçimi ve aşırı öğrenme

Random Forest tabanlı `SelectFromModel`, 27 ham değişkenden üretilen 135 sütunun 16’sını seçti. On kat çiftinde ortalama Jaccard benzerliği 0,96471 oldu. AP ve süre farkları, seçilmiş özniteliklerle alınan sonuçlardan tüm özniteliklerle alınan sonuçlar çıkarılarak hesaplandı.

| Model | AP farkı | Eğitim − CV AP · tümü | Eğitim − CV AP · seçimli | Süre farkı (sn) |
| --- | --- | --- | --- | --- |
| Lojistik regresyon | -0,01649 | 0,00216 | -0,00117 | -0,90 |
| Karar ağacı | -0,00543 | 0,01589 | 0,01763 | 81,38 |
| Random Forest | -0,01343 | 0,11783 | 0,10892 | -43,18 |
| Extra Trees | -0,01005 | 0,24508 | 0,20720 | -330,84 |

Seçilen sütunlar büyük ölçüde aynı kaldı, ancak dört modelin her birinde beş katın tamamında AP düştü. Random Forest’ta AP 0,47599’dan 0,46256’ya inerken duyarlılık %51,35’ten %52,40’a çıktı.

İki topluluk modelinde de eğitim ve doğrulama AP’si arasındaki fark küçüldü. Extra Trees’te 0,20720’lik fark hâlâ aşırı öğrenme riskine işaret ediyor. Karar ağacının eğitim süresi uzadı. Süreleri model ayarları ve önbellek kullanımı da etkiledi. Ortak seçim hazırlığı 83,21 saniye sürdü ve model sürelerine eklenmedi.

![Seçimin etkisi](figures/07_cv_secim.png)

![Eğitim ve doğrulama farkları](figures/08_cv_egitim.png)

![Hesaplama süreleri](figures/09_sureler.png)

![Seçim kararlılığı](figures/12_secim_kararliligi.png)

## Bağımsız test sonuçları

CV sonuçlarına göre her model ailesinde tüm öznitelikler tercih edildi. Testten önce Random Forest için maksimum F1 eşiği, diğer modeller için varsayılan kural belirlendi.

| Model | Kural | AP | ROC-AUC | F1 | Recall | Precision | Accuracy | AP − Dummy | Uyarlama (sn) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dummy | Varsayılan | 0,12805 | 0,50000 | 0,00000 | 0,00000 | 0,00000 | 0,87195 | 0,00000 | 0,26 |
| Lojistik regresyon | Varsayılan | 0,42349 | 0,75427 | 0,42815 | 0,56031 | 0,34643 | 0,80835 | 0,29545 | 1,12 |
| Karar ağacı | Varsayılan | 0,44978 | 0,74690 | 0,44774 | 0,52282 | 0,39152 | 0,83486 | 0,32173 | 1,27 |
| Random Forest | Maksimum F1 | 0,48068 | 0,76116 | 0,47547 | 0,46210 | 0,48964 | 0,86945 | 0,35263 | 17,02 |
| Extra Trees | Varsayılan | 0,47147 | 0,75776 | 0,46324 | 0,47881 | 0,44864 | 0,85792 | 0,34343 | 39,24 |

27 ham öznitelikten üretilen 135 sütunla beş modelin yeniden eğitimi 58,92 saniye sürdü. Random Forest’ın test AP’si Dummy’nin 3,75 katıydı ve kendi CV ortalamasını 0,00469 aştı. Dummy düşük puanlı siparişlerin hiçbirini bulamamasına rağmen %87,20 doğruluğa ulaştı. Bu örnek, dengesiz sınıflarda doğruluğun tek başına yanıltıcı olabileceğini gösteriyor.

### Proje hedefleri

AP için alt sınır, test kümesindeki düşük puan oranının iki katıydı (**0,25609**). İkinci hedef, en az %50 duyarlılığa ulaşırken kesinliğin düşük puan oranının belirgin biçimde üzerinde olmasıydı. Kesinlik için ayrıca bir sınır tanımlanmadı.

Dummy dışındaki dört model AP hedefine ulaştı. Ana karar kurallarıyla iki hedefi birlikte karşılayan modeller lojistik regresyon ve karar ağacıydı. Extra Trees ve Random Forest duyarlılık hedefinin altında kaldı.

![Model AP değerleri](figures/01_test_ap.png)

![ROC eğrileri](figures/03_test_roc.png)

![Precision-recall eğrileri](figures/04_test_pr.png)

### Random Forest için üç karar eşiği

Ana ve alternatif eşikler, eğitim kümesinde beş dış ve beş iç katla elde edilen kat dışı (OOF) olasılıklardan seçildi. Varsayılan kuralda olasılık 0,50’yi aşmalıdır. OOF eşiklerinde eşitlik de pozitif kabul edilir.

| Kural | Eşik | Precision | Recall | F1 | Accuracy | TN | FP | FN | TP | İki hedef |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Varsayılan | 0,500000000 | 0,40402 | 0,52486 | 0,45658 | 0,84002 | 14811 | 1900 | 1166 | 1288 | Evet |
| Maksimum F1 | 0,605773499 | 0,48964 | 0,46210 | 0,47547 | 0,86945 | 15529 | 1182 | 1320 | 1134 | Hayır |
| Recall koşullu | 0,509539221 | 0,41385 | 0,51874 | 0,46040 | 0,84430 | 14908 | 1803 | 1181 | 1273 | Evet |

Ana eşikte model varsayılan karara göre 718 daha az yanlış alarm verdi, ancak 154 düşük puanlı siparişi daha kaçırdı. Alternatif eşikte ana karara göre 139 ek sipariş doğru belirlendi ve 621 ek yanlış alarm oluştu. Varsayılan ve alternatif kurallar iki hedefi de karşıladı. Sıralama değişmediği için AP ve ROC-AUC aynı kaldı. Testte yeni eşik aranmadı.

![Random Forest karışıklık matrisleri](figures/05_rf_matris.png)

![Üç sabit eşik](figures/06_rf_kararlar.png)

### Random Forest’ın ana eşikte yaptığı hatalar

| Grup | Sipariş | Geciken | Çok satıcılı | Medyan teslimat (gün) | Medyan ürün adedi | Medyan kargo (BRL) |
| --- | --- | --- | --- | --- | --- | --- |
| Doğru negatif | 15529 | %2,15 | %0,03 | 9,47 | 1 | 16,64 |
| Yanlış pozitif | 1182 | %32,15 | %12,10 | 15,82 | 2 | 33,05 |
| Yanlış negatif | 1320 | %4,85 | %0,15 | 11,03 | 1 | 17,15 |
| Doğru pozitif | 1134 | %69,40 | %9,79 | 28,99 | 1 | 23,20 |

3–5 yıldız alan siparişlerde gecikme ve birden fazla satıcıdan alışveriş, yanlış pozitiflerde doğru negatiflere göre daha yaygındı. 1–2 yıldız alanlarda medyan teslimat süresi modelin kaçırdığı grupta 11,03 gün, doğru bulduğu grupta 28,99 gündü. Kaçırılan siparişlerin %95,15’i zamanında teslim edilmişti.

## Öznitelik önemleri

Gini safsızlığındaki azalmaya dayalı toplam önemin %31,28’i gecikme süresine, %15,90’ı teslimat süresine ve %14,62’si gecikme göstergesine aitti. Yuvarlanmamış değerlerle toplam payları %61,81’di. Ürün kategorisine ait göstergelerin toplam payı %1,76 oldu.

İlişkili değişkenler aynı bilgiyi paylaşabilir. Çok sayıda bölünme noktası sunan değişkenlerin önemi yüksek görünebilir. Bu değerler ilişkinin yönünü veya nedensel etkiyi göstermez.

![Kodlanmış sütun önemleri](figures/10_rf_kodlanmis.png)

![Ham öznitelik önemleri](figures/11_rf_ham.png)

## Yorum sınırları

Puan vermeyen müşteriler bu örneklemde yer almıyor. Taşıma ve teslimat süreleri sipariş anında bilinmediğinden model teslimat sonrasına yöneliktir. Bu bilgilerin müşteri puan vermeden önce erişilebilir olduğu doğrulanmalıdır.

Tek bir rastgele bölme gelecek dönemlerdeki veya yeni müşteri ve satıcı gruplarındaki başarıyı ölçmez. Model farklarının istatistiksel anlamlılığı sınanmadı. F1’e dayalı ana eşik, hata maliyetlerini ve inceleme kapasitesini hesaba katmaz.

## Sonuç dosyaları ve yeniden üretim

[Akademik rapor, kaynakça ve kurulum adımları](elif_rapor.md)

- [Dokuz CV deneyi](cv_deneyler.csv), [eşleştirilmiş seçim farkları](cv_secim_farki.csv), [seçim sıklığı](secim_sikligi.csv) ve [kat benzerlikleri](secim_kararliligi.csv)
- [Beş ana test kararı](final_test.csv), [tüm kararlar ve CV karşılaştırması](model_karsilastirma.csv), [sınıflandırma raporları](siniflandirma_raporu.csv) ve [karışıklık matrisleri](karisiklik_matrisleri.csv)
- [Eğitim OOF eşikleri](oof_esikler.csv), [üç sabit kuralın test sonuçları](rf_esikler.csv) ve [toplu hata profilleri](rf_hata_profili.csv)
- [Kodlanmış sütunlar](rf_onem_kodlanmis.csv), [ham değişkenler](rf_onem_ham.csv), [deney özeti ve parametreler](sonuclar.json) ve [Elif’in defteri](../../notebooks/08_elif_random_forest.ipynb)

Tablolar ve görseller doğrudan okunabilir. Ham veri ve sipariş bazındaki tahminler bu klasörde yer almaz. Aynı paket sürümleri ve yerel deney kayıtlarıyla defterin 19. bölümündeki `export_delivery` işlevi, eğitim ve testi tekrarlamadan sonuçları dışa aktarır.

`cv_` alanları çapraz doğrulamayı, `test_` alanları bağımsız testi gösterir. `gain_` aynı aşamadaki Dummy puanına göre farkı, `gap_` eğitim ve doğrulama farkını verir. Pozitif tahmini olmayan Dummy’nin kesinliği sıfır kabul edildi. Süreler saniye cinsindendir. Kimlikler ve sürümler `sonuclar.json` dosyasındadır.
