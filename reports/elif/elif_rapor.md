# Olist siparişlerinde düşük müşteri puanının tahmini

**Elif Bozdemir · DataTrio · İstanbul Topkapı Üniversitesi · FET445 Veri Madenciliği**

## 1. Araştırma sorusu ve bireysel katkı

Teslim edilmiş bir siparişin 1 veya 2 yıldız alma riski, müşterinin puanı bilinmeden ne ölçüde ayırt edilebilir? Bu bölümde Elif Bozdemir’in ana modeli Random Forest, dört karşılaştırma modeli ve iki öznitelik yapılandırmasıyla incelenmiştir. İki karar ayrı ele alınmıştır. İlk karar, riskli siparişleri hangi modelin daha iyi sıraladığıdır. İkinci karar, hangi olasılık düzeyinde bir siparişin düşük puanlı olarak işaretleneceğidir.

Elif Bozdemir, ortak temizlenmiş veri üzerinde ön işleme hattının doğrulanmasını, gömülü öznitelik seçimini, model aramalarını, kat dışı olasılık üretimini, eşik karşılaştırmasını ve bağımsız test analizini yürütmüştür. Ekipte Erva Yeniaydın’ın lojistik regresyon tabanlı RFE yaklaşımı sarmalayıcı, Sudenaz Ebrar Çoban’ın ANOVA F testi ve SelectKBest yaklaşımı filtre, Elif’in Random Forest temelli yaklaşımı gömülü seçim sınıfındadır.

## 2. Veri, hedef ve değerlendirme düzeni

Olist’in Brezilya e-ticaret veri kümesinden [1] ekip tarafından hazırlanan sipariş düzeyindeki ortak dosya kullanılmıştır. Dosyada 95.824 satır ve 29 sütun vardır. Hedef `low_review`, 1–2 yıldız için 1, 3–5 yıldız için 0 değerini alır. Düşük puan bir memnuniyetsizlik göstergesi olarak kullanılmıştır. Puan ve sipariş zaman damgası model girdilerinden çıkarılmış, 27 ham öznitelik korunmuştur. 12.272 siparişin düşük puanlı olması (%12,81), yalnız doğruluk üzerinden model seçimini yanıltıcı hâle getirmektedir.

Satır sırası korunarak 42 tohumu ile sınıf oranlarını koruyan %80/%20 bölme uygulanmıştır. Eğitimde 76.659 siparişin 9.818’i, testte 19.165 siparişin 2.454’ü pozitiftir. Eğitim kümesindeki beş tabakalı kat bütün adaylarda ortaktır. Ön işleme ve öznitelik seçimi scikit-learn işlem hattında [2] her katın yalnızca öğrenme bölümüne uyarlanmıştır.

- Yedi çarpık sayısal değişkende eksikler medyanla doldurulmuş, işareti koruyan logaritmik dönüşüm uygulanmış ve değerler standartlaştırılmıştır. Kalan 11 sayısal değişkende medyan ve standartlaştırma kullanılmıştır.
- Altı kategorik değişkende takvim alanları metne çevrilmiş, eksikler `bilinmiyor` ile doldurulmuştur. One-hot kodlamada sıklığı 100’ün altında kalan düzeyler birleştirilmiş, yeni düzeyler varsa seyrek kategorisine yönlendirilmiştir. Üç ikili değişken doğrudan aktarılmıştır.
- Tam eğitimde 114 kategorik gösterge dâhil 135 sütun oluşmuştur. Katlarda sayının 129–131 arasında değişmesi, kodlayıcının her öğrenme bölümünde ayrı kurulmasından kaynaklanmaktadır.

Dengesiz bir sınıflandırma probleminde düşük puanlı siparişleri ne ölçüde yakaladığımız ve kaç yanlış alarm verdiğimiz birlikte önemlidir [3]. Projede PR-AUC adıyla raporlanan birincil ölçüt Average Precision’dır (AP). Hesapta her kesinlik değeri duyarlılıktaki artışla ağırlıklandırılmıştır [4]. ROC-AUC, F1, duyarlılık (recall) ve kesinlik (precision) tamamlayıcı ölçütlerdir. Doğruluk (accuracy) bağımsız testte ayrıca verilmiştir.

## 3. Gömülü seçim ve model aramaları

Kodlamanın ardından sınıf ağırlıkları dengelenmiş 100 ağaçlı bir Random Forest [5] kullanılmıştır. `SelectFromModel`, Gini safsızlığındaki azalmaya dayalı önem değeri, ilgili kattaki ortalama öneme eşit veya daha büyük olan sütunları seçmiştir [6]. Seçici sınıflandırıcıdan önce çalışır. Aynı eğitim bölümünde öğrenilen seçim dört model arasında önbellekle paylaşılmıştır. Doğrulama satırları seçiciyi eğitmemiştir.

Katlarda sırasıyla 16, 16, 16, 17 ve 17 sütun seçilmiştir. Beş katın ortak 16 sütununa yalnız son iki katta `n_products` eklenmiştir. On kat çifti için kesişim büyüklüğünün birleşim büyüklüğüne oranı olan Jaccard benzerliği ortalama 0,96471’dir. Tam eğitimde 135 sütunun 16’sı tutulmuş ve boyut %88,15 azalmıştır. Yüksek kararlılığın tahmin başarısına etkisi ayrıca ölçülmüştür.

[Kat bazında seçilme sıklığı](secim_sikligi.csv) · [İkili benzerlikler](secim_kararliligi.csv)

![Katlara göre öznitelik seçimi ve Jaccard benzerliği](figures/12_secim_kararliligi.png)

### 3.1. Referans, temel modeller ve topluluk modelleri

- **DummyClassifier** eğitimdeki sınıf oranlarını kullanır. `prior` stratejisi sipariş bilgisinin sağladığı ek katkıyı ölçmek için referanstır.
- **Lojistik regresyon** doğrusal karar sınırını temsil eder. Dengeli sınıf ağırlıkları ve en fazla 3.000 iterasyonla C için 0,001, 0,01, 0,1, 1 ve 10 değerleri taranmıştır.
- **Karar ağacı** eşiklere dayalı etkileşimleri tek bir ağaçta temsil eder. Gini ve entropi ölçütleri, 6 ve 12 derinlikleri, 20 ve 60 minimum bölünme örneği ile 5 ve 10 minimum yaprak örneğinin 16 birleşimi denenmiştir.
- **Random Forest** yerine koyarak örneklenen siparişlerde ve rastgele sütun alt kümelerinde eğitilen ağaçların olasılıklarını ortalar [5]. **Extra Trees** rastgele bölünme eşikleri kullanır [7]. Bu çalışmada Extra Trees her ağaca öğrenme bölümünün tamamını vermiştir. İki yöntem arasındaki fark yalnız eşik rastgeleliğine bağlanamaz.

Öğrenen dört modelde sınıf ağırlıkları dengelenmiştir. Temel modellerde tam ızgara taraması, iki toplulukta ise 32 birleşimden aynı tohumla altı aday seçen rastgele arama kullanılmıştır. Topluluklar için 100 veya 200 ağaç, 10 veya 18 derinlik, 10 veya 30 bölünme alt sınırı, 2 veya 5 yaprak alt sınırı, karekök veya %30 öznitelik oranı taranmıştır. En yüksek ortalama AP’ye sahip aday seçilmiştir.

## 4. Eğitim sonuçları ve öznitelik seçiminin etkisi

**Tablo 1. Dokuz deneyin beş katlı çapraz doğrulama sonuçları**

| Model | Sütun | AP ± ss | ROC-AUC ± ss | F1 ± ss | Recall ± ss | Precision ± ss | Süre (sn) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random Forest | 135 | 0,4760 ± 0,0078 | 0,7603 ± 0,0057 | 0,4575 ± 0,0054 | 0,5135 ± 0,0116 | 0,4127 ± 0,0059 | 443,19 |
| Extra Trees | 135 | 0,4698 ± 0,0092 | 0,7591 ± 0,0050 | 0,4665 ± 0,0052 | 0,4704 ± 0,0053 | 0,4628 ± 0,0091 | 550,00 |
| Random Forest · seçimli | 16 | 0,4626 ± 0,0076 | 0,7555 ± 0,0065 | 0,4499 ± 0,0046 | 0,5240 ± 0,0108 | 0,3943 ± 0,0073 | 400,00 |
| Extra Trees · seçimli | 16 | 0,4597 ± 0,0076 | 0,7530 ± 0,0046 | 0,4529 ± 0,0041 | 0,5036 ± 0,0107 | 0,4119 ± 0,0091 | 219,16 |
| Karar ağacı | 135 | 0,4455 ± 0,0041 | 0,7438 ± 0,0049 | 0,4432 ± 0,0104 | 0,5224 ± 0,0101 | 0,3855 ± 0,0196 | 161,07 |
| Karar ağacı · seçimli | 16 | 0,4401 ± 0,0051 | 0,7433 ± 0,0041 | 0,4316 ± 0,0093 | 0,5383 ± 0,0109 | 0,3608 ± 0,0164 | 242,45 |
| Lojistik regresyon | 135 | 0,4258 ± 0,0084 | 0,7529 ± 0,0029 | 0,4222 ± 0,0039 | 0,5429 ± 0,0080 | 0,3455 ± 0,0025 | 44,33 |
| Lojistik regresyon · seçimli | 16 | 0,4093 ± 0,0084 | 0,7451 ± 0,0047 | 0,4275 ± 0,0036 | 0,5363 ± 0,0073 | 0,3556 ± 0,0074 | 43,43 |
| Dummy | 135 | 0,1281 ± 0,0000 | 0,5000 ± 0,0000 | 0,0000 ± 0,0000 | 0,0000 ± 0,0000 | 0,0000 ± 0,0000 | 7,46 |

Değerler kat ortalaması ± standart sapmadır. Eşiğe bağlı ölçütler varsayılan karar kuralını kullanır. Bütün sütunları kullanan Random Forest 0,47599 AP ile birinci, Extra Trees 0,46979 ile ikinci olmuştur. Hiperparametre seçimi de bu katlarda yapıldığından CV sonuçları iyimser olabilir. Süre, aday araması ve tam eğitimde yeniden uyarlamayı kapsar. Dummy sütunları karar verirken kullanmaz. [Tam tablo ve hiperparametreler](cv_deneyler.csv)

**Tablo 2. Seçimli yapılandırmanın etkisi**

| Model | AP değişimi | Eğitim − CV AP, tümü | Eğitim − CV AP, seçimli | Süre değişimi (sn) |
| --- | --- | --- | --- | --- |
| Lojistik regresyon | -0,01649 | 0,00216 | -0,00117 | -0,90 |
| Karar ağacı | -0,00543 | 0,01589 | 0,01763 | 81,38 |
| Random Forest | -0,01343 | 0,11783 | 0,10892 | -43,18 |
| Extra Trees | -0,01005 | 0,24508 | 0,20720 | -330,84 |

Değişimler seçimli sonuçtan tüm sütunlu sonuç çıkarılarak bulunmuştur. Seçim, dört ailede de beş katın tamamında AP’yi düşürmüştür. Random Forest’ta AP 0,46256’ya gerilerken recall %51,35’ten %52,40’a çıkmıştır. Extra Trees’te süre yaklaşık 331 saniye kısalmış, karar ağacında 81 saniye uzamıştır. Ortak seçim hazırlığı ayrıca 83,21 saniye sürmüştür. Önbelleğin ve farklı optimum parametrelerin etkisi nedeniyle süre farkları yalnız boyut değişimine bağlanamaz. [Eşleştirilmiş farklar](cv_secim_farki.csv)

Eğitim ve doğrulama AP’si arasındaki fark, Random Forest ve Extra Trees’te seçimle küçülmüştür. En büyük fark yine Extra Trees’te gözlenmiştir. Seçimli sürümdeki 0,20720 fark aşırı öğrenme riskine işaret etmektedir. Lojistik regresyonda fark sıfıra yakındır. Seçimin tutarlı olması bütün yararlı bilgiyi koruduğu anlamına gelmemektedir.

[CV ortalamaları](figures/02_cv_ortalama_std.png) · [Eğitim ve doğrulama](figures/08_cv_egitim.png) · [Süreler](figures/09_sureler.png)

![Tüm ve seçilmiş özniteliklerde ortalama AP](figures/07_cv_secim.png)

## 5. İç içe çapraz doğrulama ve karar eşikleri

Genel CV birincisi ile ana model aynı hat olduğundan kat dışı (OOF) olasılıklar tüm öznitelikli Random Forest için üretilmiştir. Dış doğrulama etiketlerinin hiperparametre seçimini etkilemesini önlemek amacıyla [8] beş dış katın her birinde beş iç kat ve altı adayla arama yapılmıştır. Her dış öğrenme bölümündeki en iyi aday yeniden eğitilerek o bölümün dışında kalan siparişleri puanlamıştır. 150 aday eğitimi ve beş yeniden eğitim yaklaşık 30 dakika 10 saniye sürmüştür. 76.659 eğitim siparişinin her biri için tam bir OOF olasılığı vardır. Birleştirilmiş OOF AP 0,47141 ve ROC-AUC 0,76028’dir.

76.653 farklı olasılık taranmıştır. Eşit F1 veya eşit koşullu precision durumunda daha yüksek recall, o da eşitse daha düşük eşik tercih edilmiştir. Eşikler OOF olasılıklarında seçilmiştir. Aile ve öznitelik tercihi daha önce aynı eğitim kümesinde yapıldığından tüm seçim sürecinin bağımsız ölçümü için ayrılan test kümesi korunmuştur.

**Tablo 3. Eğitim OOF kararları**

| Kural | Eşik | Precision | Recall | F1 | FP | FN |
| --- | --- | --- | --- | --- | --- | --- |
| Varsayılan | 0,500000000 | 0,41794 | 0,50550 | 0,45757 | 6912 | 4855 |
| Maksimum F1 | 0,605773499 | 0,51239 | 0,44011 | 0,47351 | 4112 | 5497 |
| Recall koşullu | 0,509539221 | 0,42764 | 0,50020 | 0,46108 | 6573 | 4907 |

Maksimum F1 ana kural olarak sabitlenmiştir. Recall en az 0,50 iken precision’ı en yüksek yapan alternatif de testten önce kaydedilmiştir. Ana kuralın eğitim OOF recall değeri %44,01 ile hedefin altındadır. Üç karar aynı sıralamayı kullandığı için AP ve ROC-AUC değişmez. [OOF sonuçları](oof_esikler.csv)

## 6. Bağımsız test ve proje hedefleri

Her ailede CV’nin seçtiği tüm sütunlu yapılandırma tam eğitim kümesine uyarlanmıştır. Random Forest için 200 ağaç, 10 azami derinlik, 10 minimum bölünme örneği, 2 minimum yaprak örneği ve %30 öznitelik oranı kullanılmıştır. Parametreler, sınıf ağırlıkları ve karar kuralları testten önce kaydedilmiştir. Modellerin her birinden tek bir olasılık dizisi elde edilmiştir. Random Forest’ın üç kararı bu ortak diziye uygulanmıştır.

Testte pozitif sınıf oranı %12,805’tir. İlk hedef AP’nin bu oranın en az iki katı (0,25609) olmasıdır. İkinci hedef, duyarlılığın en az %50 ve kesinliğin temel oranın belirgin biçimde üzerinde olmasıdır. Kesinlik için ayrıca bir marj tanımlanmamıştır.

**Tablo 4. Beş modelin önceden belirlenen ana kararları**

| Model | AP | ROC-AUC | F1 | Recall | Precision | Accuracy | AP − Dummy | Uyarlama (sn) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dummy | 0,12805 | 0,50000 | 0,00000 | 0,00000 | 0,00000 | 0,87195 | 0,00000 | 0,26 |
| Lojistik regresyon | 0,42349 | 0,75427 | 0,42815 | 0,56031 | 0,34643 | 0,80835 | 0,29545 | 1,12 |
| Karar ağacı | 0,44978 | 0,74690 | 0,44774 | 0,52282 | 0,39152 | 0,83486 | 0,32173 | 1,27 |
| Random Forest | 0,48068 | 0,76116 | 0,47547 | 0,46210 | 0,48964 | 0,86945 | 0,35263 | 17,02 |
| Extra Trees | 0,47147 | 0,75776 | 0,46324 | 0,47881 | 0,44864 | 0,85792 | 0,34343 | 39,24 |

Random Forest için maksimum OOF F1, diğer dört model için varsayılan karar kullanılmıştır. Random Forest test AP’si Dummy’nin 3,75 katıdır. CV ortalamasından 0,00469 yüksek olması tek başına üstünlüğün istatistiksel kanıtı değildir. Öğrenen dört model AP hedefini, lojistik regresyon ve karar ağacı kendi ana kararlarında iki hedefi birlikte karşılamıştır. Dummy %87,20 doğruluğa karşın hiçbir pozitif siparişi bulamamıştır. [Beş ana karar](final_test.csv) · [Tüm kararlar ve CV](model_karsilastirma.csv)

![Bağımsız testte AP karşılaştırması](figures/01_test_ap.png)

[ROC eğrileri](figures/03_test_roc.png) · [Precision-recall eğrileri](figures/04_test_pr.png) · [Sınıflandırma raporları](siniflandirma_raporu.csv)

**Tablo 5. Random Forest için önceden sabitlenen test kararları**

| Kural | Eşik | Precision | Recall | F1 | TN | FP | FN | TP | İki hedef |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Varsayılan | 0,500000000 | 0,40402 | 0,52486 | 0,45658 | 14811 | 1900 | 1166 | 1288 | Evet |
| Maksimum F1 | 0,605773499 | 0,48964 | 0,46210 | 0,47547 | 15529 | 1182 | 1320 | 1134 | Hayır |
| Recall koşullu | 0,509539221 | 0,41385 | 0,51874 | 0,46040 | 14908 | 1803 | 1181 | 1273 | Evet |

**Ana maksimum F1 eşiğinde recall %46,21 ile %50 hedefine ulaşmamıştır. Önceden sabitlenen alternatif eşik %51,87 recall ve %41,38 precision ile iki proje hedefini de karşılamıştır.** Varsayılan karar da iki hedefi sağlamıştır. Ana kurala göre alternatif 139 ek düşük puanlı siparişi yakalamış, 621 ek yanlış alarm üretmiştir. Ana karar korunmuştur. Test üzerinde yeni eşik aranmamıştır. [Eşikler](rf_esikler.csv) · [Matris sayıları](karisiklik_matrisleri.csv)

TN ve TP doğru negatif ve doğru pozitifleri, FP ve FN yanlış pozitif ve yanlış negatifleri gösterir. Varsayılan kararda olasılığın 0,50’yi aşması, OOF kararlarında kayıtlı tam eşiğe eşit veya daha yüksek olması pozitif sayılmak için yeterlidir. Gösterim için yuvarlanan değerler hesaplamalarda kullanılmamıştır.

[Karışıklık matrisleri](figures/05_rf_matris.png)

![Random Forest için sabit kararların karşılaştırması](figures/06_rf_kararlar.png)

## 7. Öznitelik önemleri ve hata profilleri

Random Forest’ın tam eğitim kümesinde safsızlık azalmasına dayalı önemleri her dönüştürülmüş sütunun özgün değişkenine eşlenmiştir. Kategori göstergelerinin payları aynı değişken altında toplanmıştır.

**Tablo 6. En yüksek öneme sahip sekiz ham değişken**

| Değişken | Toplam önem içindeki pay |
| --- | --- |
| delay_days | %31,28 |
| delivery_days | %15,90 |
| is_late | %14,62 |
| n_items | %10,03 |
| carrier_days | %3,18 |
| total_freight | %2,61 |
| n_products | %2,40 |
| estimated_days | %2,21 |

Gecikme süresi, teslimat süresi ve gecikme göstergesi birlikte toplam önemin %61,81’ini oluşturmuştur. Bu değişkenler birbirleriyle ilişkili olduğundan aynı bilgiyi farklı oranlarda paylaşabilir. Çok sayıda olası bölünmesi bulunan değişkenler avantajlı görünebilir [9]. Önem payı ilişkinin yönünü veya nedensel etkiyi göstermez. [Ham değişkenler](rf_onem_ham.csv) · [Kodlanmış sütunlar](rf_onem_kodlanmis.csv)

[Kodlanmış sütunların grafiği](figures/10_rf_kodlanmis.png) · [Ham önem grafiği](figures/11_rf_ham.png)

**Tablo 7. Ana kararda hata grupları ve aynı gerçek sınıftaki doğru tahminler**

| Grup | Sipariş | Geciken | Çok satıcılı | Medyan teslimat (gün) | Medyan kargo (BRL) |
| --- | --- | --- | --- | --- | --- |
| TN | 15529 | %2,15 | %0,03 | 9,47 | 16,64 |
| FP | 1182 | %32,15 | %12,10 | 15,82 | 33,05 |
| FN | 1320 | %4,85 | %0,15 | 11,03 | 17,15 |
| TP | 1134 | %69,40 | %9,79 | 28,99 | 23,20 |

3–5 yıldızlı siparişlerde yanlış alarmların %32,15’i gecikmişken doğru negatiflerde bu oran %2,15’tir. 1–2 yıldızlı siparişlerde modelin kaçırdığı grubun medyan teslimat süresi 11,03 gün, doğru yakaladığı grubunki 28,99 gündür. Kaçırılan siparişlerin %95,15’i zamanında teslim edilmiştir. Bu karşılaştırma teslimat göstergelerinin açıklayamadığı düşük puanlara işaret eder. Bulgular yalnız betimleyici amaçla kullanılmıştır. [Grup özetleri](rf_hata_profili.csv)

## 8. Sınırlılıklar ve sonuç

Değerlendirme, teslim edilmiş ve puan verilmiş siparişlerle sınırlıdır. Puan vermeyen müşteriler farklı özellikler taşıyabilir. Teslimat ve gecikme değişkenleri sipariş anında bilinmez. Modelin kullanım anı teslimat sonrasıdır. Gerçek bir uygulamada değerlendirme zamanının özelliklerin erişilebilir olduğu zamandan sonra geldiği ayrıca denetlenmelidir. Rastgele ayrılmış tek test kümesi, gelecekteki dönemlere veya tamamen yeni satıcı gruplarına genellemeyi ölçmemektedir. Arama bütçesi de bütün olası model ayarlarını kapsamamaktadır.

Bu deney düzeninde tüm öznitelikleri kullanan Random Forest, beş model içinde en yüksek test AP’sini elde etmiştir. Gömülü seçim boyutu belirgin biçimde azaltmış ancak hiçbir ailede ortalama CV AP’sini yükseltmemiştir. Ana eşik yanlış alarm sayısını düşürürken düşük puanların yarısından azını yakalamıştır. Önceden kaydedilen alternatif, duyarlılık hedefinin sağlanmasının ek yanlış alarm maliyetini görünür kılmıştır. Bu sonuçlar test sonrasında karar değiştirmek için kullanılmamıştır.

## Kaynaklar

[1] Olist, “Brazilian E-Commerce Public Dataset by Olist,” *Kaggle*, veri kümesi. [Çevrimiçi]. [Veri kaynağı](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). Erişim 23 Aralık 2026.

[2] F. Pedregosa *et al.*, “Scikit-learn: Machine learning in Python,” *Journal of Machine Learning Research*, vol. 12, no. 85, pp. 2825–2830, 2011. [Makale](https://www.jmlr.org/papers/v12/pedregosa11a.html).

[3] T. Saito and M. Rehmsmeier, “The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets,” *PLOS ONE*, vol. 10, no. 3, Art. no. e0118432, 2015. [doi: 10.1371/journal.pone.0118432](https://doi.org/10.1371/journal.pone.0118432).

[4] Scikit-learn developers, “average_precision_score,” *scikit-learn documentation*. [Çevrimiçi]. [Ölçüt tanımı](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html). Erişim 23 Aralık 2026.

[5] L. Breiman, “Random forests,” *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001. [doi: 10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324).

[6] Scikit-learn developers, “SelectFromModel,” *scikit-learn documentation*. [Çevrimiçi]. [Seçim kuralı](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SelectFromModel.html). Erişim 23 Aralık 2026.

[7] P. Geurts, D. Ernst, and L. Wehenkel, “Extremely randomized trees,” *Machine Learning*, vol. 63, no. 1, pp. 3–42, 2006. [doi: 10.1007/s10994-006-6226-1](https://doi.org/10.1007/s10994-006-6226-1).

[8] S. Varma and R. Simon, “Bias in error estimation when using cross-validation for model selection,” *BMC Bioinformatics*, vol. 7, Art. no. 91, 2006. [doi: 10.1186/1471-2105-7-91](https://doi.org/10.1186/1471-2105-7-91).

[9] C. Strobl, A.-L. Boulesteix, A. Zeileis, and T. Hothorn, “Bias in random forest variable importance measures: Illustrations, sources and a solution,” *BMC Bioinformatics*, vol. 8, Art. no. 25, 2007. [doi: 10.1186/1471-2105-8-25](https://doi.org/10.1186/1471-2105-8-25).

## Ek. Çalışma ortamı ve yeniden üretim

[Elif’in defteri](../../notebooks/08_elif_random_forest.ipynb) ve [teslim özeti](README.md) veriye erişmeden okunabilir. [Sonuç kaydı](sonuclar.json) tam model ayarlarını ve kimlikleri içerir.

- Deney kaydında Python 3.14.10, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0 ve joblib 1.6.0 yer almaktadır.
- Teslim kontrolündeki sanal ortamda ayrıca SciPy 1.18.1, Matplotlib 3.11.2, threadpoolctl 3.8.0, IPython 9.19.1, ipykernel 7.4.0, nbformat 5.11.1 ve Jupyter 1.1.1 kullanılmıştır. Ortak bağımlılık listesi sürümleri sabitlemez.

### Temiz klonda kurulum

Elif’in teslim dosyalarını içeren sürüm için Windows PowerShell örneği aşağıdadır. Python 3.14.10’un mevcut olduğu varsayılır. Kurulum komutları yalnızca yeni klon içindeki sanal ortama yöneliktir.

```powershell
git clone https://github.com/erva-yeniaydin/Olist-Proje.git
Set-Location Olist-Proje
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt numpy==2.5.5 pandas==3.1.2 scikit-learn==1.10.0 joblib==1.6.0 scipy==1.18.1 matplotlib==3.11.2 threadpoolctl==3.8.0 ipython==9.19.1 ipykernel==7.4.0 nbformat==5.11.1 jupyter==1.1.1
.\.venv\Scripts\python.exe -m jupyter lab
```

1. Ekip tarafından paylaşılmış aynı `data/processed/orders_clean.csv` dosyasını kullanın. Ham Olist tabloları doğrudan bu dosyanın yerini tutmaz. CSV’nin satır sırasını, kodlamasını ve satır sonlarını koruyun. Defter dosya özetini, şemayı ve sınıf sayılarını denetler.
2. Proje kökünü veya `notebooks/` dizinini çalışma dizini yapın. `08_elif_random_forest.ipynb` defterinde `.venv` çekirdeğini seçin. Üç çalıştırma anahtarı kapalı, `SELECTION_CONFIRMED=True` iken hücreleri sırayla çalıştırın. Bölme arşivi yoksa oluşturulur. Ön işleme doğrulanır. Teslimdeki gömülü çıktılar referans olarak kalır.
3. Hesapları bağımsız olarak yeniden üretmek isteyen kişi yalnızca ayrı bir temiz klonda `REPRODUCE_FROM_SCRATCH=True` değerini seçer. Özgün yerel kayıtları veya joblib önbelleğini kopyalamayın. Bölüm 12’de her geçişte yalnız bir anahtarı açıp kaydedin, çekirdeği yeniden başlatın ve hücreleri sırayla çalıştırın. Önce `RUN_CV` ile dokuz deneyi, ardından `RUN_OOF` ile iç içe CV ve eşik kaydını, son olarak `RUN_FINAL_TEST` ile tek final değerlendirmesini gerçekleştirin. Her geçişten sonra ilgili anahtarı kapatın.
4. Ayrı çalışmanın sonuçları `data/processed/elif_runs/<kimlik>/` altındadır. Yeni özetler `reproduced/` dizinine yazılır. Önbellek `data/ef/` altında yereldir. Kaynak defterdeki statik tablolar ve teslim klasörü değişmez. Sonunda yeniden üretim ve çalıştırma anahtarlarını kapatın. Süreler, sayısal yuvarlama ve donanım farklılıkları birebir tekrarı etkileyebilir.

**Doğrulama kapsamı.** Teslim kontrolünde boş bir geçici proje dizininde aynı CSV ile bölme ve çalışma dizinlerinin kurulması sınandı. Geçişlerin bağlantısı gerçek eğitim ve OOF kayıtlarının geçici kopyalarıyla, model eğitimi ve tahmin çağrıları engellenerek kontrol edildi. Yeni bir ortamda tam eğitim ve test çalıştırılmadı.

### Teslim kimlikleri

- Veri SHA-256 `b778a4cef4b6ad04dbccca7c8ec0d81e4f4e5cc53ca4b94c57ffd4cb47654df7`
- Sıralı bölme SHA-256 `d3f8b0ef91ba2bf86202f54245fc7a10bbf6a4c86dba8b4278fc952940cf4d55`
- Çalışma `3234dd5fbfcdbb35873dbe793853585b94e1468293226c8d07ca445a69cae7e5`
- Sabit karar planı `e7ee233da727583d8cad74117fd643212365b1ffa178f4c3a531e7a3930d904a`
