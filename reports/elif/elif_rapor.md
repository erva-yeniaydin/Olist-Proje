# Olist siparişlerinde düşük müşteri puanının tahmini

**Elif Bozdemir · DataTrio · İstanbul Topkapı Üniversitesi · FET445 Veri Madenciliği**

## 1. Araştırma sorusu ve bireysel katkı

Teslimat tamamlandığında bilinen özelliklerle bir siparişin 1 veya 2 yıldız alma riski ne ölçüde tahmin edilebilir? Bu çalışmada beş modelin düşük puanlı siparişleri ayırt etme başarısı karşılaştırıldı. Ana model Random Forest için ayrıca karar eşiğinin yanlış alarm ve kaçırılan sipariş sayılarına etkisi incelendi.

Elif Bozdemir, ön işleme adımlarını denetledi, Random Forest ile gömülü öznitelik seçimi uyguladı ve modelleri karşılaştırdı. Kat dışı tahminlerle karar eşiklerini belirledi ve bağımsız test sonuçlarını inceledi. Ekipte Erva Yeniaydın sarmalayıcı yöntem olarak lojistik regresyona dayalı RFE’yi, Sudenaz Ebrar Çoban filtre yöntemi olarak ANOVA F testiyle SelectKBest’i kullandı.

## 2. Veri seti ve değerlendirme ölçütleri

Ekip, Olist’in Brezilya e-ticaret verilerinden [1] her satırı bir siparişi temsil eden 95.824 satır ve 29 sütunluk bir tablo oluşturdu. Memnuniyetsizlik göstergesi olarak düşük müşteri puanı kullanıldı. Hedef değişken `low_review`, 1–2 yıldız için 1, 3–5 yıldız için 0 değerini alır. Hedef ve sipariş zaman damgası dışarıda bırakılınca 27 ham öznitelik kaldı. Siparişlerin 12.272’si (%12,81) düşük puanlıydı.

Özgün satır sırası esas alınarak `random_state=42` ile tabakalı %80/%20 bölme yapıldı. Eğitim kümesindeki 76.659 siparişin 9.818’i, test kümesindeki 19.165 siparişin 2.454’ü düşük puanlıydı. Tüm adaylar aynı beş çapraz doğrulama (CV) katında karşılaştırıldı. Her katta scikit-learn işlem hattı [2], ön işleme ve öznitelik seçimi için yalnızca o katın eğitim bölümünü kullandı.

Sayısal değişkenlerde eksik değerler medyanla dolduruldu. Dağılımı çarpık olan yedi değişkene işareti koruyan logaritmik dönüşüm uygulandı. Bu değişkenler ve kalan 11 sayısal değişken standartlaştırıldı.

Altı kategorik değişken arasındaki gün ve ay bilgileri metne çevrildi. Eksik değerler `bilinmiyor` ile dolduruldu. One-hot kodlamada 100’den az gözlenen kategoriler birleştirildi. Yeni kategoriler, seyrek kategoriler için bir grup oluşmuşsa bu gruba atandı. Üç ikili değişken doğrudan aktarıldı.

Tam eğitim kümesinde 114 kategorik göstergeyle birlikte 135 sütun oluştu. Kategori sıklıkları her katta ayrı hesaplandığı için sütun sayısı katlar arasında 129–131 aralığında değişti.

Düşük puanlı siparişler azınlıkta olduğu için duyarlılık ve kesinlik birlikte değerlendirildi [3]. Duyarlılık (recall), düşük puanlı siparişlerin ne kadarının bulunduğunu, kesinlik (precision) ise düşük puan tahminlerinin ne kadarının doğru olduğunu gösterir.

Ana ölçüt, projede PR-AUC adıyla raporlanan Average Precision’dır (AP). AP hesaplanırken kesinlik değerleri duyarlılıktaki artışla ağırlıklandırılır [4]. ROC-AUC sınıfları ayırt etme gücünü, F1 kesinlik ve duyarlılığın harmonik ortalamasını gösterir. Testte ayrıca doğruluk (accuracy) hesaplandı.

## 3. Öznitelik seçimi ve modeller

### 3.1. Random Forest ile gömülü seçim

Ön işleme ile sınıflandırma arasında 100 ağaçlı, dengeli sınıf ağırlıklarına sahip bir Random Forest [5] kullanıldı. `SelectFromModel`, Gini safsızlığındaki azalmaya göre önemi kat ortalamasına eşit veya daha yüksek olan sütunları seçti [6]. Her katta bu seçim önbelleğe kaydedilerek dört modelde de kullanıldı.

Beş katta sırasıyla 16, 16, 16, 17 ve 17 sütun seçildi. Ortak 16 sütuna yalnızca son iki katta `n_products` eklendi. Seçimin kararlılığını ölçmek için her kat çiftinde ortak seçilen sütunların sayısı, iki katın en az birinde seçilen sütun sayısına bölündü. Bu şekilde hesaplanan Jaccard benzerliğinin on kat çiftindeki ortalaması 0,96471 oldu. Tam eğitim kümesinde 135 sütunun 16’sı seçildi. Böylece sütun sayısı %88,15 azaldı.

[Kat bazında seçilme sıklığı](secim_sikligi.csv) · [İkili benzerlikler](secim_kararliligi.csv)

![Katlara göre öznitelik seçimi ve Jaccard benzerliği](figures/12_secim_kararliligi.png)

### 3.2. Sınıflandırıcılar ve hiperparametre seçimi

Referans model **DummyClassifier**, `prior` stratejisiyle her siparişe eğitimdeki düşük puan oranını olasılık olarak atar. Diğer dört modelin bu referansa göre sağladığı kazanım, sipariş bilgilerinin tahmine katkısını gösterir.

**Lojistik regresyon** doğrusal bir karar sınırı kullanır. En fazla 3.000 iterasyona izin verildi. Düzenlileştirme gücünü belirleyen C için 0,001, 0,01, 0,1, 1 ve 10 değerleri denendi.

**Karar ağacı** siparişleri öznitelik değerlerine göre gruplara ayırır. Bölünme ölçütü olarak Gini safsızlığı ve entropi, en büyük derinlik için 6 ve 12 denendi. Bir düğümün bölünmesi için en az 20 veya 60, bir yaprakta ise en az 5 veya 10 sipariş koşulu arandı. Toplam 16 birleşim değerlendirildi.

**Random Forest**, yerine koyarak örneklediği siparişlerden ağaçlar oluşturur ve her düğümde rastgele seçilen öznitelikleri değerlendirir [5]. **Extra Trees** ise aday bölünme eşiklerini rastgele üretir [7]. Bu çalışmada Extra Trees’in her ağacı ilgili katın eğitim bölümünün tamamını kullandı. Her iki model de ağaçların tahmin ettiği olasılıkların ortalamasını alır.

Dummy dışındaki modellerde sınıf ağırlıkları dengelendi. Lojistik regresyon ve karar ağacı için tüm adaylar tarandı. Her topluluk modelinde 32 birleşimden aynı rastgelelik tohumuyla altı aday seçildi. En yüksek ortalama AP’ye sahip aday kullanıldı.

Topluluk modellerinde ağaç sayısı 100 veya 200, azami derinlik 10 veya 18 olarak belirlendi. Düğüm bölmek için en az 10 veya 30, yaprak başına en az 2 veya 5 örnek koşulu denendi. Her düğümde incelenen öznitelik sayısı, toplam sütun sayısının karekökü veya yaklaşık %30’u kadardı.

## 4. Çapraz doğrulama sonuçları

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

Tablo, kat ortalamalarını ve standart sapmaları (ss) gösterir. F1, duyarlılık ve kesinlik varsayılan karara aittir. Tüm özniteliklerle en yüksek ortalama AP’yi Random Forest (0,47599) elde etti. Onu Extra Trees (0,46979) izledi. Aynı katlarda hiperparametre seçilmesi puanları iyimser gösterebilir. Süreler aramayı ve yeniden eğitimi içerir. Dummy sütun değerlerini kullanmaz. [Tam tablo ve hiperparametreler](cv_deneyler.csv)

**Tablo 2. Öznitelik seçiminin doğrulama başarısına ve eğitim süresine etkisi**

| Model | AP değişimi | Eğitim − CV AP, tümü | Eğitim − CV AP, seçimli | Süre değişimi (sn) |
| --- | --- | --- | --- | --- |
| Lojistik regresyon | -0,01649 | 0,00216 | -0,00117 | -0,90 |
| Karar ağacı | -0,00543 | 0,01589 | 0,01763 | 81,38 |
| Random Forest | -0,01343 | 0,11783 | 0,10892 | -43,18 |
| Extra Trees | -0,01005 | 0,24508 | 0,20720 | -330,84 |

Değişimler, seçilmiş özniteliklerle elde edilen değerden tüm özniteliklerle elde edilen değer çıkarılarak hesaplandı. Dört modelin her birinde beş katın tamamında AP düştü. Random Forest’ta AP 0,46256’ya gerilerken duyarlılık %51,35’ten %52,40’a çıktı.

Extra Trees’in arama süresi yaklaşık 331 saniye kısaldı, karar ağacınınki 81 saniye uzadı. Ortak seçim hazırlığı ayrıca 83,21 saniye sürdü. Önbellek kullanımı ve seçilen hiperparametrelerin farklı olması da süreleri etkileyebilir. [Eşleştirilmiş farklar](cv_secim_farki.csv)

Öznitelik seçiminden sonra iki topluluk modelinde eğitim ve doğrulama AP’si arasındaki fark küçüldü. Bununla birlikte Extra Trees’te farkın 0,20720 düzeyinde kalması aşırı öğrenme riskine işaret ediyor. Lojistik regresyonda fark sıfıra yakındı. Seçimin katlar arasında tutarlı olması, tahmine katkı sağlayan tüm bilginin korunduğunu göstermedi.

[CV ortalamaları](figures/02_cv_ortalama_std.png) · [Eğitim ve doğrulama](figures/08_cv_egitim.png) · [Süreler](figures/09_sureler.png)

![Tüm ve seçilmiş özniteliklerde ortalama AP](figures/07_cv_secim.png)

## 5. İç içe çapraz doğrulama ve karar eşikleri

Tüm öznitelikleri kullanan Random Forest için kat dışı (OOF) olasılıklar iç içe çapraz doğrulamayla üretildi. Her dış katta altı aday yalnızca o katın eğitim bölümünde, beş iç kat kullanılarak karşılaştırıldı [8]. Seçilen model dış katın eğitim bölümünde yeniden eğitildi ve dışarıda bırakılan siparişleri puanladı. Böylece 76.659 eğitim siparişinin her biri için, o siparişi eğitimde görmemiş bir modelden tek bir olasılık elde edildi.

Beş dış katta toplam 150 aday eğitimi ve beş yeniden eğitim yaklaşık 30 dakika 10 saniye sürdü. Birleştirilmiş OOF olasılıklarında AP 0,47141, ROC-AUC 0,76028 oldu.

Karar eşiği için 76.653 farklı olasılık incelendi. Ana kural, F1’i en yüksek yapan eşiği seçti. Alternatif kural ise duyarlılık en az 0,50 iken kesinliği en yüksek yapan eşiği seçti. İlgili ölçütte eşitlik olduğunda önce yüksek duyarlılık, eşitlik sürerse düşük eşik tercih edildi. Model ailesi ve öznitelik grubu daha önce aynı eğitim verisinde seçildiğinden, tüm seçim sürecinin başarısı bağımsız test kümesinde değerlendirildi.

**Tablo 3. Eğitim kümesindeki kat dışı tahminlerde üç karar kuralı**

| Kural | Eşik | Precision | Recall | F1 | FP | FN |
| --- | --- | --- | --- | --- | --- | --- |
| Varsayılan | 0,500000000 | 0,41794 | 0,50550 | 0,45757 | 6912 | 4855 |
| Maksimum F1 | 0,605773499 | 0,51239 | 0,44011 | 0,47351 | 4112 | 5497 |
| Recall koşullu | 0,509539221 | 0,42764 | 0,50020 | 0,46108 | 6573 | 4907 |

Ana kuralın OOF duyarlılığı %44,01 ile hedefin altında kaldı. Alternatif, duyarlılık koşulunu karşılarken daha fazla yanlış pozitif (FP) ve daha az yanlış negatif (FN) üretti. Üç kural aynı olasılık sıralamasını kullandığı için AP ve ROC-AUC değişmedi. [OOF sonuçları](oof_esikler.csv)

## 6. Bağımsız test ve proje hedefleri

CV sonuçlarına göre her ailede tüm öznitelikleri kullanan model seçildi ve tam eğitim kümesinde yeniden eğitildi. Random Forest’ta ağaç sayısı 200, azami derinlik 10, düğüm bölmek için gereken en az örnek sayısı 10, yaprak başına en az örnek sayısı 2 ve öznitelik oranı %30’du. Ayarlar ve karar kuralları testten önce sabitlendi. Üç eşik aynı test olasılıklarına uygulandı.

Test siparişlerinin %12,805’i düşük puan aldı. İlk hedef, en az bu oranın iki katı kadar AP elde etmekti (0,25609). İkinci hedef, duyarlılık en az %50 iken kesinliğin düşük puan oranının belirgin biçimde üzerinde olmasıydı. Kesinlik için ayrıca sayısal bir fark tanımlanmadı.

**Tablo 4. Beş modelin ana karar kuralına göre bağımsız test sonuçları**

| Model | AP | ROC-AUC | F1 | Recall | Precision | Accuracy | AP − Dummy | Uyarlama (sn) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dummy | 0,12805 | 0,50000 | 0,00000 | 0,00000 | 0,00000 | 0,87195 | 0,00000 | 0,26 |
| Lojistik regresyon | 0,42349 | 0,75427 | 0,42815 | 0,56031 | 0,34643 | 0,80835 | 0,29545 | 1,12 |
| Karar ağacı | 0,44978 | 0,74690 | 0,44774 | 0,52282 | 0,39152 | 0,83486 | 0,32173 | 1,27 |
| Random Forest | 0,48068 | 0,76116 | 0,47547 | 0,46210 | 0,48964 | 0,86945 | 0,35263 | 17,02 |
| Extra Trees | 0,47147 | 0,75776 | 0,46324 | 0,47881 | 0,44864 | 0,85792 | 0,34343 | 39,24 |

Random Forest için OOF verisinde F1’i en yüksek yapan eşik, diğer dört model için varsayılan karar kullanıldı. Random Forest’ın test AP’si Dummy’nin 3,75 katıydı. Test AP’sinin CV ortalamasını 0,00469 aşması, tek bir bölmede gözlenen bir farktır.

Dummy dışındaki dört model AP hedefini geçti. Ana kararlarıyla lojistik regresyon ve karar ağacı her iki hedefe de ulaştı. Dummy ise %87,20 doğruluğa rağmen düşük puanlı siparişlerin hiçbirini bulamadı. [Beş ana karar](final_test.csv) · [Tüm kararlar ve CV](model_karsilastirma.csv)

![Bağımsız testte AP karşılaştırması](figures/01_test_ap.png)

[ROC eğrileri](figures/03_test_roc.png) · [Precision-recall eğrileri](figures/04_test_pr.png) · [Sınıflandırma raporları](siniflandirma_raporu.csv)

**Tablo 5. Random Forest için üç karar eşiğinin bağımsız test sonuçları**

| Kural | Eşik | Precision | Recall | F1 | TN | FP | FN | TP | İki hedef |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Varsayılan | 0,500000000 | 0,40402 | 0,52486 | 0,45658 | 14811 | 1900 | 1166 | 1288 | Evet |
| Maksimum F1 | 0,605773499 | 0,48964 | 0,46210 | 0,47547 | 15529 | 1182 | 1320 | 1134 | Hayır |
| Recall koşullu | 0,509539221 | 0,41385 | 0,51874 | 0,46040 | 14908 | 1803 | 1181 | 1273 | Evet |

**F1’i en yüksek yapan ana eşik, testte %46,21 duyarlılıkla %50 hedefinin altında kaldı.** Önceden belirlenen alternatif eşik %51,87 duyarlılık ve %41,38 kesinlikle iki proje hedefini de karşıladı. Varsayılan karar da iki hedefi sağladı. Alternatif, ana eşiğe göre 139 ek düşük puanlı siparişi yakalarken 621 ek yanlış alarm üretti. Test sonuçlarına göre ana eşik değiştirilmedi. [Eşikler](rf_esikler.csv) · [Matris sayıları](karisiklik_matrisleri.csv)

TN ve TP doğru negatif ve doğru pozitif tahminleri gösterir. Varsayılan kuralda düşük puan olasılığının 0,50’yi aşması gerekir. OOF ile belirlenen eşiklerde eşitlik de pozitif kabul edilir. Hesaplamalarda eşiklerin yuvarlanmamış değerleri kullanıldı.

[Karışıklık matrisleri](figures/05_rf_matris.png)

![Random Forest için sabit kararların karşılaştırması](figures/06_rf_kararlar.png)

## 7. Öznitelik önemleri ve hata analizi

Tam eğitim kümesinde kurulan Random Forest’ın her sütuna verdiği önem, Gini safsızlığındaki azalma üzerinden hesaplandı. Ham öznitelikleri karşılaştırmak için aynı değişkenden türetilen kategori göstergelerinin önemleri toplandı.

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

Gecikme süresi, teslimat süresi ve gecikme göstergesinin toplam payı %61,81 oldu. Bu üç değişken ilişkili olduğundan aynı bilgiyi kısmen paylaşabilir. Ayrıca çok sayıda bölünme noktası sunan değişkenlerin önemi yüksek görünebilir [9]. Önem sıralaması ilişkinin yönünü veya nedensel etkiyi göstermez. [Ham değişkenler](rf_onem_ham.csv) · [Kodlanmış sütunlar](rf_onem_kodlanmis.csv)

[Kodlanmış sütunların grafiği](figures/10_rf_kodlanmis.png) · [Ham önem grafiği](figures/11_rf_ham.png)

**Tablo 7. Ana eşikte doğru ve yanlış tahmin edilen siparişlerin özellikleri**

| Grup | Sipariş | Geciken | Çok satıcılı | Medyan teslimat (gün) | Medyan kargo (BRL) |
| --- | --- | --- | --- | --- | --- |
| TN | 15529 | %2,15 | %0,03 | 9,47 | 16,64 |
| FP | 1182 | %32,15 | %12,10 | 15,82 | 33,05 |
| FN | 1320 | %4,85 | %0,15 | 11,03 | 17,15 |
| TP | 1134 | %69,40 | %9,79 | 28,99 | 23,20 |

3–5 yıldız alan siparişlerde gecikme oranı yanlış pozitiflerde %32,15, doğru negatiflerde %2,15’ti. 1–2 yıldız alan siparişlerde medyan teslimat süresi, modelin kaçırdığı grupta 11,03 gün, doğru belirlediği grupta 28,99 gündü. Kaçırılan siparişlerin %95,15’i zamanında teslim edilmişti. Bu bulgu, teslimat bilgileriyle açıklanması güç olan düşük puanlara dikkat çekiyor. Hata analizi yalnızca betimleme amacıyla kullanıldı. [Grup özetleri](rf_hata_profili.csv)

## 8. Sınırlılıklar ve sonuç

Çalışma teslim edilmiş ve puan verilmiş siparişlerle sınırlıdır. Puan vermeyen müşterilerin deneyimleri farklı olabilir. Teslimat ve gecikme bilgileri sipariş anında henüz bilinmediğinden tahmin ancak teslimattan sonra yapılabilir. Uygulamada bu bilgilerin müşteri puan vermeden önce erişilebilir olduğu doğrulanmalıdır.

Rastgele ayrılmış tek bir test kümesi, gelecek dönemlerde veya yeni satıcı gruplarında modelin nasıl çalışacağını göstermez. Arama bütçesi sınırlı olduğundan modeller yalnızca incelenen ayarlar kapsamında karşılaştırılabilir.

En yüksek test AP’sini tüm öznitelikleri kullanan Random Forest elde etti. Gömülü seçim sütun sayısını azalttı, ancak dört modelde de ortalama CV AP’si düştü. F1’e göre seçilen ana eşik yanlış alarmları azaltırken düşük puanlı siparişlerin yarısından azını yakaladı. Duyarlılık hedefini karşılayan alternatif eşikte ise daha fazla siparişin incelenmesi gerekir. Uygulamada hangi kuralın uygun olduğu, bir siparişi gözden kaçırmanın ve yanlış alarm vermenin maliyetlerine bağlıdır.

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

[Elif’in defteri](../../notebooks/08_elif_random_forest.ipynb) ve [sonuç özeti](README.md) veri dosyası olmadan okunabilir. [Deney kaydı](sonuclar.json) model ayarlarını ve çalışma kimliklerini içerir.

Deney kaydındaki sürümler Python 3.14.10, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0 ve joblib 1.6.0’dır.

Sanal ortamda ayrıca SciPy 1.18.1, Matplotlib 3.11.2, threadpoolctl 3.8.0, IPython 9.19.1, ipykernel 7.4.0, nbformat 5.11.1 ve Jupyter 1.1.1 bulunur. Ortak bağımlılık listesinde sürümler sabitlenmediği için kurulum komutunda ayrıca belirtilmiştir.

### Temiz klonda kurulum

Aşağıdaki Windows PowerShell komutları Python 3.14.10’un kurulu olduğunu varsayar. Paketler yeni proje kopyasının sanal ortamına yüklenir.

```powershell
git clone https://github.com/erva-yeniaydin/Olist-Proje.git
Set-Location Olist-Proje
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt numpy==2.5.5 pandas==3.1.2 scikit-learn==1.10.0 joblib==1.6.0 scipy==1.18.1 matplotlib==3.11.2 threadpoolctl==3.8.0 ipython==9.19.1 ipykernel==7.4.0 nbformat==5.11.1 jupyter==1.1.1
.\.venv\Scripts\python.exe -m jupyter lab
```

1. Ekibin hazırladığı `data/processed/orders_clean.csv` dosyasını aynı konuma yerleştirin. Ham Olist tabloları bu aşamada doğrudan kullanılamaz. Satır sırasını, kodlamayı ve satır sonlarını koruyun. Defter dosya özetini, sütunları ve sınıf sayılarını denetler.
2. Proje kökünden veya `notebooks/` dizininden `08_elif_random_forest.ipynb` dosyasını açın. `.venv` çekirdeğini seçin. Üç çalıştırma anahtarı kapalı ve `SELECTION_CONFIRMED=True` iken hücreleri sırayla çalıştırın. Bu aşamada varsa bölme arşivi okunur, yoksa oluşturulur ve ön işleme denetlenir.
3. Deneyleri yeniden üretmek için yalnızca ayrı bir temiz klonda `REPRODUCE_FROM_SCRATCH=True` ayarını kullanın. Eski deney kayıtlarını veya joblib önbelleğini kopyalamayın. Bölüm 12’de her seferinde tek bir anahtarı açın, defteri kaydedin, çekirdeği yeniden başlatın ve hücreleri sırayla çalıştırın. Önce `RUN_CV` ile dokuz deneyi, sonra `RUN_OOF` ile iç içe çapraz doğrulamayı ve eşik seçimini, son olarak `RUN_FINAL_TEST` ile bağımsız test değerlendirmesini bir kez gerçekleştirin. Her aşamadan sonra ilgili anahtarı kapatın.
4. Yeni kayıtlar `data/processed/elif_runs/<kimlik>/` altında, özetler bu dizindeki `reproduced/` klasöründe saklanır. Yerel önbellek `data/ef/` altındadır. Defterdeki özgün tablolar ve grafikler korunur. Sonunda yeniden üretim ve çalıştırma anahtarlarını kapatın. Donanım ve sayısal yuvarlama farklılıkları süreleri ve sonuçların son basamaklarını etkileyebilir.

Yeni bir ortamda bölme ve kayıt adımları kontrol edildi. Eğitim ve test süreci bu ortamda baştan sona tekrarlanmadı.

### Veri, bölme ve çalışma kimlikleri

- Veri SHA-256 `b778a4cef4b6ad04dbccca7c8ec0d81e4f4e5cc53ca4b94c57ffd4cb47654df7`
- Sıralı bölme SHA-256 `d3f8b0ef91ba2bf86202f54245fc7a10bbf6a4c86dba8b4278fc952940cf4d55`
- Çalışma `3234dd5fbfcdbb35873dbe793853585b94e1468293226c8d07ca445a69cae7e5`
- Sabit karar planı `e7ee233da727583d8cad74117fd643212365b1ffa178f4c3a531e7a3930d904a`
