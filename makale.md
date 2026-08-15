# Büyük Veride Müşteriyi Anlamak: K-Means ile Davranışsal Segmentasyon ve Kampanya ROI Optimizasyonu

*Türkiye Yapay Zeka Akademisi Final Projesi — Makine Öğrenmesi ile Müşteri Davranış Analizi*

---

## Yönetici Özeti (Executive Summary)

Modern perakendede pazarlama bütçelerinin en büyük verimsizlik kaynağı **"herkese tek tip kampanya" (mass marketing)** yaklaşımıdır. Sadık ve yüksek harcama yapan bir müşteriye genel indirim sunmak marj kaybına; fiyata duyarlı bir müşteriye ise jenerik teklifler göndermek dönüşüm kaybına yol açar.

Bu çalışmada, bir perakende şirketine ait **2.206 müşterinin** demografik, davranışsal ve harcama dinamikleri gözetimsiz makine öğrenmesi (**K-Means Clustering**) ile modellenmiş; elde edilen 4 homojen müşteri personasının geçmiş 6 farklı pazarlama kampanyasına verdiği yanıtlar ve birim ekonomisi (**Unit Economics & ROMI**) analiz edilmiştir.

### Temel İş ve Finansal Bulgular
* **Sermaye İsrafının Önlenmesi:** Tüm müşteri tabanına rastgele kampanya çıkılması durumunda birim temas maliyetleri ($3/kişi) nedeniyle **kampanya başına -2.989 ₺ doğrudan net zarar** oluştuğu hesaplanmıştır.
* **Altın Kitle (Elite Segment - Cluster 1):** Müşteri tabanının %25,3'ünü oluşturan bu grup, **%28,80 kampanya yanıt oranı** ve genel ortalamanın **%160 üzerinde et ve gurme ürün harcamasıyla** doğrudan kârlılığı sağlayan ana ciro lokomotifidir.
* **Kanal Sürtünmesi ve Dijital Fırsat (Cluster 0):** Ayda ortalama 6,87 kez web sitesini ziyaret eden genç ailelerin satın alma dönüşümünün düşük kaldığı; bu kitlede sepet terkini önleyici ve fiyat hassasiyetine odaklı dinamik teşviklerin gerekliliği saptanmıştır.

---

## 1. Problem Tanımı ve İş Hedefleri

Bir perakende şirketinde pazarlama ve veri bilimi ekiplerinin kesişim noktasındaki iki temel soruya yanıt arandı:

1. **Davranışsal Ayrışma:** Müşteriler yalnızca demografik özelliklerine göre değil, sepet kompozisyonları ve kanal tercihleri bazında homojen hangi kümelere ayrılıyor?
2. **Finansal Elastikiyet:** Oluşturulan segmentler, geçmiş pazarlama kampanyalarına verilen tepkiler ve kampanya kârlılığı (ROMI) açısından istatistiksel ve finansal olarak nasıl farklılaşıyor?

---

## 2. Veri Seti Mimarisi ve Keşifsel Veri Analizi (EDA)

Analizde 2.216 tekil müşteriye ait 29 öznitelik incelenmiştir. Değişkenler 5 ana boyutta yapılandırılmıştır:

* **Demografi:** Doğum Yılı, Eğitim Düzeyi, Medeni Durum, Hane Geliri (`Income`), Çocuk/Genç Sayısı (`Kidhome`, `Teenhome`).
* **Harcama Kategorileri (Mnt*):** Şarap (`MntWines`), Meyve (`MntFruits`), Et (`MntMeatProducts`), Balık (`MntFishProducts`), Tatlı (`MntSweetProducts`) ve Altın (`MntGoldProds`) harcamaları.
* **Kanal Dinamikleri (Num*Purchases):** Web, Katalog, Fiziksel Mağaza alışveriş adetleri ve Aylık Web Ziyareti (`NumWebVisitsMonth`).
* **İlişki & Sadakat:** Müşteri kayıt süresi (`Tenure_Days`), Son alışverişten geçen gün (`Recency`), Şikayet durumu (`Complain`).
* **Kampanya Geri Dönüşleri:** Geçmiş 5 kampanya kabulü (`AcceptedCmp1-5`) ve en güncel kampanya yanıtı (`Response`).

### 2.1. Değişkenler Arası İlişkiler ve Korelasyon Matrisi

![Korelasyon Matrisi](resimler/01_correlation.png)

Korelasyon matrisi şu kritik iş sinyallerini ortaya koymuştur:
* **Gelir - Harcama İlişkisi:** Hane geliri ile et ve şarap harcamaları arasında kuvvetli pozitif ilişki ($r > 0.65$) bulunmaktadır.
* **Çocuk Sayısının Etkisi:** Evdeki çocuk ve genç sayısı arttıkça toplam sepet tutarı ve gurme ürün harcamaları belirgin şekilde düşmektedir ($r < -0.50$).
* **Katalog Kanalı Gücü:** Katalog alışverişleri, doğrudan yüksek gelirli ve yüksek harcama yapan kitleyle en güçlü korelasyona ($r \approx 0.70$) sahip kanaldır.

### 2.2. Kategori ve Kanal Tercihleri

![Kategoriye Göre Harcama](resimler/04_spending_by_category.png)
![Kanal Dağılımı](resimler/05_channel_pie.png)

* **Ciro Omurgası:** Toplam harcamanın açık ara lideri **Şarap (%50.2)** ve **Et Ürünleri (%28.1)** kategorileridir.
* **Kanal Ağırlığı:** Satış adetlerinin **%46.4'ü fiziksel mağazalardan**, **%32.5'i web kanalından**, **%21.1'i katalogdan** gerçekleşmektedir.

---

## 3. Veri Ön İşleme ve Metodolojik Tercihler

### 3.1. Eksik Değerlerin İncelenmesi
`Income` değişkenindeki 24 eksik kayıt incelenmiştir. Gelir dağılımı sağa çarpık (right-skewed) olduğu için ortalama yerine **Medyan İmputasyonu** tercih edilmiş, böylece uç değerlerin yapay bir sapma yaratması engellenmiştir.

![Gelir Dağılımı](resimler/02_income_dist.png)

### 3.2. Outlier Yönetimi: Trimming (Silme) vs. Winsorizasyon
Ham veride standart $1.5 \times \text{IQR}$ kuralı ile satır silme (trimming) uygulandığında veri setinin **2.216 satırdan 828 satıra gerilediği (%62.6 veri kaybı)** görülmüştür. Bu denli büyük bir kayıp veri setinin temsil gücünü yok edeceğinden, çok değişkenli yapıyı korumak adına **IQR Tabanlı Çift Yönlü Winsorizasyon (Capping)** uygulanmıştır:

```python
for col in continuous_cols:
    Q1 = df_winsorized[col].quantile(0.25)
    Q3 = df_winsorized[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df_winsorized[col] = np.clip(df_winsorized[col], lower_bound, upper_bound)
```

![Winsorizasyon Sonrası Boxplot](resimler/03_boxplots_winsorized.png)

### 3.3. Öznitelik Mühendisliği (Feature Engineering)
* **Age:** Veri setinin referans yılı (2014) baz alınarak `Year_Birth` üzerinden hesaplandı; 75 yaş üzerindeki 3 biyolojik aykırı kayıt temizlendi.
* **Tenure_Days:** Müşterinin sisteme kayıt tarihinden (`Dt_Customer`) referans tarihe kadar geçen gün sayısı.
* **TotalSpending:** 6 harcama kategorisinin toplamı.
* **Children & Is_Parent:** `Kidhome` ve `Teenhome` toplanarak çocuk sayısı ve ebeveynlik bayrağı türetildi.

> **Senior Data Scientist Metodolojik Notu (Feature Weighting Bias & Mesafe Geometrisi):**  
> K-Means gibi Öklid mesafesine dayalı algoritmalarda, alt bileşenler (`MntWines`, `MntMeatProducts` vb.) ile bunların doğrusal toplamı olan `TotalSpending`'in aynı anda modele verilmesi harcama boyutunun ağırlığını çarpan etkisiyle artırır. Benzer şekilde One-Hot Encoded kategorik değişkenler küresel (spherical) kümeleme geometrisini bozar. Bu projede harcama odaklı segmentasyon hedeflendiği için bu ağırlıklandırma iş problemine uygun bir domain tercihi olarak benimsenmiştir; karma veri tipleri için alternatif olarak *K-Prototypes* ve *FAMD/PCA öncesi kümeleme* mimarileri de değerlendirilmelidir.

---

## 4. Modelleme: K-Means Kümeleme

### 4.1. Optimum Küme Sayısı ($K$) Belirleme
Optimum $K$ değerini belirlemek için **Dirsek Yöntemi (Elbow Method / WCSS)** ve **Silhouette Analizi** $K \in [2, 10]$ aralığında değerlendirilmiştir:

![Elbow ve Silhouette](resimler/06_elbow_silhouette.png)

Dirsek eğrisinin kırıldığı ve Silhouette profilinin dengeli seyrettiği **$K=4$** noktası; hem istatistiksel ayrışma hem de pazarlama departmanının operasyonel olarak yönetebileceği persona sayısı açısından en uygun model olarak seçilmiştir.

```python
kmeans = KMeans(n_clusters=4, init='k-means++', random_state=42, n_init=10)
clusters = kmeans.fit_predict(df_scaled)
```

### 4.2. Model Doğrulama ve Performans Metrikleri

| Metrik | Değer | Yorum |
|---|:---:|---|
| **Silhouette Skoru** | **0.1480** | Müşteri verilerinde geçiş bölgelerinin doğallığını ve yapısal ayrışmayı gösterir. |
| **WCSS (Inertia)** | **40.767,27** | K=4 seviyesinde küme içi varyansın stabilize olduğunu kanıtlar. |
| **PCA (2 Bileşen) Varyansı** | **%39.0** | 34 boyutlu karmaşık uzayın 2 boyutta temsil edilen ana varyans payı. |

![PCA Dağılımı](resimler/09_pca_scatter.png)

---

## 5. Dört Müşteri Personası ve Detaylı Segment Profilleri

Oluşturulan 4 kümenin demografik, davranışsal ve harcama metrikleri:

| Metrik | Cluster 0: Genç & Bütçe Odaklı | Cluster 1: Elite (Yüksek Değerli) | Cluster 2: Aktif Omnichannel | Cluster 3: Düşük Etkileşimli Aile |
|---|:---:|:---:|:---:|:---:|
| **Müşteri Sayısı (N)** | 576 (%26.1) | 559 (%25.3) | 551 (%25.0) | 520 (%23.6) |
| **Ortalama Yaş** | 36.6 | 45.6 | 48.6 | 50.2 |
| **Ortalama Gelir** | 28.891 ₺ | **75.740 ₺** | 59.497 ₺ | 43.535 ₺ |
| **Toplam Harcama** | 93.6 ₺ | **1.242,9 ₺** | 796.0 ₺ | 134.3 ₺ |
| **Ort. Çocuk Sayısı** | 0.84 | 0.15 | 1.14 | **1.71** |
| **Aylık Web Ziyareti** | **6.87** | 2.70 | 5.12 | 5.23 |
| **Katalog Satın Alma** | 0.56 | **5.81** | 3.10 | 0.65 |
| **Son Kampanya Yanıtı (`Response`)** | %11.98 | **%28.80** | %12.89 | %5.58 |

![Kampanya Isı Haritası](resimler/07_campaign_heatmap.png)
![Son Kampanya Yanıt Oranları](resimler/08_response_rate.png)

### Persona Derin Analizleri:

1. **Cluster 1 — Elite (Altın Müşteriler):**
   * Çocuksuz veya tek çocuklu, yüksek gelirli (~75.7k ₺) profesyoneller.
   * Et ürünlerinde genel ortalamanın **%160**, balıkta **%147**, şarapta **%98** üzerinde harcama yaparlar.
   * Kampanyalara verdikleri **%28.80'lik yanıt oranı** ile diğer tüm gruplardan 2.5 ila 5 kat daha yüksek dönüşüm sergilerler. Katalog kanalını en aktif kullanan gruptur (ort. 5.81 alışveriş).

2. **Cluster 2 — Aktif Omnichannel:**
   * Orta-üst gelir (~59.5k ₺) ve aile yapısına (ort. 1.14 çocuk) sahip kitle.
   * Hem fiziksel mağazada hem de web kanalında dengeli ve yüksek sepet ortalamasına (796.0 ₺) sahiptir.
   * Kampanya yanıt oranı (%12.89) ortalamanın üzerindedir.

3. **Cluster 0 — Genç & Dijital Vitrin Gezgini:**
   * En genç grup (ort. 36.6 yaş) ve en düşük gelir seviyesi (~28.9k ₺).
   * Aylık ortalama 6.87 web ziyareti ile sitede en çok vakit geçiren gruptur; ancak sepet ortalaması (93.6 ₺) düşüktür. Yüksek satın alma niyeti vardır fakat fiyat engeline takılmaktadır.

4. **Cluster 3 — Düşük Etkileşimli Geniş Aile:**
   * En yüksek yaş (50.2) ve en yüksek çocuk oranına (ort. 1.71) sahip segment.
   * Kampanyalara yanıt oranı yalnızca **%5.58** olup toplam harcamaları 134.3 ₺ ile sınırlıdır. Mevcut kampanya ve ürün karması bu grubun ilgisini çekmemektedir.

---

## 6. Birim Ekonomi ve Kampanya Finansal Simülasyonu (Unit Economics & ROMI)

Veri setinde yer alan operasyonel parametreler:
* **Müşteri Başına İletişim / Teklif Maliyeti (`Z_CostContact`):** $3 ₺
* **Kampanya Başarı Geliri (`Z_Revenue`):** $11 ₺

### Senaryo Bazlı Kâr / Zarar Analizi (P&L Simulation):

| Pazarlama Stratejisi | Hedef Kitle (N) | İletişim Maliyeti | Beklenen Dönüşüm Geliri | Net Kampanya Kârı / Zararı |
|---|:---:|:---:|:---:|:---:|
| **1. Herkese Tek Tip Kampanya (Mass Marketing)** | 2.206 Kişi | 6.618 ₺ | 3.629 ₺ | **-2.989 ₺ (Net Zarar)** |
| **2. Sadece Cluster 1 (Elite) Hedeflemesi** | 559 Kişi | 1.677 ₺ | 1.771 ₺ | **+94 ₺ (Doğrudan Kâr)** |
| **3. Cluster 1 + Cluster 2 Odaklı Kampanya** | 1.110 Kişi | 3.330 ₺ | 3.338 ₺ | **+8 ₺ (Başabaş + Yüksek Sepet)** |
| **4. Sadece Cluster 3 (Düşük Etkileşim) Kampanyası** | 520 Kişi | 1.560 ₺ | 319 ₺ | **-1.241 ₺ (Ağır Zarar)** |

> **Finansal Strateji Çıkarımı:**  
> Segmentasyon yapılmadan tüm kitleye kampanya çıkıldığında şirket her seferinde yaklaşık **3.000 ₺ zarar** etmektedir. Bütçe Cluster 1 ve Cluster 2'ye tahsis edildiğinde doğrudan kampanya marjı pozitife geçmekte; bu grupların 800 - 1.250 ₺ aralığındaki devasa sepet büyüklükleri sayesinde perakende cirosu maksimize edilmektedir.

---

## 7. Segment Bazlı Stratejik Pazarlama ve Aksiyon Matrisi

```
+---------------------------------------------------------------------------------------------------------+
| Segment                 | Öncelikli İletişim Kanalı | Önerilen Pazarlama Aksiyonu & Kampanya Türü        |
+---------------------------------------------------------------------------------------------------------+
| Cluster 1 (Elite)       | Özel VIP Katalog, E-Posta | * Özel Şarap Tadımı ve Gurme Et Kulübü Üyeliği    |
| (559 Müşteri - %25.3)   | Doğrudan Müşteri Temsilcisi| * Minimum harcama koşullu lüks ürün hediyeleri     |
|                         |                           | * Erken erişimli özel indirim günleri               |
+---------------------------------------------------------------------------------------------------------+
| Cluster 2 (Omnichannel) | Web + Mobil Push + SMS    | * "Webden al, mağazadan teslim al" (BOPIS) teklifi |
| (551 Müşteri - %25.0)   | Mağaza Kasa Arkası İndirim| * Aile boyu çoklu ürün indirim paketleri (Bundle)  |
|                         |                           | * Çapraz kategori tamamlama sadakat puanları       |
+---------------------------------------------------------------------------------------------------------+
| Cluster 0 (Genç/Web)    | Mobil Uygulama, E-Posta   | * Terk edilmiş sepet bildirimleri ve anlık kuponlar|
| (576 Müşteri - %26.1)   | Web Pop-up Bildirimleri   | * İlk siparişe özel ücretsiz kargo teşviki         |
|                         |                           | * Bütçe dostu, dinamik fiyatlandırmalı ürünler     |
+---------------------------------------------------------------------------------------------------------+
| Cluster 3 (Düşük Etk.)  | Maliyetsiz Toplu E-Posta  | * Yüksek maliyetli basılı katalog/SMS gönderimi iptal|
| (520 Müşteri - %23.6)   | ve Organik Sosyal Medya   | * Sadece temel gıda ve zorunlu tüketim kampanyaları|
|                         |                           | * Kaynakların kârlı segmentlere kaydırılması       |
+---------------------------------------------------------------------------------------------------------+
```

---

## 8. MLOps, Üretim Ortamı ve İleri Analitik Yol Haritası

Bir veri bilimi projesinin başarısı yalnızca model kurmakla değil, modeli yaşayan bir sistem olarak üretim ortamına (Production) entegre etmekle ölçülür:

1. **Canlı Skorlama Pipeline'ı (Real-Time Inference):** Yeni kayıt olan veya ilk 3 alışverişini tamamlayan müşteriler, kayıtlı `scaler.pkl` ve `kmeans_model.pkl` nesneleri üzerinden gerçek zamanlı olarak bu 4 personadan birine atanmalı ve CRM sistemine otomatik etiketlenmelidir.
2. **Segment Kayması Takibi (Cluster Drift Monitoring):** Müşterilerin yaşam döngüsü değiştikçe (terfi alma, çocuk sahibi olma vb.) kümeler arası geçişler **Population Stability Index (PSI)** metriği ile 3 aylık periyotlarda izlenmeli; $PSI > 0.2$ durumunda model yeniden eğitilmelidir.
3. **Uplift Modeling (Artış Modellemesi):** Cluster 1 zaten organik olarak yüksek harcama eğilimindedir. Gelecek aşamada Causal ML (Nedensel Çıkarım) teknikleri kullanılarak kampanyanın gerçekten satın alma kararını değiştirdiği *"İkna Edilebilirler"* (Persuadables) kitlesi tespit edilmelidir.
4. **A/B Test Çerçevesi:** %20 Kontrol (Standart pazarlama) ve %80 Test (Segment bazlı hiper-kişiselleştirilmiş teklifler) gruplarıyla ROMI artışı istatistiksel hipotez testleri ile doğrulanmalıdır.

---

## 9. Sonuç ve Metodolojik Öğrenimler

Bu proje, denetimsiz makine öğrenmesinin yalnızca matematiksel bir kümeleme aracı olmadığını; **doğru öznitelik mühendisliği, geometrik mesafe duyarlılığı ve iş birimi P&L matematiğiyle birleştiğinde doğrudan kâr marjını artıran stratejik bir karar destek sistemine dönüştüğünü** ortaya koymuştur.

Outlier yönetiminde silme yerine winsorizasyon tercihi veri tabanını kurtarmış; kampanya etiketlerinin modelleme dışı bırakılıp doğrulama aşamasında kullanılması ise modelin tarafsız, gerçek davranışsal temellere oturmasını sağlamıştır.

---

* **Teknoloji Yığını:** Python, Pandas, NumPy, Scikit-learn (KMeans, StandardScaler, PCA, silhouette_score), Seaborn, Matplotlib.
* **Proje Kodları ve Analiz Notebook'u:** [`customer_segmentations_traiacademyV2.ipynb`](customer_segmentations_traiacademyV2.ipynb)