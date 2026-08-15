# K-Means ile Müşteri Segmentasyonu: Kim Bizim "Altın" Müşterimiz?

*Türkiye Yapay Zeka Akademisi Final Projesi — Makine Öğrenmesi ile Müşteri Davranış Analizi*

Bir pazarlama ekibi için en pahalı hatalardan biri, tüm müşterilere aynı kampanyayı göndermektir. Sadık ve yüksek harcama yapan bir müşteriye gönderilen genel bir indirim kuponu bütçe israfıdır; fiyata duyarlı bir müşteriye gönderilmeyen bir indirim ise kaçırılmış bir fırsattır. Bu projede amacım, gözetimsiz öğrenme (unsupervised learning) yöntemleriyle bu soruna veri temelli bir cevap aramaktı: **Müşteriler hangi davranışsal segmentlere ayrılıyor, ve bu segmentler kampanya başarısı açısından gerçekten farklı mı?**

## 1. Veri Seti

Kullandığım veri seti, bir perakende/gıda şirketinin **2.240 müşterisine** ait 29 değişkenden oluşuyor: demografik bilgiler (doğum yılı, eğitim, medeni durum, gelir, çocuk sayısı), ürün kategorilerine göre harcamalar (şarap, et, balık, meyve, tatlı, altın ürünleri), satın alma kanalları (web, katalog, mağaza), web etkileşimi ve beş farklı pazarlama kampanyasına verilen yanıtlar.

Veri setinde `Income` sütununda 24 eksik değer bulunuyordu; bu satırları çıkardıktan sonra analiz **2.216 müşteri** üzerinden ilerledi.

## 2. Veri Hazırlama

### Aykırı Değerler
İlk bakışta `Year_Birth` sütununda 1900 doğumlu birkaç kayıt, `Income` dağılımında ise 600.000'in üzerinde uç değerler dikkat çekti. Aykırı değerleri doğrudan silmek veri setinin dörtte birinden fazlasını kaybetmeme neden olduğu için (2.216 satırdan yaklaşık 800'e düşüş), bunun yerine **IQR (Interquartile Range) yöntemiyle winsorizasyon** uyguladım: alt/üst sınırların dışındaki değerleri sınıra çektim, veri kaybı yaşamadan uç değerlerin etkisini azalttım.

![Winsorizasyon sonrası boxplot'lar](charts/03_boxplots_winsorized.png)

### Öznitelik Mühendisliği
Ham sütunlar yerine modele daha anlamlı sinyaller vermek için yeni değişkenler türettim:

```python
REFERENCE_YEAR = 2014
df_winsorized['Age'] = REFERENCE_YEAR - df_winsorized['Year_Birth']

last_date = datetime.datetime(2014, 10, 4)
df_winsorized['Tenure_Days'] = (last_date - df_winsorized['Dt_Customer']).dt.days

df_winsorized['TotalSpending'] = df_winsorized[spending_cols].sum(axis=1)
df_winsorized['Children'] = df_winsorized['Kidhome'] + df_winsorized['Teenhome']
df_winsorized['Is_Parent'] = (df_winsorized['Children'] > 0).astype(int)
```

75 yaşın üzerindeki birkaç aykırı kayıt temizlendi, kategorik değişkenler (`Education`, `Marital_Status`) one-hot encoding ile sayısala çevrildi ve tüm öznitelikler `StandardScaler` ile ölçeklendirildi — çünkü K-Means, Öklid mesafesine dayandığı için ölçeklerin birbirine yakın olması kritik.

### Değişkenleri Anlamlandırmak İçin Korelasyon Analizi
Segmentasyona geçmeden önce değişkenler arası ilişkilere bakmak, hangi sinyallerin birlikte hareket ettiğini görmemi sağladı:

![Korelasyon matrisi](charts/01_correlation.png)

Gelir ile toplam harcama arasında güçlü pozitif bir ilişki, çocuk sayısı ile harcama arasında ise negatif bir ilişki gözlemledim — bu, kümeleme sonuçlarını yorumlarken elime önemli bir ipucu verdi.

## 3. Keşifsel Veri Analizi

Harcama kategorilerine bakıldığında şarap (`MntWines`) ve et ürünleri açık ara en yüksek payı alıyor:

![Kategoriye göre toplam harcama](charts/04_spending_by_category.png)

Satın alma kanalı tercihinde ise mağaza hâlâ baskın kanal, fakat web'in payı da göz ardı edilemeyecek kadar büyük:

![Kanal dağılımı](charts/05_channel_pie.png)

## 4. Yöntem: K-Means Kümeleme

Mesafe tabanlı, ölçeklenebilir ve yorumlanabilir olması nedeniyle segmentasyon için **K-Means** algoritmasını seçtim. Doğru küme sayısını (K) belirlemek için hem **Elbow (Dirsek) Yöntemi** hem de **Silhouette Skoru**nu K=2'den K=10'a kadar denedim:

![Elbow ve Silhouette grafikleri](charts/06_elbow_silhouette.png)

Dirsek grafiğinde eğimin belirgin şekilde yavaşladığı ve silhouette skorunun görece istikrarlı kaldığı nokta olan **K=4**'ü seçtim; bu hem yorumlanabilir bir segment sayısı hem de istatistiksel olarak makul bir denge sundu.

```python
kmeans = KMeans(n_clusters=4, init='k-means++', random_state=42, n_init=10)
clusters = kmeans.fit_predict(df_scaled)
```

**Performans metrikleri (K=4):**
- Silhouette Skoru: **0.189**
- WCSS (Inertia): **40.079**

Silhouette skoru mütevazı ama pozitif — bu, kümelerin rastgele olmadığını, aralarında yapısal bir ayrım bulunduğunu, ancak gerçek dünya müşteri verisinde beklendiği gibi kümeler arasında net olmayan geçiş bölgeleri de olduğunu gösteriyor.

Kümelerin ayrışımını görselleştirmek için 34 boyutlu veriyi **PCA** ile 2 boyuta indirgedim (açıklanan varyans oranı: %40.3):

![PCA görselleştirmesi](charts/09_pca_scatter.png)

## 5. Sonuçlar: Dört Müşteri Segmenti

Kümeleme sonrası her segmentin demografik ve davranışsal profilini çıkardım:

| Küme | N | Yaş (ort.) | Gelir (ort.) | Toplam Harcama (ort.) | Çocuk (ort.) | Kampanya Yanıt Oranı |
|---|---|---|---|---|---|---|
| **Elite Segment** | 509 | 45.5 | 75.813 ₺ | 1.246,7 | 0.05 | **%30.06** |
| **Aktif Orta Segment** | 628 | 48.6 | 60.604 ₺ | 810,9 | 1.15 | %12.90 |
| **Bütçe Bilinçli Geniş Aile** | 1.015 | 43.2 | 36.114 ₺ | 107,5 | 1.28 | %9.26 |
| **Düşük Etkileşimli Küçük Grup** | 54 | 36.5 | 20.306 ₺ | 77,9 | 0.72 | %3.70 |

Kampanya kabul oranlarının kümelere göre dağılımı bu farkı çok net gösteriyor:

![Kampanya kabul heatmap](charts/07_campaign_heatmap.png)

![Son kampanya yanıt oranı](charts/08_response_rate.png)

### Elite Segment (509 müşteri)
Neredeyse hiç çocuğu olmayan, ortalama geliri ~76.000₺ olan bu grup, toplam harcamada (~1.247₺) ve **son kampanyaya yanıt oranında (%30.06)** diğer tüm segmentleri fark atarak geride bırakıyor. Bu, veri setindeki en küçük dilim değil ama şirketin gelirine orantısız katkı sağlayan "altın" kitle.

### Aktif Orta Segment (628 müşteri)
Orta-üst gelir düzeyi ve ortalamanın üzerinde kampanya yanıtı (%12.90) ile ikinci en değerli grup. Web ve mağaza kanallarında dengeli bir kullanım gösteriyor.

### Bütçe Bilinçli Geniş Aile (1.015 müşteri)
Veri setinin en kalabalık segmenti. Düşük gelir, yüksek çocuk sayısı ve düşük harcama ile karakterize ediliyor. Kampanya yanıtı düşük (%9.26) — fiyat hassasiyeti yüksek bir kitle olduğu için genel indirimlerden çok, bütçe dostu ve ihtiyaç odaklı tekliflere daha iyi yanıt verebilir.

### Düşük Etkileşimli Küçük Grup (54 müşteri)
En küçük ve en düşük gelirli grup; kampanyalara neredeyse hiç yanıt vermiyor (%3.70). Bu segment için mevcut pazarlama yaklaşımının işe yaramadığı açık — ya farklı bir kanal ya da tamamen farklı bir teklif yapısı denenmeli.

## 6. Çıkarımlar ve Öneriler

1. **Bütçe önceliklendirmesi:** Pazarlama harcamalarının önemli bir kısmı, dönüşüm oranı diğer segmentlerin 3-8 katı olan Elite Segmente yönlendirilmeli.
2. **Ürün odaklı stratejiler:** Şarap ve et ürünleri kategorilerinde yüksek harcama eğilimi olan Elite Segment için premium/kişiselleştirilmiş teklifler geliştirilebilir.
3. **Kanal optimizasyonu:** Bütçe bilinçli geniş aile segmentinin web etkileşimi görece yüksek; bu trafiği satın almaya çevirecek kişiselleştirilmiş indirimler denenebilir.
4. **Düşük etkileşimli grup için yeniden değerlendirme:** Bu segmentin küçük boyutu (n=54) göz önüne alındığında, agresif kampanya yatırımı yerine daha ucuz, otomatikleştirilmiş sadakat teşvikleri daha mantıklı olabilir.

## 7. Sınırlılıklar

Silhouette skorunun (0.189) mükemmelden uzak olması, müşteri davranışının doğası gereği net sınırlarla ayrılmadığını gösteriyor — bu, gerçek dünya davranışsal verisinde sık karşılaşılan bir durum. PCA'da iki bileşenin toplam varyansın sadece %40'ını açıklaması da, kümelerin daha yüksek boyutlu bir uzayda ayrıştığını, 2 boyutlu görselleştirmenin yalnızca kabaca bir fikir verdiğini hatırlatıyor. İleride Gaussian Mixture Models veya hiyerarşik kümeleme gibi alternatif yöntemlerle karşılaştırma yapmak, segment sınırlarının sağlamlığını test etmek için değerli olabilir.

## Kapanış

Bu proje bana gösterdi ki müşteri segmentasyonu sadece bir kümeleme egzersizi değil, aynı zamanda bir **hikaye anlatma** işi. Sayılar tek başına bir anlam ifade etmiyor; "Elite Segment neden bu kadar farklı?" veya "Düşük etkileşimli grup neden bu kadar sessiz?" sorularını sorduğunuzda, veri gerçek bir iş stratejisine dönüşüyor.

---

*Kullanılan araçlar: Python, Pandas, Scikit-learn (KMeans, StandardScaler, PCA, silhouette_score), Seaborn, Matplotlib.*
*Proje kodlarının tamamına [buradan] ulaşabilirsiniz.*
