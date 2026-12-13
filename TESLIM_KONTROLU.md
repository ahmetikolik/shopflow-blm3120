# Teslim kontrolü — 13 Aralık 2026

Ahmet Yıldırım (23011071) · Enes Çetin (22011042)

## Doğrulananlar

| Kontrol | Sonuç / kanıt |
|---|---|
| Otomatik testler | 17 test geçti; `artifacts/test_results.txt` |
| Gerçek Qwen + CrewAI | %10 / %50 / %100 eğitim oranında altı aşama tamamlandı; toplam 72 gerçek LLM çağrısı, 0 çağrı hatası; `artifacts/live_verification/` |
| Gerçek tarayıcı | Plan onayı, aykırı değer çıkarma onayı, altı ajan, sonuç ekranı, CSV ve ZIP indirme başarılı; `artifacts/ui_audit/verification.json` |
| Doğal dille yeniden çalıştırma | Eşik 0.5 → 0.3; yalnızca algorithms ve evaluation tekrar çalıştı. Test ayrımı, olasılıklar ve ham CSV korundu. |
| Kontrollü deneyler | 18 model eğitimi, 54 ölçüm satırı. Kaydedilmiş tahminlerden 54 satırın tüm başarı metrikleri bağımsız olarak yeniden hesaplandı ve eşleşti. |
| Veri ayrımı | Tekrarlı satırlar ayrımdan önce çıkarıldı; 9.764 eğitim / 2.441 test kaydı, kesişim yok. Dönüşümler eğitim verisinde öğrenildi. |
| Rapor | 5 sayfa ana metin; şekiller ve kaynaklarla toplam 11 sayfa. Görsel kontrol yapıldı. |
| ZIP taşınabilirliği | ZIP ayrı klasöre açıldı; orada da 17 test geçti ve PDF yeniden üretildi. Kaynak dosyalar arşivle birebir karşılaştırıldı. |
| Teslim içeriği | Güncel yorumlu kod, `KOD_ANLATIMI.md`, `DEMO.md`, tam promptlar, veri atfı, deney/ajan kayıtları ve rapor mevcut. Git geçmişi, gerçek .env dosyaları ve geçici hata günlükleri pakete alınmadı. |

Tahmin CSV'lerinden sıralama metriklerini yeniden hesaplarken `pd.read_csv(..., float_precision='round_trip')` kullanılır. Böylece özgün kayan nokta olasılıkları ve aralarındaki eşitlikler korunur.

## Kontrolde düzeltilenler

- Önceki çalışma varken yeni CSV seçilince plan artık seçili dosyayla başlar.
- Yeni tur tamamlanmadan önceki turun sonuçları güncel sonuç olarak gösterilmez.
- Windows'taki geçici dosya okuma kilidinde atomik durum kaydı sınırlı sayıda yeniden denenir; kalıcı hata gizlenmez. Her iki durum da test edilir.
- Rapor üretimi, başka bilgisayara ait kayıtlı mutlak günlük yoluna bağımlı değildir. Model yanıtının JSON girintileri ana metni altıncı sayfaya taşırmaz.
- Tarayıcı/rapor doğrulama bağımlılıkları `requirements-dev.txt` içinde belirtildi.

## Gönderilecek dosya

`TP_23011071_22011042.zip` — `purchase_agents/report/Final_Report.pdf` raporu ZIP'in içindedir.

Yönergedeki e-posta: **blm3581ir@gmail.com**

Konu: **[TermProject] 23011071 – Ahmet Yıldırım / 22011042 – Enes Çetin**

Son tarih: **13 Aralık 2026, 23.59**. Bu kontrol e-posta gönderimi yapmaz.

Sunumdan önce Ollama açık olmalı; uygulama `BASLAT.cmd` ile başlatılır. Kurulum ve tekrar üretme adımları `README.md`, 4–5 dakikalık sunum planı `DEMO.md` içindedir. Kontroller mevcut Windows/Python 3.11 ortamında yapıldı.
