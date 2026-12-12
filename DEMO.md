# 4–5 dakikalık sunum

Önceden Ollama'yı açın, `BASLAT.cmd` ile uygulamayı başlatın. İlk model çağrısı model yükleme nedeniyle daha uzun sürebilir.

1. **0:00–0:35 — Problem ve veri.** Veri ekranında 12.330 oturum, 17 özellik ve sınıf dengesizliğini gösterin. Hedef Revenue: alışveriş var/yok.
2. **0:35–1:00 — Plan.** İş akışına `Eğitim verisinin yüzde 10'unu kullan, üç modeli karşılaştır, eşik 0.5 olsun` yazın. Planı gösterip onaylayın.
3. **1:00–2:30 — Ajanlar.** Ana ajanın sırayla verdiği görevleri ve araç raporlarını gösterin. Aykırı değer sorusunda durduğunu gösterip kayıtları koruyun. Yavaş donanımda kayıtlı gerçek çalışma günlüklerini de kullanın; bunları canlı çalışmaymış gibi anlatmayın.
4. **2:30–3:30 — Sonuçlar.** Aynı test kümesini, precision/recall/F1 farkını ve maliyeti anlatın. Kontrollü deney panelinde %100 veri, eşik 0.5: RF F1 yaklaşık 0.669; LR 0.620; DT 0.594. Accuracy tek başına dengesiz sınıfta yeterli değildir.
5. **3:30–4:30 — Değişiklik.** `Eşiği 0.3 yap ve son iki ajanı yeniden çalıştır` yazın. Onaylayın. Veri hazırlığı korunur; son iki ajan tekrar çalışır. Daha düşük eşik genellikle recall'u artırır, yanlış pozitifleri de artırabilir.

## Hoca değişiklik isterse

| İstek | Nerede / nasıl? |
|---|---|
| Eşiği değiştir | Doğal dil komutuyla threshold; `shopflow/config.py` varsayılanı |
| Karar ağacını küçült | `Maksimum derinlik 4 olsun` komutu; `metrics.estimators` kullanır |
| Ağaç sayısını değiştir | `Random Forest 60 ağaç kullansın` komutu |
| Aykırı tespitini devre dışı bırak | Tespit raporunu gösterip kayıtları koru; hesaplama sonucuna etkisi yok. Kodu değiştirmesi istenirse `Workflow._outliers` içinde tümü False maske + yöntem açıklaması dönülmeli, 6 aşama raporlaması korunmalı. |
| Ajan raporuna alan ekle | `shopflow/workflow.py` içindeki ilgili `_stage` metodunun sözlüğüne araçtan hesaplanan alanı ekle |
| LLM çağrılarını göster | Monitör tablosu ve `artifacts/.../events.jsonl` içindeki `llm_call` |
| Eğitim/test ayrımı nasıl sabit? | Dedup sonrası seed=42 stratified %80/%20; satır kimlikleri ve split hash kaydedilir |
| Neden CrewAI? | Yönerge eşdeğer ajan kütüphanesine izin verir. Son uygulamada yedi gerçek CrewAI ajanı kullanılır; proposal'daki smolagents yerine bu altyapı seçildi. |
| Ajan yerine sabit kod mu? | Hesaplama araçları sabittir; araç/ajan çağrısını ve rapor incelemesini gerçek LLM yapar. Sıra ve onay sınırları Python ile korunur. Sahte test sağlayıcısı yalnızca test dosyasındadır. |
| Bellek neyi ölçüyor? | Süreç RSS tepe + tabana göre artış; 10 ms örnekleme ve Python tracemalloc ayrı. Toplam sistem belleği değildir. |

Her iki öğrenci `agents.py`, `workflow.py` ve `metrics.py` dosyalarının işlevini bilmeli. Sunumda gelebilecek değişiklikler önceden bilinmez.
