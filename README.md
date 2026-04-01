# Transformer, BERT ve GPT İncelemeleri 🚀

Bu repository, Modern Doğal Dil İşleme (NLP) mimarilerinin temel yapı taşlarını anlamak ve pratik uygulamalarını geliştirmek amacıyla oluşturulmuştur. Çalışma, 3 ana haftalık konsept üzerine inşa edilmiştir: Transformer mimarisini sıfırdan implemente etme, BERT ile duygu analizi/NER ve GPT-2 ile metin üretimi.

## 📂 Klasör Yapısı ve İçerikler

Proje üç ana klasöre ayrılmıştır:

### 1. `transformer-implementation/` (Hafta 6)
Bu bölüm, "Attention Is All You Need" makalesine dayanan orijinal Transformer mimarisinin Pytorch ile sıfırdan inşasını içerir.
* **`multi_head_attention.py`**: Multi-Head Attention mekanizması ve Positional Encoding kodlarını barındırır.
* **`train.py`**: Encoder-only sınıflandırma modelini eğitmek için yazılmış eğitim döngüsü.
* **`visualize_attention.py`**: Modelin kelimeler arası ilişkilere nasıl odaklandığını gösteren (Attention Weights) bir ısı haritası (heatmap) oluşturur.

### 2. `bert-fine-tuning/` (Hafta 7)
Bu bölüm, önceden eğitilmiş (pre-trained) BERT modellerinin spesifik görevler için ince ayar (fine-tuning) süreçlerini kapsar.
* **`bert-base-turkish-cased.py`**: `dbmdz/bert-base-turkish-cased` modeli kullanılarak Türkçe bir duygu analizi (sentiment analysis) veri seti üzerinde fine-tuning işlemini gerçekleştirir. Test doğruluğunu (accuracy) hesaplar.
* **`ner.py`**: Hugging Face pipeline kullanılarak Türkçe metinler üzerinde Varlık İsmi Tanıma (Named Entity Recognition - NER) işlemi yapar. Kişi (PER), Yer (LOC) ve Organizasyon (ORG) isimlerini ayrıştırır.

### 3. `gpt-2/` (Hafta 8)
Bu bölüm, Autoregressive bir model olan GPT-2'nin metin üretim (text generation) yeteneklerini inceler.
* **`ytu-ce-cosmos.py`**: `ytu-ce-cosmos/turkish-gpt2` modeli kullanılarak Türkçe metin üretimi yapılır. Üretim sürecindeki `Temperature` (yaratıcılık/rastgelelik) ve `top_p` (Nucleus Sampling) parametrelerinin metnin bağlamına ve tutarlılığına olan etkisi 5 farklı senaryo ile test edilmiştir.

## ⚙️ Kurulum ve Kullanım

Projeyi kendi bilgisayarınızda çalıştırmak için:

1. Repoyu klonlayın:
   ```bash
   git clone [https://github.com/KULLANICI_ADIN/transformer-bert-gpt.git](https://github.com/KULLANICI_ADIN/transformer-bert-gpt.git)
   cd transformer-bert-gpt