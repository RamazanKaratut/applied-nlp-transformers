from transformers import pipeline

print("1. BERT NER Modeli Yükleniyor...")
# Türkçe Named Entity Recognition (NER) için özel olarak eğitilmiş BERT modeli
model_name = "savasy/bert-base-turkish-ner-cased"

# pipeline ile NER boru hattını oluşturuyoruz.
# aggregation_strategy="simple" ayarı, "Mus" ve "tafa" gibi alt kelimelere bölünen 
# isimleri otomatik olarak birleştirip tek bir "Mustafa" kelimesi haline getirir.
ner_pipeline = pipeline("ner", model=model_name, aggregation_strategy="simple")

print("Model başarıyla yüklendi!\n")

# Test edeceğimiz Türkçe metinler (Kişi, Yer ve Organizasyon içeriyor)
test_metinleri = [
    "Mustafa Kemal Atatürk, 1920 yılında Ankara'da Türkiye Büyük Millet Meclisi'ni kurdu.",
    "Ramazan Karatut, 2026 yılında Kayseri'de Kayseri Üniversitesi'ne devam ediyor.",
    "Eyüp Can Şen, Kayseri'de Şen Holding'i kurdu."
]

# Her bir metin için NER analizi yapalım
for i, metin in enumerate(test_metinleri, 1):
    print("=" * 60)
    print(f"Senaryo {i}: {metin}")
    print("-" * 60)
    
    # Modeli metin üzerinde çalıştır
    sonuclar = ner_pipeline(metin)
    
    # Çıktıları formatlı bir şekilde yazdır
    for varlik in sonuclar:
        kelime = varlik['word']
        etiket = varlik['entity_group']
        skor = varlik['score']
        
        # Etiketleri Türkçeye çevirelim (Daha okunaklı olması için)
        if etiket == 'PER':
            turkce_etiket = "Kişi (PER)"
        elif etiket == 'LOC':
            turkce_etiket = "Yer (LOC)"
        elif etiket == 'ORG':
            turkce_etiket = "Organizasyon (ORG)"
        else:
            turkce_etiket = f"Diğer ({etiket})"
            
        print(f"Tespit Edilen : {kelime:<25} | Etiket: {turkce_etiket:<20} | Güven Skoru: %{skor*100:.2f}")

print("\nNER İşlemi Tamamlandı!")