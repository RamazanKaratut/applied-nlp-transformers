import torch
import torch.nn as nn
import torch.optim as optim
from multi_head_attention import model

# --- 1. Eğitim Hiperparametreleri ve Hazırlık ---
EPOCHS = 10
LEARNING_RATE = 1e-4
BATCH_SIZE = 4

# Modeli oluşturduğunuzu varsayıyoruz (önceki koddan gelen model)
# model = EncoderOnlyClassifier(vocab_size=10000, num_classes=2)

# Cihaz seçimi (GPU varsa GPU, yoksa CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Kayıp Fonksiyonu: Sınıflandırma için CrossEntropyLoss
criterion = nn.CrossEntropyLoss()

# Optimize edici: Modern NLP modellerinde genelde Adam veya AdamW kullanılır
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# --- 2. Örnek (Dummy) Veri Seti ---
# Gerçek bir senaryoda buraya PyTorch DataLoader ile kendi veri setinizi bağlamalısınız.
# Burada modelin çalışıp çalışmadığını test etmek için rastgele tensorlar oluşturuyoruz.
# src_data boyutları: [Örnek_Sayısı, Dizi_Uzunluğu] -> Örn: 16 örnek, 10 kelimelik cümleler
dummy_src_data = torch.randint(1, 10000, (16, 10)).to(device) 
# Etiketler (Labels): 0 veya 1 (Örn: Olumsuz, Olumlu)
dummy_labels = torch.randint(0, 2, (16,)).to(device)

# --- 3. Eğitim Döngüsü (Training Loop) ---
print(f"Eğitim başlıyor... Cihaz: {device}")

for epoch in range(EPOCHS):
    model.train() # Modeli eğitim moduna al (Dropout vb. katmanları aktifleştirir)
    total_loss = 0
    correct_predictions = 0
    
    # Mini-batch eğitimi (Basitlik için veriyi BATCH_SIZE'a bölerek manuel dönüyoruz)
    for i in range(0, len(dummy_src_data), BATCH_SIZE):
        batch_src = dummy_src_data[i:i+BATCH_SIZE]
        batch_labels = dummy_labels[i:i+BATCH_SIZE]
        
        # 1. Gradiyentleri sıfırla
        optimizer.zero_grad()
        
        # 2. İleri Geçiş (Forward Pass)
        # Sınıflandırıcı modelimiz logits ve attention_maps dönüyordu
        logits, _ = model(batch_src) 
        
        # 3. Kaybı (Loss) Hesapla
        loss = criterion(logits, batch_labels)
        total_loss += loss.item()
        
        # Doğru tahminleri say (Accuracy hesabı için)
        predictions = torch.argmax(logits, dim=1)
        correct_predictions += (predictions == batch_labels).sum().item()
        
        # 4. Geriye Yayılım (Backward Pass)
        loss.backward()
        
        # 5. Ağırlıkları Güncelle
        optimizer.step()
    
    # Epoch sonu istatistikleri
    avg_loss = total_loss / (len(dummy_src_data) / BATCH_SIZE)
    accuracy = correct_predictions / len(dummy_src_data)
    print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {avg_loss:.4f} - Accuracy: %{accuracy*100:.2f}")

print("Eğitim Tamamlandı!")
# Eğitim bittikten sonra ağırlıkları diske kaydet
torch.save(model.state_dict(), 'transformer_model.pth')
print("Model ağırlıkları kaydedildi!")