import matplotlib.pyplot as plt
import seaborn as sns
import torch
from multi_head_attention import EncoderOnlyClassifier, VOCAB_SIZE, NUM_CLASSES

model = EncoderOnlyClassifier(vocab_size=VOCAB_SIZE, num_classes=NUM_CLASSES)

# Eğitilmiş ağırlıkları geri yükle
model.load_state_dict(torch.load('transformer_model.pth', map_location=torch.device('cpu')))
model.eval() # Çıkarım moduna al
print("Eğitilmiş model yüklendi!")

def visualize_attention(model, sentence_tokens, words):
    model.eval()
    with torch.no_grad():
        # 1. Modeli Kullan (Inference)
        logits, attention_maps = model(sentence_tokens)
        
        # Sınıflandırma sonucunu al (Opsiyonel - Modelin tahminini görmek için)
        predicted_class = torch.argmax(logits, dim=1).item()
        print(f"Modelin Tahmin Ettiği Sınıf: {predicted_class} (Ham Çıktılar: {logits.numpy()})")
        
        # 2. Dikkat Ağırlıklarını Çıkar
        # 1. Encoder katmanından (index 0), ilk cümlenin (batch=0), 1. Head'ini (head=0) alıyoruz.
        attn_matrix = attention_maps[0][0, 0, :, :].cpu().numpy()
        
    # 3. Isı Haritası (Heatmap) ile Görselleştir
    plt.figure(figsize=(8, 6))
    sns.heatmap(attn_matrix, xticklabels=words, yticklabels=words, cmap="viridis", annot=True, fmt=".2f")
    plt.title("Katman 1 - Head 1: Attention Weights (Dikkat Ağırlıkları)")
    plt.xlabel("Key (Dikkat Edilen)")
    plt.ylabel("Query (Dikkat Eden)")
    plt.show()

# --- Test Verisi Hazırlama ve Çalıştırma ---
words = ["Ödevlerin", "hiçbirini", "yalnız", "yapmadım"]
# Kelimelerin sözlükteki varsayımsal indeks numaraları
sample_input = torch.tensor([[15, 203, 45, 897]]) 

visualize_attention(model, sample_input, words)
