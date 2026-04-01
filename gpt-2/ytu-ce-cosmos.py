from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

# Türkçe için özel eğitilmiş GPT-2 modelini ve tokenizer'ını yüklüyoruz
model_name = "ytu-ce-cosmos/turkish-gpt2"
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

def generate_text(prompt, max_length=60, temperature=0.7, top_p=0.9):
    inputs = tokenizer.encode(prompt, return_tensors='pt')
    
    outputs = model.generate(
        inputs,
        max_length=max_length,
        temperature=temperature,
        top_p=top_p,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
        no_repeat_ngram_size=2
    )
    
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# --- DENEYLER (Türkçe Promptlar) ---
prompt_1 = "Bütün hayatının sadece bir televizyon şovu olduğunu aniden fark etti ve"
prompt_2 = "Zombi kıyametinin ilk haftasında hayatta kalmak için yapmanız gerekenler:"

print("--- Üretim 1: Düşük Sıcaklık (Deterministik) ---")
print(generate_text(prompt_1, temperature=0.1, top_p=1.0))

print("\n--- Üretim 2: Yüksek Sıcaklık (Çok Yaratıcı/Riskli) ---")
print(generate_text(prompt_1, temperature=1.5, top_p=0.9))

print("\n--- Üretim 3: Düşük Top-p (Odaklı Kelime Havuzu) ---")
print(generate_text(prompt_2, temperature=0.8, top_p=0.3))

print("\n--- Üretim 4: Yüksek Top-p (Geniş Kelime Havuzu) ---")
print(generate_text(prompt_2, temperature=0.8, top_p=0.95))

print("\n--- Üretim 5: Dengeli (Standart Ayarlar) ---")
print(generate_text(prompt_1, temperature=0.7, top_p=0.9))

print("\n" + "="*50)
print("🧠 ÖDEV 2: PROMPT ENGINEERING (İSTEM MÜHENDİSLİĞİ)")
print("="*50)

# 1. Zero-shot (Sıfır Örnek)
prompt_zero = """Oyun: "MatchItUp, fizik tabanlı eşyaları bırakıp birleştirdiğiniz bir oyundur."
Tür:"""

# 2. One-shot (Tek Örnek)
prompt_one = """Oyun: "Project Zomboid zorlu bir rol yapma oyunudur."
Tür: Hayatta Kalma

Oyun: "MatchItUp, fizik tabanlı eşyaları bırakıp birleştirdiğiniz bir oyundur."
Tür:"""

# 3. Few-shot (Birkaç Örnek)
prompt_few = """Oyun: "The Wild Eight, hayatta kalmaya çalıştığınız bir oyundur."
Tür: Hayatta Kalma

Oyun: "Counter-Strike 2 rekabetçi bir nişancı oyunudur."
Tür: FPS

Oyun: "MatchItUp, fizik tabanlı eşyaları bırakıp birleştirdiğiniz bir oyundur."
Tür:"""

# Formatı net görmesi için temperature'ı çok düşük tutuyoruz (0.1)
print("\n--- 1. Zero-shot ---")
print(generate_text(prompt_zero, max_length=40, temperature=0.1, top_p=1.0))

print("\n--- 2. One-shot ---")
print(generate_text(prompt_one, max_length=60, temperature=0.1, top_p=1.0))

print("\n--- 3. Few-shot ---")
print(generate_text(prompt_few, max_length=90, temperature=0.1, top_p=1.0))