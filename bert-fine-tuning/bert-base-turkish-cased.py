import torch
from datasets import load_dataset
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score
import numpy as np

# Türkçe Sentiment Dataset Bulma
print("1. Veri seti yükleniyor...")
dataset = load_dataset("winvoker/turkish-sentiment-analysis-dataset")

# Veri setindeki metin tabanlı etiketleri (string) otomatik olarak sayılara (integer) çevirir.
dataset = dataset.class_encode_column("label")

# Veri setinde kaç farklı sınıf olduğunu (örneğin 2 mi 3 mü?) otomatik algıla
num_classes = dataset['train'].features['label'].num_classes
print(f"Tespit edilen sınıf sayısı: {num_classes}")
# -----------------------------------

# dbmdz/bert-base-turkish-cased Modelini Fine-tune Etme
print("2. Model ve Tokenizer indiriliyor...")
model_name = "dbmdz/bert-base-turkish-cased"

# Tokenizer ve Modeli yükle (Sınıf sayısını dinamik olarak veriyoruz)
tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertForSequenceClassification.from_pretrained(model_name, num_labels=num_classes)

# Tokenizasyon fonksiyonu
def tokenize_function(examples):
    return tokenizer(examples['text'], padding='max_length', truncation=True, max_length=128)

print("Veriler tokenize ediliyor (Bu işlem biraz sürebilir)...")
tokenized_dataset = dataset.map(tokenize_function, batched=True)

# GÖREV 3 için Test Accuracy hesaplayacak özel fonksiyon
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    return {"accuracy": acc}

# Eğitim Argümanları
training_args = TrainingArguments(
    output_dir='./bert_turkce_sentiment',
    num_train_epochs=3,
    per_device_train_batch_size=16, 
    per_device_eval_batch_size=32,
    warmup_steps=500,
    weight_decay=0.01,
    logging_dir='./logs',
    learning_rate=2e-5,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True
)

# Trainer sınıfını başlat
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset['train'].select(range(5000)),
    eval_dataset=tokenized_dataset['test'],
    compute_metrics=compute_metrics
)

print("3. İnce Ayar (Fine-Tuning) başlıyor...")
trainer.train()

print("4. Test verisi üzerinde nihai değerlendirme yapılıyor...")
test_results = trainer.evaluate()

print("\n" + "="*40)
print("🎯 ÖDEV SONUÇ RAPORU")
print("="*40)
print(f"Kullanılan Model : {model_name}")
print(f"Test Accuracy    : % {test_results['eval_accuracy'] * 100:.2f}")
print("="*40)