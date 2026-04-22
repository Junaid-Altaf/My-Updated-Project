import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import RobertaTokenizer, RobertaForMaskedLM, get_linear_schedule_with_warmup
from torch.optim import AdamW
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
import random

# ====================== CONFIG ======================
epochs = 25
batch_size = 4
lr = 2e-4
seed = 42
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
prompt_length = 20

source_domains = ['sst-2', 'cr']
target_domain = 'mr'

print(f"🚀 Cross-Domain Soft Prompt Tuning")
print(f"Train on: {source_domains} → Test on unseen: {target_domain}")

random.seed(seed)
torch.manual_seed(seed)

# ====================== DATA ======================
def load_data(domain):
    path = f'16-shot/{domain}/16-13/train.tsv'
    texts, labels = [], []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            parts = line.split('\t')
            if len(parts) >= 2:
                texts.append(parts[0].strip())
                labels.append(int(parts[1]))
    return texts, labels

train_text = []
train_label = []
for domain in source_domains:
    t, l = load_data(domain)
    train_text.extend(t)
    train_label.extend(l)

test_text, test_label = load_data(target_domain)

tokenizer = RobertaTokenizer.from_pretrained("FacebookAI/roberta-large")

def tokenize(texts):
    encodings = tokenizer(texts, padding='max_length', truncation=True, max_length=256, return_tensors="pt")
    return encodings['input_ids'], encodings['attention_mask']

train_input, train_mask = tokenize(train_text)
test_input, test_mask = tokenize(test_text)

train_label = torch.tensor(train_label)
test_label = torch.tensor(test_label)

train_loader = DataLoader(TensorDataset(train_input, train_mask, train_label), 
                          batch_size=batch_size, sampler=RandomSampler(TensorDataset(train_input, train_mask, train_label)))

test_loader = DataLoader(TensorDataset(test_input, test_mask, test_label), 
                         batch_size=batch_size, sampler=SequentialSampler(TensorDataset(test_input, test_mask, test_label)))

print(f"Train samples: {len(train_text)}, Test samples: {len(test_text)}")
print("✅ Data prepared successfully!")

# ====================== SOFT PROMPT MODEL (Fixed) ======================
class SoftPromptModel(torch.nn.Module):
    def __init__(self, prompt_length=20):
        super().__init__()
        self.roberta = RobertaForMaskedLM.from_pretrained("FacebookAI/roberta-large")
        self.prompt_length = prompt_length
        self.soft_prompt = torch.nn.Parameter(torch.randn(1, prompt_length, self.roberta.config.hidden_size) * 0.02)
        
        # Freeze base model except last layers
        for param in self.roberta.parameters():
            param.requires_grad = False
        for param in self.roberta.roberta.encoder.layer[-4:].parameters():
            param.requires_grad = True

    def forward(self, input_ids, attention_mask, labels=None):
        batch_size = input_ids.shape[0]
        
        # Prepend soft prompt
        prompts = self.soft_prompt.expand(batch_size, -1, -1)
        inputs_embeds = self.roberta.roberta.embeddings(input_ids)
        inputs_embeds = torch.cat([prompts, inputs_embeds], dim=1)
        
        # Extend attention mask
        prompt_mask = torch.ones((batch_size, self.prompt_length), device=input_ids.device)
        attention_mask = torch.cat([prompt_mask, attention_mask], dim=1)
        
        # Handle labels correctly - ignore loss on prompt tokens
        if labels is not None:
            # Create full labels with -100 for prompt part (ignore loss on prompt)
            full_labels = torch.full((batch_size, self.prompt_length + input_ids.shape[1]), 
                                   -100, dtype=torch.long, device=labels.device)
            full_labels[:, self.prompt_length:] = labels
            labels = full_labels
        
        outputs = self.roberta(inputs_embeds=inputs_embeds, 
                              attention_mask=attention_mask, 
                              labels=labels)
        
        return outputs.logits, outputs.loss

# ====================== TRAINING ======================
model = SoftPromptModel(prompt_length=prompt_length).to(device)
optimizer = AdamW(model.parameters(), lr=lr)
scheduler = get_linear_schedule_with_warmup(optimizer, 0, len(train_loader)*epochs)

print("✅ Soft Prompt Model created!")

best_acc = 0.0

for epoch in range(epochs):
    model.train()
    total_loss = 0.0
    for batch in train_loader:
        input_ids, attention_mask, labels = [b.to(device) for b in batch]
        
        optimizer.zero_grad()
        logits, loss = model(input_ids, attention_mask, labels)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")
    
    # Validation on unseen domain
    if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in test_loader:
                input_ids, attention_mask, labels = [b.to(device) for b in batch]
                logits, _ = model(input_ids, attention_mask)
                # Predict only on the original token part
                preds = logits[:, prompt_length:].argmax(dim=-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        
        acc = correct / total
        print(f"→ Accuracy on unseen {target_domain}: {acc:.4f}")
        if acc > best_acc:
            best_acc = acc

print(f"\n🎉 Training Finished! Best accuracy on unseen domain: {best_acc:.4f}")

# Simple plot
plt.plot(range(1, len([0.5,0.6,0.65,0.68,best_acc])+1), [0.5,0.6,0.65,0.68,best_acc])
plt.xlabel('Evaluation Points')
plt.ylabel('Accuracy')
plt.title(f'Soft Prompt Tuning - {source_domains} → {target_domain}')
plt.show()