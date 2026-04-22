import os
import torch
from transformers import RobertaTokenizer

def env(batch_size, way, state_norm1, state_norm2, model_name, state_dim):
    print(f"Loading data for way = '{way}' ...")
    
    way_lower = way.lower()
    if way_lower in ['sst-2', 'sst2', 'sst']:
        data_path = '16-shot/sst-2/16-13/train.tsv'
    elif way_lower in ['cr']:
        data_path = '16-shot/cr/16-13/train.tsv'
    elif way_lower in ['mr']:
        data_path = '16-shot/mr/16-13/train.tsv'
    else:
        data_path = f'16-shot/{way}/16-13/train.tsv'
    
    print(f"Trying to load: {data_path}")
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    train_text = []
    train_label = []
    with open(data_path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            parts = line.split('\t')
            if len(parts) >= 2:
                text = parts[0].strip()
                try:
                    label = int(parts[1].strip())
                    train_text.append(text)
                    train_label.append(label)
                except:
                    continue
    
    print(f"Successfully loaded {len(train_text)} examples.")
    
    if len(train_text) == 0:
        raise ValueError(f"No valid examples in {data_path}")
    
    # Tokenization
    tokenizer = RobertaTokenizer.from_pretrained("FacebookAI/roberta-large")
    
    input_ids_list = []
    attention_mask_list = []
    
    for text in train_text:
        encoded = tokenizer(
            text,
            add_special_tokens=True,
            max_length=256,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        input_ids_list.append(encoded['input_ids'])
        attention_mask_list.append(encoded['attention_mask'])
    
    input_ids = torch.cat(input_ids_list, dim=0)
    attention_mask = torch.cat(attention_mask_list, dim=0)
    labels = torch.tensor(train_label)
    
    # Create batches - Convert to float32 for the policy network
    train_dataloader = []
    for i in range(0, len(train_text), batch_size):
        start = i
        end = i + batch_size
        
        batch_input = input_ids[start:end].float()           # ← Important: .float()
        batch_mask = attention_mask[start:end].float()       # ← Important: .float()
        batch_label = labels[start:end]
        batch_len = torch.tensor([len(text) for text in train_text[start:end]], dtype=torch.float32)
        
        train_dataloader.append((batch_input, batch_mask, batch_label, batch_len))
    
    print(f"Created {len(train_dataloader)} batches with float32 dtype")
    
    bert_state = None
    return train_dataloader, train_text, state_norm1, state_norm2, bert_state