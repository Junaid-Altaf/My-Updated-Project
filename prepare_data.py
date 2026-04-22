import os
import random
from datasets import load_dataset

random.seed(42)

# Create all required folders
os.makedirs('16-shot/sst-2/16-13', exist_ok=True)
os.makedirs('16-shot/cr/16-13', exist_ok=True)
os.makedirs('16-shot/mr/16-13', exist_ok=True)

def create_16_shot(folder_name, hf_name, config=None, text_key="sentence", label_key="label"):
    print(f"Creating data for {folder_name}...")
    
    if config:
        dataset = load_dataset(hf_name, config, split="train")
    else:
        dataset = load_dataset(hf_name, split="train")
    
    # Take 8 examples from each class (total 16)
    samples = []
    for label in set(ex[label_key] for ex in dataset):
        group = [ex for ex in dataset if ex[label_key] == label]
        selected = random.sample(group, min(8, len(group)))
        samples.extend(selected)
    
    random.shuffle(samples)
    samples = samples[:16]
    
    # Write in simple tsv format: text\tlabel
    lines = []
    for ex in samples:
        text = str(ex[text_key]).strip().replace('\t', ' ').replace('\n', ' ')
        label = int(ex[label_key])
        lines.append(f"{text}\t{label}")
    
    path = f'16-shot/{folder_name}/16-13/train.tsv'
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    
    print(f"✅ Created {path} with 16 examples")

# Create data for all three domains
create_16_shot('sst-2', 'glue', 'sst2')
create_16_shot('cr', 'SetFit/SentEval-CR', text_key='text', label_key='label')
create_16_shot('mr', 'rotten_tomatoes', text_key='text', label_key='label')

print("\n🎉 All 16-shot data files created successfully!")