#!/usr/bin/env python3
import os
import json
import random
from extract import extract_folder

TEST_FRAC = 0.1
TRAIN_FRAC = 0.9
NUM_SPLITS = 1

def save_split (root, prefix, data):
    os.makedirs(root, exist_ok=True)
    output_path = os.path.join(root, f'{prefix}_labels.jsonl')
    with open(output_path, 'w') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')

def save (path, train_data, val_data):
    os.makedirs(path, exist_ok=True)
    save_split(path, 'train', train_data)
    save_split(path, 'val', val_data)

def split_audios():
    os.makedirs('data/train_audio)', exist_ok=True)
    os.makedirs('data/val_audio)', exist_ok=True)
def main ():
    # Read JSONL file
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data = []
    with open(os.path.join(current_dir, 'data/utterance_metadata.jsonl'), 'r') as f:
        for line in f:
            data.append(json.loads(line))
    
    # Save all data
    save_split('data', 'all', data)
    
    # Sample 10% for validation
    random.seed(2024)
    val_size = int(len(data) * TEST_FRAC)
    print(f"Validation set size: {val_size}")
    val_indices = set(random.sample(range(len(data)), val_size))
    test_data = [{"utterance_id": data[j]["utterance_id"], "orthographic_text": data[j]["orthographic_text"]} for j in val_indices]
    save_split('data', 'validation', test_data)
    
    # Perform random split into training and validation sets
    for i, seed in enumerate(range(42, 42+NUM_SPLITS)):
        print("="*20, f"Split {i}")
        random.seed(seed)
        train_size = int(len(data) * TRAIN_FRAC)
        train_indices = set(random.sample(range(len(data)), train_size))
        train_data = [data[j] for j in train_indices]
        val_data = [{"utterance_id": data[j]["utterance_id"], "orthographic_text": data[j]["orthographic_text"]} for j in range(len(data)) if j not in train_indices]
        save(f'data/split{i}', train_data, val_data)
        print(f"Training set size: {len(train_data)}")
        print(f"Validation set size: {len(val_data)}")
        extract_folder(f'data/audio', f'data/split{i}/train_features.pkl')
        extract_folder(f'data/audio', f'data/split{i}/val_features.pkl')        

if __name__ == '__main__':
    main()

