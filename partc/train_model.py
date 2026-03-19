# YOUR TOKENIZER AND MODEL from PART A AND PART B RESPECTIVELY
# If you wish to change their code, please do so in their respective files under parta/ and partb/ directories.
from partb.bpe_tokenizer import BPETokenizer
from parta.model import LanguageModel,collate_fn
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import os
import argparse

# You can structure your code as you see fit as long as the CLI works as specified.
# Finally, treat this as your FINAL MODEL TRAINING SCRIPT. Do not perform hyperparameter tuning here.
# You can create separate scripts for hyperparameter tuning if needed.
class TextDataset(Dataset):
    def __init__(self, file_path, tokenizer, max_seq_len=128):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        
        # Read the file line-by-line (sentence by sentence)
        with open(file_path, 'r', encoding='utf-8') as f:
            # Strip whitespace and ignore completely empty lines
            self.lines = [line.strip() for line in f if line.strip()]
            
        print(f"Loaded {len(self.lines)} sentences from {file_path}")

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, idx):
        line = self.lines[idx]
        
        # Encoding the sentence. 
        # Setting sos_and_eos=True is great here so it learns sentence boundaries.
        token_ids = self.tokenizer.encode(line, sos_and_eos=True)
        
        # Truncate if the sentence is insanely long to save memory
        # We keep max_seq_len + 1 to account for the input/target shift
        if len(token_ids) > self.max_seq_len + 1:
            token_ids = token_ids[:self.max_seq_len + 1]
            
        # Inputs: All tokens except the last one
        input_ids = torch.tensor(token_ids[:-1], dtype=torch.long)
        # Targets: All tokens except the first one
        target_ids = torch.tensor(token_ids[1:], dtype=torch.long)
        
        # Attention mask (1s for real tokens)
        attention_mask = torch.ones_like(input_ids)
        
        return {"input_ids": input_ids, "attention_mask": attention_mask, "targets": target_ids}

def custom_collate_fn(batch):
    PAD_ID=0#assuming pad id =0
    #using the dictionary structure of batch
    input_ids = [item["input_ids"] for item in batch]
    attention_masks = [item["attention_mask"] for item in batch]
    targets = [item["targets"] for item in batch]
    padded_input_ids = pad_sequence(input_ids, batch_first=True, padding_value=PAD_ID)
    padded_attention_masks = pad_sequence(attention_masks, batch_first=True, padding_value=0)
    # 1 for non padding and 0 for padding in attention mask
    
    # configure CrossEntropyLoss with `ignore_index=PAD_ID` so it doesn't penalize the model for failing to predict padding tokens!
   
    padded_targets = pad_sequence(targets, batch_first=True, padding_value=PAD_ID)
        
    return {"input_ids": padded_input_ids, "attention_mask": padded_attention_masks, "targets": padded_targets}
    
    
def main(args):
    train_set= args.train_path
    #first load tokenizer
    tokenizer=BPETokenizer()
    tokenizer.load(args.tokenizer_path)
    config={"d_model": 128,  # Integer
          "n_heads": 4,    # Integer
          "d_head": 32,    # Integer d_model / n_heads
          "n_layers": 8,   # Integer
          "vocab_size": tokenizer.vocab_size,    # Integer
          "mode": "standard",    # Either "standard" or "tanh-clipped",
          "tau": 1.5  }  # Float: the scaling factor in tanh-clipped mode.}
    print("initializing model")
    model=LanguageModel(config)
    # with open(train_set, 'r', encoding='utf-8') as f:
    #         # Strip whitespace and ignore completely empty lines
    #         text = [line.strip() for line in f if line.strip()]
        
    # print(text[:20])
    max_seq_length = 128
    batch_size = 16
    epochs = 5
    learning_rate = 3e-4

    print("Preparing Training Data...")
    train_dataset = TextDataset(args.train_path, tokenizer, max_seq_len=max_seq_length)
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        collate_fn=custom_collate_fn
    )

    
    # train_corpus=TextDataset(args.train_path,tokenizer,seq_len= max_seq_length)
    #load data
   


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train a model on the given dataset.')
    parser.add_argument('--train_path', type=str, required=True, help='Path to the train dataset')
    parser.add_argument('--valid_path', type=str, required=True, help='Path to the valid dataset')
    parser.add_argument('--tokenizer_path', type=str, required=True, help='Path to the tokenizer')
    parser.add_argument('--output_model_path', type=str, default='checkpoints', help='Directory to save checkpoints')

    args = parser.parse_args()
#     args = parser.parse_args(args=[
#     '--train_path', '/kaggle/working/COL772-HindiLLM-mt1230101/data/train.txt',
#     '--valid_path', '/kaggle/working/COL772-HindiLLM-mt1230101/data/valid.txt',
#     '--tokenizer_path', '/kaggle/working/COL772-HindiLLM-mt1230101/partb/final_tokenizer.json',
#     '--output_model_path', '/kaggle/working/checkpoints'
# ])
    main(args)
