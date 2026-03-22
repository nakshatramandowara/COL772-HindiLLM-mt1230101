train_path="C:\\Users\\lenovo\\COL772-HindiLLM-mt1230101\\data\\train.txt"
validation_path="C:\\Users\\lenovo\\COL772-HindiLLM-mt1230101\\data\\valid.txt"

train_data = []
val_data = []
with open(train_path, "r", encoding="utf-8") as f:
    for line in f:
        train_data.append(line.strip())
with open(validation_path, "r", encoding="utf-8") as f:
    for line in f:
        val_data.append(line.strip())

train_data.sort(key=lambda x: len(x))
val_data.sort(key=lambda x: len(x))
#i need stats for length of sentences in train and validation data
train_lengths = [len(sentence) for sentence in train_data]
val_lengths = [len(sentence) for sentence in val_data]
print(f"Train data: {len(train_data)} sentences")
print(f"Validation data: {len(val_data)} sentences")
print(f"Train data: min length={min(train_lengths)}, max length={max(train_lengths)}, avg length={sum(train_lengths)/len(train_lengths):.2f}")
print(f"Validation data: min length={min(val_lengths)}, max length={max(val_lengths)}, avg length={sum(val_lengths)/len(val_lengths):.2f}")
#more stats
import matplotlib.pyplot as plt
plt.hist(train_lengths, bins=25, alpha=0.5, label="Train")
plt.hist(val_lengths, bins=25, alpha=0.5, label="Validation")
plt.xlabel("Length")
plt.ylabel("Frequency")
plt.title("Distribution of Sentence Lengths")
plt.legend()
plt.show()

#now i need lengths of tokenized sentences using the tokenizer from partc/train_model.py
from partc.train_model import BPETokenizer
tokenizer = BPETokenizer()
tokenizer.load("C:\\Users\\lenovo\\COL772-HindiLLM-mt1230101\\outputs\\tokenizers\\tokenizer_5000")

#show progress bar for tokenization
from tqdm import tqdm
train_tokenized_lengths = []
for sentence in tqdm(train_data, desc="Tokenizing train data"):
    train_tokenized_lengths.append(len(tokenizer.encode(sentence)))

val_tokenized_lengths = []
for sentence in tqdm(val_data, desc="Tokenizing validation data"):
    val_tokenized_lengths.append(len(tokenizer.encode(sentence)))

print(f"Train data (tokenized): min length={min(train_tokenized_lengths)}, max length={max(train_tokenized_lengths)}, avg length={sum(train_tokenized_lengths)/len(train_tokenized_lengths):.2f}")
print(f"Validation data (tokenized): min length={min(val_tokenized_lengths)}, max length={max(val_tokenized_lengths)}, avg length={sum(val_tokenized_lengths)/len(val_tokenized_lengths):.2f}")
#plot tokenized lengths
plt.hist(train_tokenized_lengths, bins=25, alpha=0.5, label="Train (tokenized)")
plt.hist(val_tokenized_lengths, bins=25, alpha=0.5, label="Validation (tokenized)")
plt.xlabel("Tokenized Length")
plt.ylabel("Frequency")
plt.title("Distribution of Tokenized Sentence Lengths")
plt.legend()
plt.show()