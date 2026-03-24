import os
import json    
from random import random
import re
from collections import Counter

    
class BPETokenizer:
    def __init__(self, vocab_size=None, special_tokens=None):
        self.vocab_size = vocab_size
        if special_tokens is None:
            special_tokens = [ "<PAD>","<UNK>", "<SOS>", "<EOS>"]
        self.special_tokens = special_tokens

        # matches hindi text, whitespace-prefixed words, and everything else
        # self.pat = re.compile(r'\s*\w+|\s*[^\w\s]+')
        self.pat = re.compile(r'\s*[^\s]+')

    def get_stats(self, chunks):
        counts = Counter()
        for chunk in chunks:
            # zip creates the (char_i, char_i+1) pairs instantly
            counts.update(zip(chunk[:-1], chunk[1:]))
        return dict(counts)

    def train(self, corpus):
        if isinstance(corpus, list):
            corpus = " ".join(corpus)

        chunks = self.pat.findall(corpus)
        unique_chars = list(set(" ".join(chunks)))

        self.decoding = self.special_tokens + unique_chars
        self.initial_vocab_size = len(self.decoding)
        curr_vocab_size = self.initial_vocab_size

        self.encoding = {char: i for i, char in enumerate(self.decoding)}
        self.unk_id = self.encoding["<UNK>"]
        self.pad_id = self.encoding["<PAD>"]
        self.sos_id = self.encoding["<SOS>"]
        self.eos_id = self.encoding["<EOS>"]
        self.merges = []

        int_chunks = [[self.encoding[char] for char in chunk] for chunk in chunks]
        self.pair_counts = self.get_stats(int_chunks)

        while(curr_vocab_size < self.vocab_size):
            if not self.pair_counts:
                break
            max_freq_pair = max(self.pair_counts, key=self.pair_counts.get)
            if self.pair_counts[max_freq_pair] <= 0:
                break
            self.encoding[max_freq_pair] = curr_vocab_size
            self.decoding.append(self.decoding[max_freq_pair[0]] + self.decoding[max_freq_pair[1]])
            self.merges.append(max_freq_pair)
            int_chunks = [self.merge(max_freq_pair, chunk, update=True) for chunk in int_chunks]
            curr_vocab_size += 1

        self.merge_ranks = {pair: i for i, pair in enumerate(self.merges)}

    def merge(self, pair, int_corpus, update=True):
        new_corpus = []
        new_id = self.encoding[pair]
        p0, p1 = pair  # Unpack once here to avoid tuple creation in the loop
        n = len(int_corpus)
        i = 0

        # FAST PATH: Used during encode()
        if not update:
            while i < n:
                # Compare integers directly, no tuple creation
                if i < n - 1 and int_corpus[i] == p0 and int_corpus[i + 1] == p1:
                    new_corpus.append(new_id)
                    i += 2
                else:
                    new_corpus.append(int_corpus[i])
                    i += 1
            return new_corpus

        # SLOW PATH: Used during train()
        self.pair_counts[pair] = 0
        while i < n:
            if i < n - 1 and int_corpus[i] == p0 and int_corpus[i + 1] == p1:
                if len(new_corpus) > 0:
                    # Use local variables to reduce dictionary lookup overhead
                    prev_token = new_corpus[-1]
                    self.pair_counts[(prev_token, new_id)] = self.pair_counts.get((prev_token, new_id), 0) + 1
                    self.pair_counts[(prev_token, p0)] = self.pair_counts.get((prev_token, p0), 0) - 1
                
                if i + 2 < n:
                    next_token = int_corpus[i + 2]
                    self.pair_counts[(new_id, next_token)] = self.pair_counts.get((new_id, next_token), 0) + 1
                    self.pair_counts[(p1, next_token)] = self.pair_counts.get((p1, next_token), 0) - 1
                
                new_corpus.append(new_id)
                i += 2
            else:
                new_corpus.append(int_corpus[i])
                i += 1
                
        return new_corpus

    def encode(self, text, sos_and_eos=False, fill_to_length=None, dropout=0):
        chunks = self.pat.findall(text)
        ans = []

        for chunk in chunks:
            chunk_ids = [self.encoding.get(char, self.unk_id) for char in chunk]
            while len(chunk_ids) >= 2:
                pairs = zip(chunk_ids[:-1], chunk_ids[1:])
                
                if dropout == 0:
                    # Find the minimum rank instantly without building a dictionary
                    # float('inf') ensures pairs not in merge_ranks are ignored
                    pair = min(pairs, key=lambda p: self.merge_ranks.get(p, float('inf')))
                    
                    if pair not in self.merge_ranks:
                        break # No valid merges left
                else:
                    # Keep your dropout logic, but still avoid the dictionary
                    valid_pairs = [p for p in pairs if p in self.merge_ranks and random() > dropout]
                    if not valid_pairs:
                        break
                    pair = min(valid_pairs, key=lambda p: self.merge_ranks[p])
                
                chunk_ids = self.merge(pair, chunk_ids, update=False)
            ans.extend(chunk_ids)

        if(sos_and_eos):
            ans = [self.sos_id] + ans + [self.eos_id]
        if fill_to_length is not None:
            ans += [self.pad_id] * max(0, fill_to_length - len(ans))
        return ans

    def decode(self, token_ids):
        decoded_text = []
        for id in token_ids:
            decoded_text.append(self.decoding[id])
        return "".join(decoded_text)

    def save(self, filepath):
        os.makedirs(filepath, exist_ok=True)  # create dir if doesn't exist
        filepath = os.path.join(filepath, "tokenizer.json")
        data = {
            "vocab_size": self.vocab_size,
            "initial_vocab_size": self.initial_vocab_size,
            "special_tokens": self.special_tokens,
            "decoding": self.decoding,
            "merges": self.merges,
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=4)

    def load(self, filepath):
        if(os.path.isdir(filepath)):
            filepath = os.path.join(filepath, "tokenizer.json")
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.vocab_size = data["vocab_size"]
        self.initial_vocab_size = data["initial_vocab_size"]
        self.special_tokens = data["special_tokens"]
        self.decoding = data["decoding"]

        self.merges = [tuple(m) for m in data["merges"]]
        self.merge_ranks = {pair: i for i, pair in enumerate(self.merges)}

        self.encoding = {}
        for i in range(self.initial_vocab_size):
            self.encoding[self.decoding[i]] = i

        curr_vocab_size = self.initial_vocab_size
        for pair in self.merges:
            self.encoding[pair] = curr_vocab_size
            curr_vocab_size += 1

        self.unk_id = self.encoding.get("<UNK>")
        self.pad_id = self.encoding.get("<PAD>")
        self.sos_id = self.encoding.get("<SOS>")
        self.eos_id = self.encoding.get("<EOS>")

    def get_vocab_size(self):
        return self.vocab_size

    def get_unk_id(self):
        if self.unk_id is None:
            raise ValueError("Tokenizer not trained or loaded yet.")
        return self.unk_id
    def get_pad_id(self):
        if self.pad_id is None:
            raise ValueError("Tokenizer not trained or loaded yet.")
        return self.pad_id
