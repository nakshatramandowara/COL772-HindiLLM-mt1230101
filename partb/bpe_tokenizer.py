import os
import json    
import re

class BPETokenizer:
    def __init__(self, vocab_size=None, special_tokens=None):
     
        self.vocab_size=vocab_size
   
        if special_tokens is None:
            special_tokens = ["<UNK>", "<PAD>", "<SOS>", "<EOS>"]
        self.special_tokens = special_tokens
    
    def train(self, corpus):
        
        if isinstance(corpus, list):
            corpus = "".join(corpus) # i may be adding space which is unnecessary but not sure if to add or not
        # corpus = re.sub(r'[\u200b\ufeff]', '', corpus)
        corpus=list(corpus)
        
        self.decoding=self.special_tokens + list(set(corpus)) #number to unique char map
        self.initial_vocab_size=len(self.decoding)
        curr_vocab_size=self.initial_vocab_size
        
        self.encoding={char:i for i,char in enumerate(self.decoding)}#char to number map
        self.unk_id = self.encoding["<UNK>"]
        self.pad_id = self.encoding["<PAD>"]
        self.sos_id = self.encoding["<SOS>"]
        self.eos_id = self.encoding["<EOS>"]
        self.merges=[] #list of pairs merged in order
 
        int_corpus=[self.encoding[char] for char in corpus]
        self.pair_counts={}
        for i in range(len(int_corpus)-1):
            pair = (int_corpus[i],int_corpus[i+1])
            self.pair_counts[pair]=self.pair_counts.get(pair, 0) + 1

        while(curr_vocab_size< self.vocab_size):
            max_freq_pair=max(self.pair_counts, key=self.pair_counts.get)
            if self.pair_counts[max_freq_pair]<=0:
                break
            self.encoding[max_freq_pair]=curr_vocab_size
            self.decoding.append(str(self.decoding[max_freq_pair[0]] + self.decoding[max_freq_pair[1]]))
            self.merges.append(max_freq_pair)
            int_corpus=self.merge(max_freq_pair,int_corpus,update=True)

            curr_vocab_size+=1
        self.merge_ranks={pair:i for i,pair in enumerate(self.merges)}
        return


      
    def merge(self,pair, int_corpus,update=True):
        new_corpus=[]
        if update:
            self.pair_counts[pair]=0
        i=0
        new_id= self.encoding[pair]
        while(i<len(int_corpus)):
            if i<len(int_corpus)-1 and (int_corpus[i],int_corpus[i+1])==pair:
                if update:
                    if(len(new_corpus)>0):
                        self.pair_counts[(new_corpus[-1],new_id)]= self.pair_counts.get((new_corpus[-1],new_id), 0) + 1
                        self.pair_counts[(new_corpus[-1],int_corpus[i])]= self.pair_counts.get((new_corpus[-1],int_corpus[i]), 0) - 1
                    if(i+2<len(int_corpus)):
                        self.pair_counts[(new_id,int_corpus[i+2])]= self.pair_counts.get((new_id,int_corpus[i+2]), 0) + 1
                        self.pair_counts[(int_corpus[i+1],int_corpus[i+2])]= self.pair_counts.get((int_corpus[i+1],int_corpus[i+2]), 0) - 1
                new_corpus.append(self.encoding[pair])
                i+=2
            else:
                new_corpus.append(int_corpus[i])
                i+=1
        return new_corpus


    
    def encode(self, text,sos_and_eos=False, fill_to_length=None):

        text_ids = [self.encoding.get(char, self.unk_id) for char in text]
        
        while(len(text_ids)>=2):
            pair=min(zip(text_ids[:-1],text_ids[1:]), key=lambda x: self.merge_ranks.get(x,float('inf')))
            if pair not in self.merge_ranks:
                break
            text_ids = self.merge(pair, text_ids, update=False)
      
        if(sos_and_eos):
            ans=[self.sos_id] + text_ids + [self.eos_id]
        else:
            ans= text_ids
        if fill_to_length is not None:
            ans += [self.pad_id] * (fill_to_length - len(ans))
        return ans


    def decode(self, token_ids):
        decoded_text = []
        for id in token_ids:
            decoded_text.append(self.decoding[id])

            
        return "".join(decoded_text)

    def save(self, filepath):
        """Saves the tokenizer state to a JSON file."""
        # filepath may be a directory or a full file path
        if os.path.isdir(filepath):
            filepath = os.path.join(filepath, "tokenizer.json")
        data = {
            "vocab_size": self.vocab_size,
            "initial_vocab_size": self.initial_vocab_size,
            "special_tokens": self.special_tokens,
            "decoding": self.decoding,
            "merges": self.merges,}
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=4)

    def load(self, filepath):
        """Loads the tokenizer state from a JSON file and rebuilds mappings."""
        if(os.path.isdir(filepath)):
            filepath = os.path.join(filepath, "tokenizer.json")
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        self.vocab_size = data["vocab_size"]
        self.initial_vocab_size = data["initial_vocab_size"]
        self.special_tokens = data["special_tokens"]
        self.decoding = data["decoding"]
        
        # JSON serializes tuples to lists. We need to convert them back to tuples.
        self.merges = [tuple(m) for m in data["merges"]]
        self.merge_ranks={pair:i for i,pair in enumerate(self.merges)}

        # Rebuild the encoding dictionary
        self.encoding = {}
        # 1. Map base strings (special tokens + initial characters)
        for i in range(self.initial_vocab_size):
            self.encoding[self.decoding[i]] = i
            
        # 2. Map the merged pairs (tuples of integers)
        curr_vocab_size = self.initial_vocab_size
        for pair in self.merges:
            self.encoding[pair] = curr_vocab_size
            curr_vocab_size += 1
            
        # Restore special token IDs
        self.unk_id = self.encoding.get("<UNK>")
        self.pad_id = self.encoding.get("<PAD>")
        self.sos_id = self.encoding.get("<SOS>")
        self.eos_id = self.encoding.get("<EOS>")

    def get_vocab_size(self):
        return self.vocab_size
       
    
    def get_unk_id(self):
        return self.unk_id
