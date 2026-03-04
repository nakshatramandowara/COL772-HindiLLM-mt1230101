
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from typing import Any, Dict, List
import math
import numpy as np

class InputEmbeddings(nn.Module):

    def __init__(self, d_model, vocab_size, W_vocab):
        super().__init__()
        self.d_model= d_model
        self.vocab_size=vocab_size
        self.embedding= nn.Embedding.from_pretrained(W_vocab,freeze=False)
    
    def forward(self, x):
        return self.embedding(x)*math.sqrt(self.d_model)
    
class PositionalEncoding(nn.Module):

    def __init__(self, d_model, seq_len):
        super().__init__()
        self.d_model= d_model
        self.seq_len=seq_len

        pe=torch.zeros(seq_len,d_model)
        pos=torch.arange(seq_len,dtype=torch.float).unsqueeze(1) #(seq_len,1)
        i=torch.arange(d_model,dtype=torch.float)
        c=torch.log(torch.tensor(10000.0))/d_model
        even_divide= torch.exp(c*i[0::2])
        odd_divide=torch.exp(c*(i[1::2]-1))#odd and even case elegantly handled
       
        pe[:, 0 ::2]= torch.sin(pos/even_divide.unsqueeze(0)) #(seq_len,1)/(1,d_model) is broadcasted as (seq_len,d_model)
        pe[:, 1::2] = torch.cos(pos/odd_divide.unsqueeze(0))
        pe = pe.unsqueeze(0) #first dim of input will be batch size 
        self.register_buffer('pe',pe)
    
    def forward(self,x):
        return x + self.pe[:, 0:x.shape[1],:].requires_grad_(False)#truncate pe to sequence length of x as x is of shape (batch_sz, seq_len,d_model)
        
class AttentionHead(nn.Module):
    def __init__(self,d_model,d_head):
        super().__init__()
        self.d_model=d_model
        self.d_head= d_head
        self.W_Q=nn.Parameter(torch.zeros(d_head,d_model))
        self.W_K=nn.Parameter(torch.zeros(d_head,d_model))
        self.W_V=nn.Parameter(torch.zeros(d_head,d_model))

    def forward(self,X,total_mask):
        Q=X @ self.W_Q.T  #(batch_size,seq_len,d_model) @(d_model,d_head) gives (batch_size,seq_len,d_head)
        K=X @ self.W_K.T  # X@W_K so (batch_size,seq_len,d_model) @(d_model,d_head) gives (batch_size,seq_len,d_head)

        scores=(Q@K.transpose(1,2))/math.sqrt(self.d_head) #dim is (batch_size,seq_len,seq_len)
        scores+=total_mask*(-1e9)
          #tranpose makes K having dimension (batch_size,d_head,seq_len) by swapping dim1 and dim2
        #so Q@K.tranpose(1,2) gives (batch_size,seq_len,seq_len) as tensor multiplication is defined as just matmuling the last two dims in pytorch
        V=X @ self.W_V.T #this will be (batch_size,seq_len,d_head)
        
        return torch.softmax(scores,dim=-1)@V #(B,L,L) @(B,L,d_head) = (B,L,d_head)
        
        

class MultiHeadAttention(nn.Module):
    def __init__(self,n_heads,d_model,d_head):
        super().__init__()
        self.W_O=nn.Parameter(torch.zeros(d_model,d_head*n_heads))
        self.heads=nn.ModuleList([AttentionHead(d_model,d_head) for _ in range(n_heads)])

    def forward(self,X,padding_mask):
        total_mask=(1-torch.tril(padding_mask.unsqueeze(2) @ padding_mask.unsqueeze(1)))#genius method for masking
        return (torch.concat([head(X,total_mask) for head in self.heads],dim=-1)) @ self.W_O.T #head(X) = head.forward(X) bcz of nn.Module
    #python is amazing, concatenating all (B,L,d_head) outputs in a single line of code just using list comprehension


class TransformerBlock(nn.Module):
    def __init__(self,d_model,n_heads,d_head):
        super().__init__()
        self.layer_norm1=nn.LayerNorm(d_model)
        self.layer_norm2=nn.LayerNorm(d_model)
        self.attention=MultiHeadAttention(n_heads,d_model,d_head)
        self.W_up   = nn.Parameter(torch.zeros(d_model, 4*d_model))  # [128, 512]
        self.b_up   = nn.Parameter(torch.zeros(4*d_model))
        self.W_down = nn.Parameter(torch.zeros(4*d_model, d_model))  # [512, 128]
        self.b_down = nn.Parameter(torch.zeros(d_model))

    def forward(self, X, padding_mask):
        X_norm=self.layer_norm1(X)
        Z1=self.attention(X_norm,padding_mask)
        Z=Z1+X
        Z_norm=self.layer_norm2(Z)
        Z_norm=nn.functional.gelu(Z_norm @ self.W_up + self.b_up)

        Z2 = Z_norm @ self.W_down + self. b_down
        
        return Z+Z2
       
        


class LanguageModel(nn.Module):
    """
    This is a stub class for the assignment.
    Feel free to change the function signatures (including that of __init__, forward) as you need them.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Build the LanguageModel based on the config.
        
        """
        super().__init__()
        self.config = config
        self.d_model=self.config["d_model"]
        self.n_heads= self.config["n_heads"]
        self.d_head = self.config["d_head"]
        self.n_layers=self.config["n_layers"]
        self.vocab_size=self.config["vocab_size"]
        self.mode=self.config["mode"]
        if(self.mode=="tanh-clipped"):
            
            self.tau=self.config["tau"]
            raise NameError("tanh_clipped not implemented")
        self.blocks = nn.ModuleList([TransformerBlock(self.d_model,self.n_heads,self.d_head) for _ in range(self.n_layers)])
        self.embedding = None
        self.unembedding = None 
        self.pos_encoding = PositionalEncoding(self.d_model, 512)
        



    def set_weights(self, weights: Dict[str, Any]):
        """
        Set the model's weights based on the provided dictionary.
        The weights dictionary will contain all necessary parameters to initialize the model's layers.
        You should ensure that the weights are correctly assigned to the corresponding layers in your model.

        Parameters:
            - weights: A dictionary containing the model's weights. The structure of this dictionary will depend on how you design your model.
        """
        self.embedding=InputEmbeddings(self.d_model,self.vocab_size,weights["W_vocab"].T)
        # self.embedding = nn.Embedding.from_pretrained(weights["W_vocab"], freeze=False)
        self.unembedding=nn.Linear(self.d_model ,self.vocab_size, bias =False)
        self.unembedding.weight=nn.Parameter(weights["W_devocab"].T)

        for l,block in enumerate(self.blocks):

            block.layer_norm1.weight=nn.Parameter(weights[f"gamma_{l+1}_1"])#l+1 due to 1 indexing
            block.layer_norm2.weight=nn.Parameter(weights[f"gamma_{l+1}_2"])
            block.layer_norm1.bias=nn.Parameter(weights[f"beta_{l+1}_1"])#l+1 due to 1 indexing
            block.layer_norm2.bias=nn.Parameter(weights[f"beta_{l+1}_2"])
            block.W_up   = nn.Parameter(weights[f"W_{l+1}_up"])
            block.b_up   = nn.Parameter(weights[f"b_{l+1}_up"])
            block.W_down = nn.Parameter(weights[f"W_{l+1}_down"])
            block.b_down = nn.Parameter(weights[f"b_{l+1}_down"])
            block.attention.W_O = nn.Parameter(weights[f"W_{l+1}_O"])

         
            for j in range(self.n_heads):
                block.attention.heads[j].W_Q = nn.Parameter(weights[f"W_{l+1}_Q_{j+1}"])
                block.attention.heads[j].W_K = nn.Parameter(weights[f"W_{l+1}_K_{j+1}"])
                block.attention.heads[j].W_V = nn.Parameter(weights[f"W_{l+1}_V_{j+1}"])

        self.layer_norm_final=nn.LayerNorm(self.d_model)
        self.layer_norm_final.weight= nn.Parameter(weights[f"gamma_final"])
        self.layer_norm_final.bias = nn.Parameter(weights[f"beta_final"])
        
        
        # raise NotImplementedError("Implement set_weights as described in assignment document")

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Implement the forward pass of the model. The output should be a tensor of shape (T, |Vocab|).

        Parameters:
            - input_ids: A tensor of shape (batch_size, sequence_len) containing token IDs.
            - attention_mask: A tensor of shape (batch_size, sequence_len) containing 1s for valid tokens and 0s for padding.

        Returns:
            - A tensor of shape (batch_size, sequence_len, vocab_size) containing the logits for each token in the vocabulary.
            Logits are the raw, unnormalized scores output by the model, which can be converted to probabilities using a softmax function.
        """
        padding_mask=attention_mask.float()
        X=self.embedding(input_ids)
        X=self.pos_encoding(X)

      
        for i,block in enumerate(self.blocks):
            X=block(X,padding_mask)

        #Now final layer
        X_final= self.layer_norm_final(X)
        return self.unembedding(X_final)

        
        # raise NotImplementedError("Implement forward as described in assignment document")



def load_model(config: Dict[str, Any], weights: Dict[str, Any]):
    """
    This is a sample code. Replace with your own.
    However, DO NOT CHANGE THE SIGNATURE OF THIS FUNCTION.
    Ensure that the function inputs config and weights and outputs a nn.Module derived object.
    """

    model = LanguageModel(config)
    model.set_weights(weights)

    return model


def collate_fn(batch: Dict[str, List[torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    This is a sample code. Replace with your own.
    However, DO NOT CHANGE THE SIGNATURE OF THIS FUNCTION.
    Ensure that the function takes in a batch of data and outputs a dictionary of tensors ready to be fed into the model.
    """
    PAD_ID = 0  # Assume 0 is the padding token ID
    #batch is a list of sentences, generally 16 sentences but can be less in case of incomplete batch.
    #each sentence is a 1d tensor where each element is the token number
   
    padded_batch={}
    padded_batch["input_ids"]=pad_sequence(batch["input_ids"],batch_first=True,padding_value=PAD_ID)
    padded_batch["attention_mask"]=pad_sequence(batch["attention_mask"],batch_first=True,padding_value=0)

    return padded_batch
    
# inputs=[torch.arange(k) for k in range(4,7)]
# masks=[torch.ones_like(x) for x in inputs]
# custom_batch={"input_ids":  inputs,"attention_mask":masks}
# print(collate_fn(custom_batch))
    # raise NotImplementedError("Implement collate_fn as described in assignment document")
