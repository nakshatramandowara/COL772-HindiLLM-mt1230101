import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from typing import Any, Dict, List
import math



class PositionalEncoding(nn.Module):

    def __init__(self, d_head, max_seq_len, base):
        super().__init__()
        self.d_head = d_head
        self.max_seq_len = max_seq_len
        self.base = base

        i = torch.arange(0, self.d_head).float()        # [0, 1, 2, ..., d_head-1]
        theta = (1.0 / (base ** (2*(i//2) / self.d_head))).unsqueeze(1)          # [1.0,1.0, 0.01,0.01, ..., 1e-6]
        #dim theta = (d_head, 1)
        m = torch.arange(self.max_seq_len, dtype=torch.float).unsqueeze(1) #(seq_len,1)
        rope = m @ theta.T #(seq_len, d_head)
        freqs_cos = torch.cos(rope) #(seq_len, d_head)
        freqs_sin = torch.sin(rope) #(seq_len, d_head)

        self.register_buffer('rope', rope)
        self.register_buffer('freqs_cos', freqs_cos)
        self.register_buffer('freqs_sin', freqs_sin)

    def forward(self, x):
        #x is (B,n_head,L,d_head) as x is query or key vector
        cos = self.freqs_cos.unsqueeze(0).unsqueeze(1) #(1,1,seq_len,d_head)
        sin = self.freqs_sin.unsqueeze(0).unsqueeze(1) #(1,1,seq_len,d_head)

        x1, x2 = x[..., 0::2], x[..., 1::2]
        x_rot = torch.stack([-x2, x1], dim=-1).flatten(-2)

        return x * cos[:, :, :x.shape[2], :] + x_rot * sin[:, :, :x.shape[2], :]
       


class MultiHeadAttention(nn.Module):
    def __init__(self, n_heads, d_model, d_head, pos_encoding, mode="standard", tau=0):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = d_model
        self.d_head = d_head
        self.d_inner = n_heads * d_head
        self.mode = mode
        self.tau = tau
        self.pos_encoding = pos_encoding
        self.dropout = nn.Dropout(0.1)  #added dropout
        # self.q_norm= nn.LayerNorm(self.d_head)  #added layer norm for query
        # self.k_norm= nn.LayerNorm(self.d_head)  #added layer norm for key
        
        self.W_Q = nn.Parameter(torch.zeros(self.d_inner, self.d_model))
        self.W_K = nn.Parameter(torch.zeros(self.d_inner, self.d_model))
        self.W_V = nn.Parameter(torch.zeros(self.d_inner, self.d_model))
        self.W_O = nn.Parameter(torch.zeros(self.d_model, self.d_inner))

    def forward(self, x, attention_mask):
        B, L, _ = x.size()
    
        Q = (x @ self.W_Q.T).view(B, L, self.n_heads, self.d_head).transpose(1, 2) # (B, n_heads, L, d_head)
        K = (x @ self.W_K.T).view(B, L, self.n_heads, self.d_head).transpose(1, 2) # (B, n_heads, L, d_head)
        V = (x @ self.W_V.T).view(B, L, self.n_heads, self.d_head).transpose(1, 2) # (B, n_heads, L, d_head)
        # Q=self.q_norm(Q)  # Apply layer norm to Q
        # K=self.k_norm(K)  # Apply layer norm to K
        Q = self.pos_encoding(Q)
        K = self.pos_encoding(K)
        if self.mode == "standard":
            # 1. Create a boolean mask combining the Causal Triangle and Padding
            causal_mask = torch.ones((L, L), device=x.device, dtype=torch.bool).tril()
            pad_mask = (attention_mask == 1).view(B, 1, 1, L)
            combined_mask = causal_mask & pad_mask
            
            # 2. Use Native PyTorch Attention (Automatically routes to FlashAttention/Memory-Efficient Attention)
            out = torch.nn.functional.scaled_dot_product_attention(
                Q, K, V, 
                attn_mask=combined_mask,
                dropout_p=0.0 # Change to 0.1 if you want attention dropout
            )
            
        else:
            # Fallback for "tanh-clipped" (Custom math forces us to use manual attention)
            S = Q @ K.transpose(-2, -1) / math.sqrt(self.d_head)
            S = self.tau * torch.tanh(S)
            
            M = torch.triu(torch.full((L, L), float('-inf'), device=x.device), diagonal=1)
            S = S + M.unsqueeze(0).unsqueeze(0)
            S = S.masked_fill((attention_mask == 0).view(B, 1, 1, L), float('-inf'))
            
            Attn = torch.softmax(S, dim=-1)
            out = Attn @ V
        # S = Q @ K.transpose(-2, -1) / math.sqrt(self.d_head)  # (B, n_heads, L, L)
    
        # if self.mode == "tanh-clipped":
        #     S = self.tau * torch.tanh(S)
    
        # M = torch.triu(torch.full((L, L), float('-inf'), device=x.device), diagonal=1)
        # S = S + M.unsqueeze(0).unsqueeze(0)
        # S = S.masked_fill((attention_mask == 0).view(B, 1, 1, L), float('-inf'))
    
        # Attn = torch.softmax(S, dim=-1)  # (B, n_heads, L, L)
    
        # # weighted sum of V
        # out = Attn @ V  # (B, n_heads, L, d_head)
        
        # merge heads from (B, n_heads, L, d_head) to (B, L, d_inner)
        out = out.transpose(1, 2).contiguous().view(B, L, self.d_inner)
        
        return out @ self.W_O.T
        # return torch.concat([head(X, total_mask) for head in self.heads], dim=-1) @ self.W_O
        # return (torch.concat([head(X,total_mask) for head in self.heads],dim=-1)) @ self.W_O.T#head(X) = head.forward(X) bcz of nn.Module
    #python is amazing, concatenating all (B,L,d_head) outputs in a single line of code just using list comprehension


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_head, pos_encoding, mode, tau,dropout):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)
        self.attention = MultiHeadAttention(n_heads, d_model, d_head, pos_encoding, mode, tau)
        self.dropout = nn.Dropout(dropout)

        hidden_dim = 4*d_model
        
        self.W_up   = nn.Parameter(torch.zeros(d_model, hidden_dim))  
        self.b_up   = nn.Parameter(torch.zeros(hidden_dim))
        
        self.W_down = nn.Parameter(torch.zeros(hidden_dim, d_model)) 
        self.b_down = nn.Parameter(torch.zeros(d_model))

    def forward(self, X, padding_mask):
        X_norm = self.layer_norm1(X)
        Z1 = self.attention(X_norm, padding_mask)
        Z = Z1 + X

        Z_norm = self.layer_norm2(Z)
        Z_norm=self.dropout(Z_norm)  # Apply dropout to the input of the MLP
        Z1= nn.functional.gelu(Z_norm @ self.W_up + self.b_up)
        Z2 = Z1@ self.W_down + self.b_down
   
        return Z + Z2
       
        
class LanguageModel(nn.Module):
    """
    This is a stub class for the assignment.
    Feel free to change the function signatures (including that of __init__, forward) as you need them.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self.d_model = self.config["d_model"]
        
        
        self.n_heads = self.config["n_heads"]
        self.d_head = self.d_model // self.n_heads
        self.n_layers = self.config["n_layers"]
        self.vocab_size = self.config["vocab_size"]
        self.mode = self.config["mode"]
        self.tau = self.config.get("tau", 0) if self.mode == "tanh-clipped" else 0
        self.base = self.config.get("base", 10000)
        self.max_seq_len = 512
        self.dropout=config["dropout"]
        # Define ALL layers here so PyTorch registers their parameters
        self.embedding = nn.Embedding(self.vocab_size, self.d_model)
        self.pos_encoding = PositionalEncoding(self.d_head, self.max_seq_len, base=self.base)
        self.blocks = nn.ModuleList([
            TransformerBlock(self.d_model, self.n_heads, self.d_head, self.pos_encoding, self.mode, self.tau,self.dropout) 
            for _ in range(self.n_layers)
        ])
        self.layer_norm_final = nn.LayerNorm(self.d_model)
        self.unembedding = nn.Linear(self.d_model, self.vocab_size, bias=False)
        if(self.config.get("weight_tying")):
            self.unembedding.weight = nn.Parameter(self.embedding.weight)  # Weight tying

        # 2. Call the random initialization right when the model is created
        self.init_weights()

    def init_weights(self):
        """Randomly initializes weights for training from scratch."""
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            # if 'embedding' in name:
            #     nn.init.normal_(param, mean=0.0, std=0.02)
            # Matrices (like W_Q, W_K, W_V, Linear weights) get Xavier initialization
            if param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            # Biases get initialized to 0
            elif 'b_' in name or 'bias' in name or 'beta' in name:
                nn.init.zeros_(param)
            # LayerNorm scaling factors (gamma) get initialized to 1
            elif 'gamma' in name or 'weight' in name:
                nn.init.ones_(param)
                
    

    def set_weights(self, weights: Dict[str, Any]):
        """
        Set the model's weights based on the provided dictionary.
        The weights dictionary will contain all necessary parameters to initialize the model's layers.
        You should ensure that the weights are correctly assigned to the corresponding layers in your model.

        Parameters:
            - weights: A dictionary containing the model's weights. The structure of this dictionary will depend on how you design your model.
        """
        
        
        self.embedding = nn.Embedding.from_pretrained(weights["W_vocab"].T)
        # self.embedding = nn.Embedding.from_pretrained(weights["W_vocab"], freeze=False)
        self.unembedding = nn.Linear(self.d_model, self.vocab_size, bias=False)
        self.unembedding.weight = nn.Parameter(weights["W_devocab"].T)

        for l, block in enumerate(self.blocks):

            block.layer_norm1.weight = nn.Parameter(weights[f"gamma_{l+1}_1"]) #l+1 due to 1 indexing
            block.layer_norm2.weight = nn.Parameter(weights[f"gamma_{l+1}_2"])
            block.layer_norm1.bias = nn.Parameter(weights[f"beta_{l+1}_1"]) #l+1 due to 1 indexing
            block.layer_norm2.bias = nn.Parameter(weights[f"beta_{l+1}_2"])
            block.W_up   = nn.Parameter(weights[f"W_{l+1}_up"])
            block.b_up   = nn.Parameter(weights[f"b_{l+1}_up"])
            block.W_down = nn.Parameter(weights[f"W_{l+1}_down"])
            block.b_down = nn.Parameter(weights[f"b_{l+1}_down"])
            block.attention.W_O = nn.Parameter(weights[f"W_{l+1}_O"].T)

            
            block.attention.W_Q = nn.Parameter((torch.cat([weights[f"W_{l+1}_Q_{j+1}"] for j in range(self.n_heads)], dim=0)).T)
            block.attention.W_K = nn.Parameter((torch.cat([weights[f"W_{l+1}_K_{j+1}"] for j in range(self.n_heads)], dim=0)).T)
            block.attention.W_V = nn.Parameter((torch.cat([weights[f"W_{l+1}_V_{j+1}"] for j in range(self.n_heads)], dim=0)).T)

        self.layer_norm_final = nn.LayerNorm(self.d_model)
        self.layer_norm_final.weight = nn.Parameter(weights[f"gamma_final"])
        self.layer_norm_final.bias = nn.Parameter(weights[f"beta_final"])
        return
        
        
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
        padding_mask = attention_mask
        X = self.embedding(input_ids)
        # X=self.pos_encoding(X)

      
        for i, block in enumerate(self.blocks):
            X = block(X, padding_mask)

        #Now final layer
        X_final = self.layer_norm_final(X)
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
   
    padded_batch = {}
    padded_batch["input_ids"] = pad_sequence(batch["input_ids"], batch_first=True, padding_value=PAD_ID)
    padded_batch["attention_mask"] = pad_sequence(batch["attention_mask"], batch_first=True, padding_value=0)

    return padded_batch
    
# inputs=[torch.arange(k) for k in range(4,7)]
# masks=[torch.ones_like(x) for x in inputs]
# custom_batch={"input_ids":  inputs,"attention_mask":masks}
# print(collate_fn(custom_batch))
     # raise NotImplementedError("Implement collate_fn as described in assignment document")