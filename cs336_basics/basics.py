import torch.nn as nn
import torch
import numpy as np


class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        device = torch.device('cpu') if not device else device
        dtype = torch.float32 if not dtype else dtype
        sigma = np.sqrt(2 / (in_features + out_features))
        self.weights = nn.Parameter(nn.init.trunc_normal_(torch.empty(out_features, in_features, device = device, \
                                                                      dtype = dtype), std=sigma, a=-3*sigma, b=3*sigma))
        
    def forward(self, x:torch.Tensor) -> torch.Tensor:
        return x @ self.weights.T
    

class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        device = torch.device('cpu') if not device else device
        dtype = torch.float32 if not dtype else dtype
        self.weights = nn.Parameter(nn.init.trunc_normal_(torch.empty(num_embeddings, embedding_dim, device = device,\
                                                                      dtype=dtype), std=1, a=-3, b=3))
    
    def forward(self, token_ids:torch.Tensor) -> torch.Tensor:
        return self.weights[token_ids]