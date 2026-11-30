"""Full-input lightweight networks. No hidden attention decoder in MLP/GRU/LSTM.

The original Transformer is constructed unchanged in common.make_model.
All networks consume the same prefix token sequence and numeric channels.
"""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from common import original

MODELS = ('mlp', 'gru', 'lstm', 'hybrid', 'transformer')

class LightweightModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.kind = cfg['model']; self.max_len = cfg['max_len']
        d = cfg.get('token_dim',32); hidden = cfg.get('hidden_dim',64)
        self.embed = original.ProgramTokenEmbedding(cfg['num_ops'],d,self.max_len)
        if self.kind == 'mlp':
            out = cfg.get('mlp_hidden',256)
            self.encoder = nn.Sequential(nn.Linear(self.max_len*d,out),nn.GELU(),
                           nn.Dropout(.08),nn.Linear(out,out),nn.GELU())
        elif self.kind in ('gru','lstm'):
            rnn = nn.GRU if self.kind == 'gru' else nn.LSTM
            self.encoder = rnn(d,hidden,num_layers=1,batch_first=True,bidirectional=True)
            out = hidden*4  # masked mean plus both directional terminal states
        elif self.kind == 'hybrid':
            layer = nn.TransformerEncoderLayer(d,4,dim_feedforward=d*4,
                        dropout=.08,activation='gelu',batch_first=True,norm_first=True)
            self.attention = nn.TransformerEncoder(layer,2)
            self.encoder = nn.GRU(d,hidden,num_layers=1,batch_first=True,bidirectional=True)
            out = hidden*4
        else: raise ValueError(self.kind)
        self.head = nn.Sequential(nn.LayerNorm(out), nn.Linear(out,128),nn.GELU(),
                                  nn.Linear(128,2*cfg['top_k']+1))
        self.top_k = cfg['top_k']

    def forward(self, roles, ops, nums, token_mask):
        x = self.embed(roles,ops,nums)
        # Zero padding AFTER embedding so biases/position embeddings cannot leak padding.
        x = x.masked_fill(~token_mask[...,None],0.)
        if self.kind == 'mlp':
            pooled = self.encoder(x.flatten(1))
        else:
            if self.kind == 'hybrid':
                x = self.attention(x,src_key_padding_mask=~token_mask)
            lengths = token_mask.sum(1).cpu()
            packed = pack_padded_sequence(x,lengths,batch_first=True,enforce_sorted=False)
            out, state = self.encoder(packed)
            out,_ = pad_packed_sequence(out,batch_first=True,total_length=x.shape[1])
            h = state[0] if self.kind == 'lstm' else state
            pooled = torch.cat([original.masked_mean(out,token_mask),h[-2],h[-1]],-1)
        y = self.head(pooled)
        return y[:,:self.top_k],y[:,self.top_k:2*self.top_k],y[:,-1]
