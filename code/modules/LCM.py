import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MAB(nn.Module):
    def __init__(self, dim_Q, dim_K, dim_V, num_heads, ln=False):
        super(MAB, self).__init__()
        self.dim_V = dim_V
        self.num_heads = num_heads
        self.fc_q = nn.Linear(dim_Q, dim_V)
        self.fc_k = nn.Linear(dim_K, dim_V)
        self.fc_v = nn.Linear(dim_K, dim_V)
        if ln:
            self.ln0 = nn.LayerNorm(dim_V)
            self.ln1 = nn.LayerNorm(dim_V)
        self.fc_o = nn.Linear(dim_V, dim_V)

    def forward(self, Q, K):
        Q = self.fc_q(Q)
        K, V = self.fc_k(K), self.fc_v(K)

        dim_split = self.dim_V // self.num_heads
        Q_ = torch.cat(Q.split(dim_split, 2), 0)
        K_ = torch.cat(K.split(dim_split, 2), 0)
        V_ = torch.cat(V.split(dim_split, 2), 0)

        A = torch.softmax(Q_.bmm(K_.transpose(1,2))/math.sqrt(self.dim_V), 2)
        O = torch.cat((Q_ + A.bmm(V_)).split(Q.size(0), 0), 2)
        O = O if getattr(self, 'ln0', None) is None else self.ln0(O)
        O = O + F.relu(self.fc_o(O))
        O = O if getattr(self, 'ln1', None) is None else self.ln1(O)
        return O

class SAB(nn.Module):
    def __init__(self, dim_in, dim_out, num_heads, ln=False):
        super(SAB, self).__init__()
        self.mab = MAB(dim_in, dim_in, dim_out, num_heads, ln=ln)

    def forward(self, X):
        return self.mab(X, X)

class ISAB(nn.Module):
    def __init__(self, dim_in, dim_out, num_heads, num_inds, ln=False):
        super(ISAB, self).__init__()
        self.I = nn.Parameter(torch.Tensor(1, num_inds, dim_out))
        nn.init.xavier_uniform_(self.I)
        self.mab0 = MAB(dim_out, dim_in, dim_out, num_heads, ln=ln)
        self.mab1 = MAB(dim_in, dim_out, dim_out, num_heads, ln=ln)

    def forward(self, X):
        H = self.mab0(self.I.repeat(X.size(0), 1, 1), X)
        return self.mab1(X, H)

class PMA(nn.Module):
    def __init__(self, dim, num_heads, num_seeds, ln=False):
        super(PMA, self).__init__()
        self.S = nn.Parameter(torch.Tensor(1, num_seeds, dim))
        nn.init.xavier_uniform_(self.S)
        self.mab = MAB(dim, dim, dim, num_heads, ln=ln)

    def forward(self, X):
        return self.mab(self.S.repeat(X.size(0), 1, 1), X)


class MultiPMA(nn.Module):
    def __init__(self, dim, num_heads, num_concepts, num_views=4, ln=False):
        super().__init__()
        self.views = nn.ModuleList([
            PMA(dim, num_heads, num_concepts, ln=ln) for _ in range(num_views)
        ])
        self.proj = nn.Linear(num_views * dim, dim)  #

    def forward(self, x):               # x -> (B, max length, D)
        concepts = torch.cat([view(x) for view in self.views], dim=-1)
        return self.proj(concepts)  # (B, num_concepts, D)


#################################################################################
class FeedForward(nn.Module):
    def __init__(self, dim, expansion=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * expansion),
            nn.ReLU(),
            nn.Linear(dim * expansion, dim)
        )

    def forward(self, x):
        return self.net(x) + x          # (B, max length, D)


class LargeConceptModel(nn.Module):
    def __init__(self, dim_inputs, dim_outputs, max_length, concept_dim, num_heads=4, ln=False):
        super(LargeConceptModel, self).__init__()

        self.enc = nn.Sequential(
            MultiPMA(dim_outputs, num_heads, max_length, num_views=4, ln=ln),
            SAB(dim_inputs, dim_outputs, num_heads, ln=ln),
        )

        self.ffn = FeedForward(dim_outputs)

        self.dec = nn.Sequential(
            PMA(dim_outputs, num_heads, max_length, ln=ln),
            SAB(dim_inputs, dim_outputs, num_heads, ln=ln),
        )

        self.residual_attn = PMA(dim_outputs, num_heads, num_seeds=max_length, ln=ln)

    def forward(self, X, token_ids, sequence_length_list):
        B, L, D = X.shape
        device = X.device
        mask_sep = token_ids != 4

        pooled_batch = []
        index_maps = []
        sep_embeddings = []
        for b in range(B):
            valid_tokens = X[b][mask_sep[b]]
            sep_embed = X[b][~mask_sep[b]]
            sep_embeddings.append(sep_embed)

            lengths = sequence_length_list[b]
            start = 0
            pooled = []
            indices = []
            for i, l in enumerate(lengths):
                pooled.append(valid_tokens[start:start+l].mean(dim=0))
                indices.extend([i] * l)
                start += l
            pooled_batch.append(torch.stack(pooled))
            index_maps.append(torch.tensor(indices, device=device))

        pooled_X = torch.stack(pooled_batch)
        concept_emb = self.enc(pooled_X) + pooled_X
        concept_emb = self.ffn(concept_emb)
        output = self.dec(concept_emb) + concept_emb
        output = self.residual_attn(output)

        restored = []
        for b in range(B):
            concept_output = output[b]
            index_map = index_maps[b]
            restored_tokens = concept_output[index_map]
            full = X[b].clone()
            full[mask_sep[b]] = restored_tokens
            restored.append(full)

        return torch.stack(restored)

    def generate_concept_embedding(self, X, token_ids, sequence_length_list):
        B, L, D = X.shape
        device = X.device
        mask_sep = token_ids != 4

        pooled_batch = []
        sep_embeddings = []
        index_maps = []
        for b in range(B):
            valid_tokens = X[b][mask_sep[b]]
            sep_embed = X[b][~mask_sep[b]]
            sep_embeddings.append(sep_embed)

            lengths = sequence_length_list[b]
            start = 0
            pooled = []
            indices = []
            for i, l in enumerate(lengths):
                pooled.append(valid_tokens[start:start+l].mean(dim=0))
                indices.extend([i] * l)
                start += l
            pooled_batch.append(torch.stack(pooled))
            index_maps.append(torch.tensor(indices, device=device))

        pooled_X = torch.stack(pooled_batch)
        concept_emb = self.enc(pooled_X) + pooled_X
        concept_emb = self.ffn(concept_emb)
        return concept_emb, sep_embeddings, index_maps, mask_sep

    def infer(self, X, sep_embeddings, index_maps, mask_sep):
        B, z, D = X.shape
        L = mask_sep.shape[1]

        output = self.dec(X) + X
        output = self.residual_attn(output)

        restored = []
        for b in range(B):
            restored_tokens = output[b][index_maps[b]]
            full = torch.zeros(L, D, device=X.device)
            full[mask_sep[b]] = restored_tokens
            full[~mask_sep[b]] = sep_embeddings[b]
            restored.append(full)

        return torch.stack(restored)
