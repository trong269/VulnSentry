"""
VulnSentry Model Architecture

Components:
- DynamicTanh: Learnable Tanh activation
- FANLayer / FAN: Fourier Analysis Network
- MultiHeadLinearAttention: Linear-complexity attention
- FeedForward: Standard MLP block
- EASTTransformersBlock: Efficient Attention Skip Tanh Transformer block
- ACPCELoss: Adaptive Class-Probability Cross-Entropy Loss
- VulnSentryModel: Full vulnerability detection model
"""

import torch
import torch.nn as nn


# =============================================================================
# Activation
# =============================================================================

class DynamicTanh(nn.Module):
    """Dynamic Tanh with learnable alpha, gamma, and beta parameters."""

    def __init__(self, C: int, init_alpha: float = 0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1) * init_alpha)
        self.gamma = nn.Parameter(torch.ones(C))
        self.beta = nn.Parameter(torch.zeros(C))
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.tanh(self.alpha * x)
        return self.gamma * x + self.beta


# =============================================================================
# Fourier Analysis Network (FAN)
# =============================================================================

class FANLayer(nn.Module):
    """Single FAN layer combining Fourier features (cos, sin) with a nonlinear projection."""

    def __init__(self, d_in: int, d_p: int, d_pbar: int):
        super().__init__()
        self.W_p = nn.Parameter(torch.randn(d_in, d_p), requires_grad=True)
        self.linear = nn.Linear(d_in, d_pbar)

        # Kaiming/He uniform initialization
        nn.init.kaiming_uniform_(self.W_p)
        nn.init.kaiming_uniform_(self.linear.weight)

        self.act_fn = nn.GELU()

    def forward(self, x):
        cos = torch.cos(torch.matmul(x, self.W_p))
        sin = torch.sin(torch.matmul(x, self.W_p))
        nonlinear = self.act_fn(self.linear(x))
        return torch.cat([cos, sin, nonlinear], dim=-1)


class FAN(nn.Module):
    """Multi-layer Fourier Analysis Network."""

    def __init__(self, d_in: int, d_out: int, num_layers: int, d_p: int, d_pbar: int):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.d_hidden = 2 * d_p + d_pbar

        layers = []
        # First layer: input → FAN hidden
        layers.append(FANLayer(d_in, d_p, d_pbar))

        # Hidden FAN layers
        for _ in range(num_layers - 2):
            layers.append(FANLayer(self.d_hidden, d_p, d_pbar))

        self.fan_layers = nn.ModuleList(layers)
        self.final_linear = nn.Linear(self.d_hidden, d_out)

    def forward(self, x):
        out = x
        for layer in self.fan_layers:
            out = layer(out)
        return self.final_linear(out)


# =============================================================================
# Linear Attention
# =============================================================================

def phi_fn(x):
    """Feature map φ for linear attention: ELU(x) + 1."""
    return nn.ELU()(x) + torch.tensor(1, device=x.device)


class MultiHeadLinearAttention(nn.Module):
    """Multi-head linear attention with O(N) complexity (no softmax)."""

    def __init__(self, n_heads: int, d_model: int):
        super().__init__()
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)

        self.n_heads = n_heads
        self.d_model = d_model
        self.head_dim = d_model // n_heads

        self.fc = nn.Linear(self.n_heads * self.head_dim, self.d_model)

        # Xavier uniform initialization
        nn.init.xavier_uniform_(self.W_Q.weight)
        nn.init.xavier_uniform_(self.W_K.weight)
        nn.init.xavier_uniform_(self.W_V.weight)
        nn.init.xavier_uniform_(self.fc.weight)

    def forward(self, Q, K, V):
        batch_size = Q.shape[0]
        Q_seq_length = Q.shape[1]
        K_seq_length = K.shape[1]
        V_seq_length = V.shape[1]

        # Project Q, K, V
        Q = self.W_Q(Q)
        K = self.W_K(K)
        V = self.W_V(V)

        # Split into heads: [N, n_head, seq_len, head_dim]
        Q_heads = Q.reshape(batch_size, Q_seq_length, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        K_heads = K.reshape(batch_size, K_seq_length, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        V_heads = V.reshape(batch_size, V_seq_length, self.n_heads, self.head_dim).permute(0, 2, 1, 3)

        # Apply feature map φ
        Q_heads = phi_fn(Q_heads)
        K_heads = phi_fn(K_heads)

        # Linear attention numerator: φ(Q) @ (φ(K)^T @ V)
        numerator = torch.matmul(Q_heads, torch.matmul(K_heads.permute(0, 1, 3, 2), V_heads))

        # Linear attention denominator: φ(Q) @ sum(φ(K))^T
        denom = torch.matmul(Q_heads, torch.sum(K_heads, dim=2, keepdim=True).permute(0, 1, 3, 2))

        attention = numerator / (denom + 1e-8)

        # Reshape back: [N, seq_len, d_model]
        out = attention.permute(0, 2, 1, 3)
        out = out.reshape(batch_size, Q_seq_length, self.n_heads * self.head_dim)
        return self.fc(out)


# =============================================================================
# FeedForward
# =============================================================================

class FeedForward(nn.Module):
    """Standard MLP block with GELU activation."""

    def __init__(self, d_model: int, expand_dim: int):
        super().__init__()
        self.fc_block = nn.Sequential(
            nn.Linear(d_model, expand_dim),
            nn.GELU(),
            nn.Linear(expand_dim, d_model),
        )

    def forward(self, x):
        return self.fc_block(x)


# =============================================================================
# EAST Transformer Block
# =============================================================================

class EASTTransformersBlock(nn.Module):
    """
    EAST (Efficient Attention Skip Tanh) Transformer Block.

    Uses linear attention instead of softmax attention,
    DynamicTanh instead of LayerNorm, and FAN instead of standard MLP.
    """

    def __init__(self, d_model: int, n_heads: int, d_p: int, d_pbar: int, dropout_rate: float, fan_num_layers: int = 3):
        super().__init__()
        self.attention = MultiHeadLinearAttention(n_heads=n_heads, d_model=d_model)
        self.DyT1 = DynamicTanh(d_model)
        self.fan = FAN(d_in=d_model, d_out=d_model, num_layers=fan_num_layers, d_p=d_p, d_pbar=d_pbar)
        self.DyT2 = DynamicTanh(d_model)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, Q, K, V):
        """
        Args:
            Q, K, V: [N, seq_len, d_model]
        Returns:
            x: [N, seq_len, d_model]
        """
        out_att = self.attention(Q, K, V)
        x = self.dropout(self.DyT1(out_att + Q))
        out_fan = self.fan(x)
        x = self.dropout(self.DyT1(out_fan + x))
        return x


# =============================================================================
# Loss
# =============================================================================

class ACPCELoss(nn.Module):
    """
    Adaptive Class-Probability Cross-Entropy Loss.

    Dynamically weights classes inversely to their frequency in each batch,
    scaled by an exponential factor to control the strength of the adjustment.
    """

    def __init__(self, scaling_factor: float = 1.0):
        super().__init__()
        self.scaling_factor = scaling_factor

    def forward(self, inputs, target):
        # Count samples per class
        class1_cnt = torch.sum(target).float()
        class0_cnt = (len(target) - class1_cnt).float()

        # Compute class ratios
        class0_ratio = class0_cnt / len(target)
        class1_ratio = class1_cnt / len(target)

        # Inverse-frequency weights with exponential scaling
        class0_weight = torch.exp(self.scaling_factor * class1_ratio)
        class1_weight = torch.exp(self.scaling_factor * class0_ratio)

        dynamic_weights = torch.tensor([class0_weight, class1_weight]).to(inputs.device)

        loss_fn = nn.CrossEntropyLoss(weight=dynamic_weights)
        loss = loss_fn(inputs, target)
        return loss


# =============================================================================
# Full Model
# =============================================================================

class VulnSentryModel(nn.Module):
    """
    VulnSentry: Vulnerability detection model.

    Architecture:
        Encoder (e.g. CodeBERT) → 2× EAST Transformer Blocks → CLS head → logits
    """

    def __init__(
        self,
        encoder,
        d_model: int = 1024,
        num_heads: int = 8,
        d_p: int = 512,
        d_pbar: int = 1024,
        dropout_rate: float = 0.5,
        num_label: int = 2,
        freeze_encoder: bool = False,
        acpce_scaling_factor: float = 2.0,
        fan_num_layers: int = 3,
    ):
        super().__init__()

        self.encoder = encoder

        # Optionally freeze encoder weights
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        # EAST Transformer blocks
        self.transformer1 = EASTTransformersBlock(
            d_model=d_model, n_heads=num_heads, d_p=d_p, d_pbar=d_pbar,
            dropout_rate=dropout_rate, fan_num_layers=fan_num_layers,
        )
        self.transformer2 = EASTTransformersBlock(
            d_model=d_model, n_heads=num_heads, d_p=d_p, d_pbar=d_pbar,
            dropout_rate=dropout_rate, fan_num_layers=fan_num_layers,
        )

        # Classification head
        self.fc = nn.Linear(d_model, num_label)

        # Loss
        self.loss_fn = ACPCELoss(scaling_factor=acpce_scaling_factor)

    def forward(self, input_ids, attention_mask, labels=None):
        embeddings = self.encoder(input_ids, attention_mask)[0]

        out_trans1 = self.transformer1(Q=embeddings, K=embeddings, V=embeddings)
        out_trans2 = self.transformer2(Q=out_trans1, K=out_trans1, V=out_trans1)

        # CLS token (first token) for classification
        logits = self.fc(out_trans2[:, 0, :])

        if labels is not None:
            loss = self.loss_fn(logits, labels)
            return {"loss": loss, "logits": logits}
        return {"logits": logits}
