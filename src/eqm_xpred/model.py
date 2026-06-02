"""ViT-S/2 denoiser for noise-unconditional x-prediction.

No time conditioning. ``forward(z) → x_pred``; the t argument is accepted but
ignored. The training objective is per-pixel MSE between f_θ(z_t) and x; t
only enters the data corruption pipeline. CIFAR-10 sizing: 32×32, patch=2 →
256 tokens, dim 384, depth 12, heads 6, ~21M params.
"""
import torch
import torch.nn as nn
from torch import Tensor


class PatchEmbed(nn.Module):
    """Convolutional patchify: (B, 3, H, W) → (B, N, D), N = (H/p)·(W/p)."""

    def __init__(self, img_size: int, patch_size: int, in_chans: int, dim: int) -> None:
        super().__init__()
        assert img_size % patch_size == 0
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2
        self.proj = nn.Conv2d(in_chans, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: Tensor) -> Tensor:
        x = self.proj(x)                   # (B, D, gH, gW)
        return x.flatten(2).transpose(1, 2)  # (B, N, D)


def _sinusoidal_2d_pos_embed(grid_size: int, dim: int) -> Tensor:
    """2-D sin-cos positional embedding (no class token)."""
    assert dim % 4 == 0
    half = dim // 2
    omega = torch.arange(half // 2, dtype=torch.float32) / (half // 2)
    omega = 1.0 / (10000 ** omega)
    grid = torch.arange(grid_size, dtype=torch.float32)
    out_h = torch.einsum("i,j->ij", grid, omega)
    out_w = torch.einsum("i,j->ij", grid, omega)
    pe_h = torch.cat([torch.sin(out_h), torch.cos(out_h)], dim=-1)  # (G, half)
    pe_w = torch.cat([torch.sin(out_w), torch.cos(out_w)], dim=-1)  # (G, half)
    pe = torch.zeros(grid_size, grid_size, dim)
    pe[:, :, :half] = pe_h.unsqueeze(1).expand(-1, grid_size, -1)
    pe[:, :, half:] = pe_w.unsqueeze(0).expand(grid_size, -1, -1)
    return pe.reshape(grid_size * grid_size, dim)


def _sinusoidal_t_embed(t: Tensor, dim: int) -> Tensor:
    """Sinusoidal embedding of scalar ``t ∈ [0, 1]`` to ``(B, dim)``."""
    half = dim // 2
    freqs = torch.exp(
        -torch.arange(half, dtype=torch.float32, device=t.device) * (8.0 / half),
    )  # geometric spacing
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * (2.0 * 3.141592653589793)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if emb.shape[-1] < dim:
        emb = torch.cat([emb, torch.zeros(emb.shape[0], dim - emb.shape[-1], device=t.device)], dim=-1)
    return emb


class Block(nn.Module):
    """Pre-LN transformer block: MHSA + MLP. Optional FiLM-style t-cond
    on the two pre-norm layers when ``film`` is provided at forward time.
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    @staticmethod
    def _modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
        # shift/scale: (B, D) → broadcast over token dim.
        return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(self, x: Tensor, film: Tensor = None) -> Tensor:
        if film is None:
            h = self.norm1(x)
            attn_out, _ = self.attn(h, h, h, need_weights=False)
            x = x + attn_out
            x = x + self.mlp(self.norm2(x))
            return x
        # FiLM: (shift1, scale1, shift2, scale2) per block.
        sh1, sc1, sh2, sc2 = film.chunk(4, dim=-1)
        h = self._modulate(self.norm1(x), sh1, sc1)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self._modulate(self.norm2(x), sh2, sc2))
        return x


class ViTSDenoiser(nn.Module):
    """ViT-S/2 x-prediction denoiser, no time conditioning.

    ``forward(z, t=None) → x_pred``. ``t`` is accepted but ignored — kept in
    the signature so call sites that still pass a schedule scalar work.
    """

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 2,
        in_chans: int = 3,
        dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        enable_t_cond: bool = False,
        t_embed_dim: int = None,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, dim)
        n = self.patch_embed.num_patches
        self.register_buffer(
            "pos_embed", _sinusoidal_2d_pos_embed(self.patch_embed.grid_size, dim),
            persistent=False,
        )
        self.blocks = nn.ModuleList([
            Block(dim, num_heads, mlp_ratio) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, in_chans * patch_size * patch_size)

        self.enable_t_cond = enable_t_cond
        if enable_t_cond:
            # One AdaLN-style FiLM modulator per block: (shift1, scale1, shift2, scale2).
            # ``t_embed_dim`` controls the bottleneck width of the t-MLP and the
            # FiLM input dim. Default = dim (full-capacity AdaLN, ~7.4M extra at dim=384).
            # Slim variants (e.g. t_embed_dim=32) bring t-cond cost down to ~620K,
            # giving param-matched comparisons against no-cond DM/EqM (E15).
            self.t_embed_dim = t_embed_dim if t_embed_dim is not None else dim
            self.t_mlp = nn.Sequential(
                nn.Linear(dim, self.t_embed_dim),
                nn.SiLU(),
                nn.Linear(self.t_embed_dim, self.t_embed_dim),
            )
            self.t_film = nn.ModuleList([
                nn.Linear(self.t_embed_dim, 4 * dim) for _ in range(depth)
            ])
        else:
            self.t_embed_dim = None
            self.t_mlp = None
            self.t_film = None

        self.num_patches = n
        self.grid_size = self.patch_embed.grid_size
        self.dim = dim
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.patch_embed.proj.weight.view(
            self.patch_embed.proj.weight.shape[0], -1))
        if self.patch_embed.proj.bias is not None:
            nn.init.zeros_(self.patch_embed.proj.bias)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        # FiLM modulators init to zero → identity modulation at start (AdaLN trick).
        if self.t_film is not None:
            for film in self.t_film:
                nn.init.zeros_(film.weight)
                nn.init.zeros_(film.bias)

    def _unpatchify(self, tokens: Tensor) -> Tensor:
        """(B, N, p²·C) → (B, C, H, W)."""
        B, N, _ = tokens.shape
        p, c, g = self.patch_size, self.in_chans, self.grid_size
        x = tokens.reshape(B, g, g, p, p, c)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()  # (B, C, gh, p, gw, p)
        return x.reshape(B, c, g * p, g * p)

    def forward(self, z: Tensor, t: Tensor = None) -> Tensor:
        x = self.patch_embed(z) + self.pos_embed.unsqueeze(0)
        if self.enable_t_cond and t is not None:
            t_emb = _sinusoidal_t_embed(t.view(-1), self.dim)
            t_emb = self.t_mlp(t_emb)
            for blk, film in zip(self.blocks, self.t_film):
                x = blk(x, film(t_emb))
        else:
            for blk in self.blocks:
                x = blk(x)
        x = self.norm(x)
        x = self.head(x)
        return self._unpatchify(x)
