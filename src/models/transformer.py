import torch
import torch.nn as nn
import timm
import torch.nn.functional as F

from .temporal import Mamba2TemporalMixer


import torch
import torch.nn as nn
import timm


class LandCoverEmbeddingBranch(nn.Module):
    """
    Embeds per-pixel MODIS LC_Type1 class IDs into a learned spatial feature.

    MODIS LC_Type1 has 17 classes (1-17) plus 0=water and 255=fill.
    We map everything to [0, num_classes], clamping 255 → num_classes (unknown slot).

    Input:  x_lc  [B, 1, H, W]  long integer class IDs
    Output:        [B, out_dim]
    """
    def __init__(self, num_classes: int = 18, embed_dim: int = 16, out_dim: int = 128):
        super().__init__()
        self.num_classes = num_classes
        # +1 extra slot for nodata / fill values (255)
        self.embedding = nn.Embedding(num_classes + 1, embed_dim)
        self.conv = nn.Sequential(
            nn.Conv2d(embed_dim, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 8)),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, out_dim),
            nn.ReLU(),
        )

    def forward(self, x_lc: torch.Tensor) -> torch.Tensor:
        if x_lc.dim() == 4:
            x_lc = x_lc.squeeze(1)                              # [B, H, W]
        ids = x_lc.long().clamp(0, self.num_classes)            # map 255→num_classes
        emb = self.embedding(ids)                               # [B, H, W, embed_dim]
        emb = emb.permute(0, 3, 1, 2)                          # [B, embed_dim, H, W]
        return self.fc(self.conv(emb))                          # [B, out_dim]


class TiTokBottleneck(nn.Module):
    """
    Compresses N patch tokens → K latent tokens via cross-attention.
    Mimics TiTok's 1D tokenization without requiring a VQ-VAE codebook.
    K << N achieves the compact 1D representation.
    """
    def __init__(self, feat_dim: int, num_latent_tokens: int = 32, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.latent_tokens = nn.Parameter(torch.randn(1, num_latent_tokens, feat_dim))

        # Cross-attention: latent queries attend over patch keys/values
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=feat_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm_q = nn.LayerNorm(feat_dim)
        self.norm_kv = nn.LayerNorm(feat_dim)

        # Self-attention among latent tokens (lets them communicate)
        self.self_attn = nn.TransformerEncoderLayer(
            d_model=feat_dim,
            nhead=num_heads,
            dim_feedforward=feat_dim * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=True  # pre-norm, more stable
        )

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            patch_tokens: [B, N, feat_dim]  — dense patch features from backbone
        Returns:
            latent: [B, K, feat_dim]  — compact 1D token sequence
        """
        B = patch_tokens.size(0)

        # Expand learned queries to batch
        queries = self.latent_tokens.expand(B, -1, -1)          # [B, K, feat_dim]

        # Cross-attend: K latent tokens query N patch tokens
        latent, _ = self.cross_attn(
            query=self.norm_q(queries),
            key=self.norm_kv(patch_tokens),
            value=self.norm_kv(patch_tokens)
        )                                                         # [B, K, feat_dim]

        # Self-attention: latent tokens refine each other
        latent = self.self_attn(latent)                          # [B, K, feat_dim]

        return latent


class HighResBranchTiTok(nn.Module):
    def __init__(
        self,
        in_ch: int = 3,
        out_dim: int = 128,
        patch_size: int = 256,
        num_latent_tokens: int = 32,   # K — the "1D sequence length", tune this (16–64)
        pretrained: bool = True,
        backbone: str = 'vit_base_patch16_224.mae'
    ):
        super().__init__()
        self.patch_size = patch_size

        # --- Backbone (patch feature extractor) ---
        # forward_features() returns [B, N, feat_dim] token grid, not a pooled vector
        self.encoder = timm.create_model(
            backbone,
            pretrained=pretrained,
            in_chans=in_ch,
            num_classes=0,
            img_size=patch_size,
            global_pool=''          # IMPORTANT: disable pooling, keep all patch tokens
        )
        self.encoder.set_grad_checkpointing(True)
        self.feat_dim = self.encoder.num_features   # e.g. 768 for ViT-B

        # --- TiTok-style bottleneck ---
        self.titok = TiTokBottleneck(
            feat_dim=self.feat_dim,
            num_latent_tokens=num_latent_tokens
        )

        # --- Attention pooling over latent tokens → single vector ---
        self.pool_attn = nn.Sequential(
            nn.Linear(self.feat_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        self.proj = nn.Linear(self.feat_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        p = self.patch_size
        num_H, num_W = H // p, W // p
        N_patches = num_H * num_W

        # --- 1. Tile large image into non-overlapping spatial patches ---
        patches = x.unfold(2, p, p).unfold(3, p, p)             # [B, C, nH, nW, p, p]
        patches = patches.contiguous().view(B, C, -1, p, p)     # [B, C, N, p, p]
        patches = patches.permute(0, 2, 1, 3, 4)
        patches = patches.reshape(-1, C, p, p)                  # [B*N, C, p, p]

        # --- 2. Extract patch tokens via backbone (no pooling) ---
        token_grid = self.encoder.forward_features(patches)      # [B*N, T, feat_dim]

        # Strip CLS token if present (ViT prepends one)
        if token_grid.shape[1] > 1:
            token_grid = token_grid[:, 1:, :]                   # [B*N, T-1, feat_dim]

        T = token_grid.shape[1]

        # --- 3. TiTok bottleneck: T dense tokens → K latent tokens ---
        latent = self.titok(token_grid)                          # [B*N, K, feat_dim]

        # --- 4. Merge spatial tiles: concatenate latent sequences ---
        K = latent.shape[1]
        latent = latent.view(B, N_patches, K, self.feat_dim)
        latent = latent.reshape(B, N_patches * K, self.feat_dim)   # [B, N*K, feat_dim]

        # --- 5. Attention pooling over full latent sequence → image vector ---
        attn_w = self.pool_attn(latent)                          # [B, N*K, 1]
        attn_w = torch.softmax(attn_w, dim=1)
        image_feat = (attn_w * latent).sum(dim=1)               # [B, feat_dim]

        return self.proj(image_feat)                             # [B, out_dim]

# -------------------------
# High-res branch (patch-based Swin Transformer)
# -------------------------
class HighResBranch(nn.Module):
    def __init__(self, in_ch=3, out_dim=128, patch_size=256, pretrained=True, swin_model='swin_tiny_patch4_window7_224.ms_in1k'):
        super().__init__()
        self.patch_size = patch_size

        self.encoder = timm.create_model(
            swin_model,
            pretrained=pretrained,
            in_chans=in_ch,
            num_classes=0,
            img_size=patch_size  # 256 divides 1024 cleanly → 4x4 = 16 patches
        )
        self.encoder.set_grad_checkpointing(True) # save memory by recomputing activations during backward pass
        self.feat_dim = self.encoder.num_features  # 

        # Attention pooling over patches instead of mean pooling
        self.patch_attn = nn.Sequential(
            nn.Linear(self.feat_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        self.proj = nn.Linear(self.feat_dim, out_dim)

    def forward(self, x):
        B, C, H, W = x.shape
        p = self.patch_size

        num_H = H // p
        num_W = W // p

        # Extract non-overlapping patches
        patches = x.unfold(2, p, p).unfold(3, p, p)          # [B, C, num_H, num_W, p, p]
        patches = patches.contiguous().view(B, C, -1, p, p)  # [B, C, N, p, p]
        patches = patches.permute(0, 2, 1, 3, 4).reshape(-1, C, p, p)  # [B*N, C, p, p]

        # Forward through Swin
        patch_feats = self.encoder(patches)                      # [B*N, feat_dim]
        N = num_H * num_W
        patch_feats = patch_feats.view(B, N, self.feat_dim)  # [B, N, feat_dim]

        # Attention pooling over patches (learns which patches matter more)
        attn_w = self.patch_attn(patch_feats)                 # [B, N, 1]
        attn_w = torch.softmax(attn_w, dim=1)                 # [B, N, 1]
        image_feat = (attn_w * patch_feats).sum(dim=1)        # [B, feat_dim]

        return self.proj(image_feat)                          # [B, out_dim]


class MediumResBranchAttention(nn.Module):
    def __init__(self, in_ch=2, out_dim=128, hidden_dim=128, num_heads=4,
                 temporal_encoder: str = "transformer") -> None:
        super().__init__()

        # Spatial CNN encoder — extracts local spatial features per timestep
        self.cnn = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU()
        )

        # Spatial attention: learns which spatial locations matter
        # Applied per timestep before temporal aggregation
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(hidden_dim, 1, kernel_size=1),  # [B*T, 1, H, W]
            nn.Sigmoid()
        )

        self.pre_norm = nn.LayerNorm(hidden_dim)

        # Temporal attention across timesteps
        self.temporal_encoder = temporal_encoder
        if temporal_encoder == "transformer":
            self.temporal_attn = nn.MultiheadAttention(
                embed_dim=hidden_dim, num_heads=num_heads, batch_first=True
            )
        elif temporal_encoder == "mamba2":
            self.temporal_mixer = Mamba2TemporalMixer(hidden_dim)
        else:
            raise ValueError(f"Unknown ERA5 temporal encoder: {temporal_encoder!r}")
        self.post_norm = nn.LayerNorm(hidden_dim)
        self.fc = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        # x: [B, T, C, H, W]
        B, T, C, H, W = x.shape

        # CNN per timestep
        x_2d = x.view(B * T, C, H, W)
        feat2d = self.cnn(x_2d)                        # [B*T, hidden_dim, H, W]

        # Spatial attention: weight spatial locations before pooling
        spatial_w = self.spatial_attn(feat2d)          # [B*T, 1, H, W]
        feat2d = (feat2d * spatial_w).sum(dim=[2, 3])  # [B*T, hidden_dim] — weighted spatial pool

        # Restore time dimension
        feat2d = feat2d.view(B, T, -1)                 # [B, T, hidden_dim]
        
        residual = feat2d
        feat2d = self.pre_norm(feat2d)                # LayerNorm before attention
        # Temporal self-attention with residual
        if self.temporal_encoder == "mamba2":
            temporal = self.temporal_mixer(feat2d)
        else:
            temporal, _ = self.temporal_attn(feat2d, feat2d, feat2d)
        feat2d = residual + temporal

        feat2d = self.post_norm(feat2d)
        # Pool over time
        feat = feat2d.mean(dim=1)                      # [B, hidden_dim]

        return self.fc(feat)                           # [B, out_dim]
    
class ZoneEmbeddingBlock(nn.Module):
    def __init__(self, num_zones, embed_dim, dropout: float = 0.0):
        super().__init__()
        # +1 to reserve index 0 as padding token for out-of-zone pixels
        self.embedding = nn.Embedding(num_zones + 1, embed_dim, padding_idx=0)
        self.dropout   = nn.Dropout(p=dropout)
        self.pool      = nn.AdaptiveAvgPool2d(1)
        self.flatten   = nn.Flatten(1)
        # Controlled externally by the training loop (both are no-ops at default values)
        self.embed_scale: float = 1.0   # annealing multiplier [0, 1]
        self.mask_prob:   float = 0.0   # fraction of batch samples to zero-mask

    def forward(self, x):
        # x: [B, 1, 1, H, W],[B, 1, H, W] or [B, H, W]
        if x.dim() == 5:
            x = x.squeeze(1).squeeze(1).long() # [B, H, W]
        if x.dim() == 4:
            x = x.squeeze(1)           # [B, H, W]
        x = x.long()
        x = (x + 1).clamp(0, self.embedding.num_embeddings - 1)  # -1 → 0 (padding)

        out = self.embedding(x)        # [B, H, W, embed_dim]
        out = out.permute(0, 3, 1, 2)  # [B, embed_dim, H, W]
        out = self.dropout(out)
        out = self.pool(out)           # [B, embed_dim, 1, 1]
        out = self.flatten(out)        # [B, embed_dim]

        # Sample-level masking: zero the embedding for a random subset of items in the
        # batch so the model learns to predict from EO features alone when zone is absent.
        if self.training and self.mask_prob > 0.0:
            keep = torch.bernoulli(
                torch.full((out.shape[0], 1), 1.0 - self.mask_prob, device=out.device)
            )
            out = out * keep            # broadcast over embed_dim

        # Annealing: scale down the embedding contribution over epochs.
        if self.embed_scale != 1.0:
            out = out * self.embed_scale

        return out


class StaticBranch(nn.Module):
    def __init__(self, in_ch=1, out_dim=128):
        super().__init__()
        self.out_dim = out_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, out_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.encoder(x)                         # [B, out_dim]

# -------------------------
# Fusion + Prediction
# -------------------------
class DenguePredictor(nn.Module):
    def __init__(self,
                 swin_model="swin_tiny_patch4_window7_224.ms_in1k",
                 high_in_ch=3,
                 med_in_ch=2,
                 static_in_ch=1,
                 high_out=128,
                 med_out=128,
                 static_out=128,
                 hidden_dim=256,
                 output_size=(86, 86),
                 output_channels=1,
                 decoder_channels=64,
                 num_zones=8000,
                 # --- TiTok options ---
                 use_titok=False,
                 titok_backbone='vit_base_patch16_224.mae',
                 titok_num_latent_tokens=32,
                 titok_patch_size=256,
                 # --- Aedes suitability branch (mandatory) ---
                 suit_in_ch=1,
                 suit_out=128,
                 # --- Soil moisture branch ---
                 add_sm=False,
                 sm_in_ch=2,   # ch0=SM value, ch1=validity mask
                 sm_out=128,
                 # --- Land cover embedding branch ---
                 add_lc=False,
                 lc_num_classes=18,
                 lc_embed_dim=16,
                 lc_out=128,
                 # --- 1 km static branch (e.g. travel time to cities) ---
                 add_static_1km=False,
                 static_1km_in_ch=1,
                 static_1km_out=64,
                 # --- Zone embedding regularisation ---
                 zone_embed_dim=128,   # embedding table dimensionality (was equal to static_out)
                 zone_dropout=0.0,    # feature-level dropout inside the embedding branch
                 era5_temporal_encoder: str = "transformer"):
        super().__init__()

        # High-res branch: standard Swin OR TiTok-based
        if use_titok:
            self.high_branch = HighResBranchTiTok(
                in_ch=high_in_ch,
                out_dim=high_out,
                patch_size=titok_patch_size,
                num_latent_tokens=titok_num_latent_tokens,
                pretrained=True,
                backbone=titok_backbone
            )
        else:
            self.high_branch = HighResBranch(
                out_dim=high_out,
                in_ch=high_in_ch,
                swin_model=swin_model
            )

        self.med_branch = MediumResBranchAttention(
            out_dim=med_out, in_ch=med_in_ch, temporal_encoder=era5_temporal_encoder,
        )
        self.static_branch = StaticBranch(out_dim=static_out, in_ch=static_in_ch)
        self.suit_branch   = StaticBranch(out_dim=suit_out,   in_ch=suit_in_ch)
        self.zone_branch   = ZoneEmbeddingBlock(num_zones, zone_embed_dim, dropout=zone_dropout)

        # Optional soil moisture branch (same architecture as ERA5 medium branch)
        self.add_sm = add_sm
        if add_sm:
            self.sm_branch = MediumResBranchAttention(out_dim=sm_out, in_ch=sm_in_ch)

        # Optional land cover embedding branch
        self.add_lc = add_lc
        if add_lc:
            self.lc_branch = LandCoverEmbeddingBranch(
                num_classes=lc_num_classes,
                embed_dim=lc_embed_dim,
                out_dim=lc_out,
            )

        # Optional 1 km static branch (e.g. travel time to cities)
        self.add_static_1km = add_static_1km
        if add_static_1km:
            self.static_1km_branch = StaticBranch(out_dim=static_1km_out, in_ch=static_1km_in_ch)

        # Output configuration
        self.output_size = output_size
        self.output_channels = output_channels
        self.decoder_channels = decoder_channels

        total_in = high_out + med_out + static_out + suit_out + zone_embed_dim
        if add_sm:
            total_in += sm_out
        if add_lc:
            total_in += lc_out
        if add_static_1km:
            total_in += static_1km_out
        H, W = output_size
        proj_pixels = decoder_channels * H * W
        self.fc = nn.Sequential(
            nn.Linear(total_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, proj_pixels),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Conv2d(decoder_channels, decoder_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(decoder_channels, output_channels, kernel_size=1)
        )

    def forward(self, x_high, x_med, x_static, x_suit, x_cond,
                x_sm=None, x_lc=None, x_static_1km=None):
        f_high   = self.high_branch(x_high)
        f_med    = self.med_branch(x_med)
        f_static = self.static_branch(x_static)
        f_suit   = self.suit_branch(x_suit)
        f_embed  = self.zone_branch(x_cond.long())

        parts = [f_high, f_med, f_static, f_suit, f_embed]
        if self.add_sm and x_sm is not None:
            parts.append(self.sm_branch(x_sm))
        if self.add_lc and x_lc is not None:
            parts.append(self.lc_branch(x_lc))
        if self.add_static_1km and x_static_1km is not None:
            parts.append(self.static_1km_branch(x_static_1km))

        fusion = torch.cat(parts, dim=1)

        out = self.fc(fusion)
        B = out.shape[0]
        H, W = self.output_size
        out = out.view(B, self.decoder_channels, H, W)
        out = self.decoder(out)
        return out
