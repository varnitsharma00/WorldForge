"""
WorldForge — Member 2: Action-Conditioned Diffusion Transformer (DiT) Stub
Compatible with Wan 2.1 3D Causal VAE latents: [B, 16, T_lat, 32, 32]

Requirements:
- Python >= 3.10
- torch >= 2.1.0
"""

from typing import Dict, Optional, Tuple
import math
import torch
import torch.nn as nn


# Shared Action Vocabulary (extensible)
ACTION_TO_ID: Dict[str, int] = {
    "MOVE_FORWARD": 0,
    "TURN_LEFT": 1,
    "TURN_RIGHT": 2,
    "PICK_OBJECT": 3,
}
ID_TO_ACTION: Dict[int, str] = {v: k for k, v in ACTION_TO_ID.items()}

# Exact Wan 2.1 VAE 16-channel statistics provided by Member 1
WAN21_LATENTS_MEAN = [
    -0.7571, -0.7089, -0.9113, 0.1075,
    -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632,
    -0.1922, -0.9497, 0.2503, -0.2921,
]

WAN21_LATENTS_STD = [
    2.8184, 1.4541, 2.3275, 2.6558,
    1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579,
    1.6382, 1.1253, 2.8251, 1.9160,
]


def normalize_latents(
    latents: torch.Tensor,
    mean: Tuple[float, ...] = tuple(WAN21_LATENTS_MEAN),
    std: Tuple[float, ...] = tuple(WAN21_LATENTS_STD),
) -> torch.Tensor:
    """Normalize raw VAE latents [B, 16, T, H, W] using per-channel mean and std."""
    m = torch.tensor(mean, device=latents.device, dtype=latents.dtype).view(1, 16, 1, 1, 1)
    s = torch.tensor(std, device=latents.device, dtype=latents.dtype).view(1, 16, 1, 1, 1)
    return (latents - m) / s


def denormalize_latents(
    normalized_latents: torch.Tensor,
    mean: Tuple[float, ...] = tuple(WAN21_LATENTS_MEAN),
    std: Tuple[float, ...] = tuple(WAN21_LATENTS_STD),
) -> torch.Tensor:
    """Inverse normalization before passing latents to vae.decode()."""
    m = torch.tensor(mean, device=normalized_latents.device, dtype=normalized_latents.dtype).view(1, 16, 1, 1, 1)
    s = torch.tensor(std, device=normalized_latents.device, dtype=normalized_latents.dtype).view(1, 16, 1, 1, 1)
    return normalized_latents * s + m


class SinusoidalTimestepEmbedding(nn.Module):
    """Maps scalar diffusion/flow timesteps [B] into dense conditioning vectors [B, hidden_dim]."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half_dim = self.hidden_dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half_dim, device=timesteps.device, dtype=torch.float32)
            / max(half_dim, 1)
        )
        args = timesteps.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.hidden_dim % 2 == 1:
            emb = torch.nn.functional.pad(emb, (0, 1))
        return self.mlp(emb.to(dtype=self.mlp[0].weight.dtype))


class DiTBlock(nn.Module):
    """Transformer block modulated by combined action + timestep conditioning (adaLN-Zero style)."""

    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)

        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, hidden_dim),
        )
        # Predicts (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 6 * hidden_dim),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(cond).chunk(6, dim=-1)
        )

        h = self.norm1(x) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate_msa.unsqueeze(1) * attn_out

        h = self.norm2(x) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h)
        return x


class ActionConditionedDiT(nn.Module):
    """
    Action-Conditioned Diffusion Transformer operating on 3D VAE latents.
    Accepts arbitrary T_lat history length and predicts the next latent frame [B, C, 1, H_lat, W_lat].
    """

    def __init__(
        self,
        in_channels: int = 16,
        latent_size: int = 32,
        patch_size: int = 2,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        num_actions: int = 4,
        max_temporal_len: int = 16,
    ):
        super().__init__()
        assert latent_size % patch_size == 0, "latent_size must be divisible by patch_size"

        self.in_channels = in_channels
        self.latent_size = latent_size
        self.patch_size = patch_size
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions
        self.grid_size = latent_size // patch_size
        self.num_spatial_tokens = self.grid_size * self.grid_size

        # Concatenate noisy target latent [B, C, 1, H, W] with temporal-pooled history context [B, C, 1, H, W]
        # plus per-frame history tokens so arbitrary T_lat is supported cleanly
        self.patch_embed = nn.Conv2d(
            in_channels,
            hidden_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

        self.spatial_pos_embed = nn.Parameter(
            torch.zeros(1, self.num_spatial_tokens, hidden_dim)
        )
        # Index 0..max_temporal_len-1 for history frames, last index for target frame
        self.temporal_pos_embed = nn.Parameter(
            torch.zeros(1, max_temporal_len + 1, 1, hidden_dim)
        )

        self.action_embed = nn.Embedding(num_actions, hidden_dim)
        self.timestep_embed = SinusoidalTimestepEmbedding(hidden_dim)

        self.blocks = nn.ModuleList(
            [DiTBlock(hidden_dim, num_heads) for _ in range(num_layers)]
        )

        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim),
        )
        self.unpatchify = nn.ConvTranspose2d(
            hidden_dim,
            in_channels,
            kernel_size=patch_size,
            stride=patch_size,
        )

        self.config = {
            "in_channels": in_channels,
            "latent_size": latent_size,
            "patch_size": patch_size,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "num_actions": num_actions,
            "max_temporal_len": max_temporal_len,
        }

    def forward(
        self,
        noisy_target: torch.Tensor,
        latent_history: torch.Tensor,
        action_ids: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """
        Single denoising forward pass.

        Args:
            noisy_target:   [B, C, 1, H_lat, W_lat] noisy next latent
            latent_history: [B, C, T_lat, H_lat, W_lat] normalized past latents (T_lat configurable)
            action_ids:     [B] int64 tensor of discrete action IDs
            timesteps:      [B] float/int tensor of diffusion timesteps in [0, 1] or [0, 1000]

        Returns:
            predicted_noise_or_velocity: [B, C, 1, H_lat, W_lat]
        """
        b, c, t_lat, h, w = latent_history.shape
        assert c == self.in_channels, f"Expected {self.in_channels} channels, got {c}"
        assert h == self.latent_size and w == self.latent_size, (
            f"Expected spatial size {self.latent_size}x{self.latent_size}, got {h}x{w}"
        )
        assert t_lat + 1 <= self.temporal_pos_embed.shape[1], (
            f"T_lat={t_lat} exceeds max_temporal_len={self.temporal_pos_embed.shape[1] - 1}"
        )

        # Validate noisy target dimensions
        if noisy_target.ndim != 5:
            raise ValueError(
                f"noisy_target must be 5D [B, C, 1, H, W], got {noisy_target.ndim}D"
            )

        expected_target_shape = (
            b, self.in_channels, 1, self.latent_size, self.latent_size
        )

        if noisy_target.shape != expected_target_shape:
            raise ValueError(
                f"Expected noisy_target shape {expected_target_shape}, "
                f"got {tuple(noisy_target.shape)}"
            )

        # Validate diffusion timesteps
        if timesteps.shape != (b,):
            raise ValueError(
                f"Expected timesteps shape ({b},), got {tuple(timesteps.shape)}"
            )

        if not torch.isfinite(timesteps).all():
            raise ValueError("timesteps must contain only finite values")

        if torch.any(timesteps < 0) or torch.any(timesteps > 1000):
            raise ValueError("timesteps must be in the range [0, 1000]")

        # Combine history + noisy target along time: [B, C, T_lat + 1, H, W]
        seq = torch.cat([latent_history, noisy_target], dim=2)
        total_t = t_lat + 1

        # Flatten batch and time for 2D patch embedding: [B * total_t, C, H, W]
        seq_flat = seq.permute(0, 2, 1, 3, 4).reshape(b * total_t, c, h, w)
        tokens = self.patch_embed(seq_flat)  # [B * total_t, D, grid, grid]
        tokens = tokens.flatten(2).transpose(1, 2)  # [B * total_t, N_spatial, D]
        tokens = tokens.view(b, total_t, self.num_spatial_tokens, self.hidden_dim)

        # Add spatial + temporal positional embeddings
        tokens = tokens + self.spatial_pos_embed.unsqueeze(1) + self.temporal_pos_embed[:, :total_t]
        tokens = tokens.reshape(b, total_t * self.num_spatial_tokens, self.hidden_dim)

        # Validate action IDs before embedding lookup
        if action_ids.dtype != torch.long:
            raise ValueError("action_ids must have dtype torch.long")

        if action_ids.shape != (b,):
            raise ValueError(
                f"Expected action_ids shape ({b},), got {tuple(action_ids.shape)}"
            )

        if torch.any(action_ids < 0) or torch.any(action_ids >= self.num_actions):
            raise ValueError(
                f"Action IDs must be in range [0, {self.num_actions - 1}]"
            )

        # Conditioning vector = action embedding + timestep embedding
        cond = self.action_embed(action_ids) + self.timestep_embed(timesteps)

        for block in self.blocks:
            tokens = block(tokens, cond)

        # Extract only the tokens corresponding to the predicted next frame (last temporal slot)
        target_tokens = tokens[:, -self.num_spatial_tokens :, :]
        shift, scale = self.final_adaLN(cond).chunk(2, dim=-1)
        target_tokens = self.final_norm(target_tokens) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

        # Reshape tokens back to [B, C, 1, H_lat, W_lat]
        target_tokens = target_tokens.transpose(1, 2).view(
            b, self.hidden_dim, self.grid_size, self.grid_size
        )
        out = self.unpatchify(target_tokens).unsqueeze(2)
        return out

    def save_checkpoint(self, path: str) -> None:
        torch.save({"config": self.config, "state_dict": self.state_dict()}, path)

    @classmethod
    def load_checkpoint(
        cls,
        path: Optional[str] = None,
        device: str = "cpu",
        **override_kwargs,
    ) -> "ActionConditionedDiT":
        """
        Loads a model checkpoint if `path` is provided; otherwise initializes a fresh model
        (useful for backend integration before trained weights are ready).
        """
        if path is None:
            model = cls(**override_kwargs)
            return model.to(device).eval()

        ckpt = torch.load(path, map_location=device)
        config = {**ckpt.get("config", {}), **override_kwargs}
        model = cls(**config)
        model.load_state_dict(ckpt["state_dict"])
        return model.to(device).eval()


@torch.no_grad()
def predict_next_latent(
    model: ActionConditionedDiT,
    latent_history: torch.Tensor,
    action_ids: torch.Tensor,
    denoising_steps: int = 4,
    normalize_input: bool = False,
    denormalize_output: bool = False,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Autoregressive inference helper: predicts the next latent frame [B, 16, 1, 32, 32]
    conditioned on previous latent frames [B, 16, T_lat, 32, 32] and discrete action IDs [B].

    Args:
        model:              Initialized ActionConditionedDiT instance
        latent_history:     [B, 16, T_lat, 32, 32] (e.g., [B, 16, 2, 32, 32])
        action_ids:         [B] int64 tensor of action IDs
        denoising_steps:    Number of iterative denoising steps (default 4 for low latency)
        normalize_input:    Set True if passing raw unnormalized VAE latents
        denormalize_output: Set True if returning raw latents ready for vae.decode()
        generator:          Optional torch.Generator for deterministic sampling

    Returns:
        next_latent: [B, 16, 1, 32, 32]
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    history = latent_history.to(device=device, dtype=dtype)
    actions = action_ids.to(device=device, dtype=torch.long)

    if normalize_input:
        history = normalize_latents(history)

    b, c, _, h, w = history.shape
    x = torch.randn((b, c, 1, h, w), device=device, dtype=dtype, generator=generator)

    # Simple few-step Euler/DDIM-style denoising schedule (placeholder until trained distillation)
    dt = 1.0 / max(denoising_steps, 1)
    for step in range(denoising_steps):
        t_val = 1.0 - step * dt
        timesteps = torch.full((b,), t_val, device=device, dtype=dtype)
        pred = model(x, history, actions, timesteps)
        x = x - dt * pred

    if denormalize_output:
        x = denormalize_latents(x)

    return x


if __name__ == "__main__":
    # Dummy inference + shape validation test (works on CPU or CUDA)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running WorldForge DiT stub validation on device: {device}")

    model = ActionConditionedDiT.load_checkpoint(path=None, device=device)

    # Verified 5-frame Wan 2.1 VAE latent shape: [B, 16, 2, 32, 32]
    batch_size = 2
    dummy_latent_history = torch.randn(batch_size, 16, 2, 32, 32, device=device)
    dummy_actions = torch.tensor(
        [ACTION_TO_ID["MOVE_FORWARD"], ACTION_TO_ID["TURN_LEFT"]],
        dtype=torch.long,
        device=device,
    )

    next_latent = predict_next_latent(
        model=model,
        latent_history=dummy_latent_history,
        action_ids=dummy_actions,
        denoising_steps=4,
        normalize_input=False,
        denormalize_output=False,
    )

    assert dummy_latent_history.shape == (batch_size, 16, 2, 32, 32)
    assert next_latent.shape == (batch_size, 16, 1, 32, 32), (
        f"Unexpected output shape: {next_latent.shape}"
    )

    # Also verify arbitrary T_lat (e.g., T_lat = 4) works seamlessly
    dummy_longer_history = torch.randn(batch_size, 16, 4, 32, 32, device=device)
    next_latent_longer = predict_next_latent(model, dummy_longer_history, dummy_actions)
    assert next_latent_longer.shape == (batch_size, 16, 1, 32, 32)

    print("Input shape :", tuple(dummy_latent_history.shape))
    print("Action IDs  :", dummy_actions.tolist())
    print("Output shape:", tuple(next_latent.shape))
    print("Validation passed!")
