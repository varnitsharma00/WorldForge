
from typing import Dict, Optional, Tuple
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# DISCRETE ACTION VOCABULARY (BACKWARD COMPATIBILITY)
# ============================================================

ACTION_TO_ID: Dict[str, int] = {
    "MOVE_FORWARD": 0,
    "TURN_LEFT": 1,
    "TURN_RIGHT": 2,
    "PICK_OBJECT": 3,
}

ID_TO_ACTION: Dict[int, str] = {
    v: k for k, v in ACTION_TO_ID.items()
}


# ============================================================
# WAN 2.1 VAE LATENT STATISTICS
# ============================================================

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

    m = torch.tensor(
        mean, device=latents.device, dtype=latents.dtype
    ).view(1, 16, 1, 1, 1)

    s = torch.tensor(
        std, device=latents.device, dtype=latents.dtype
    ).view(1, 16, 1, 1, 1)

    return (latents - m) / s


def denormalize_latents(
    normalized_latents: torch.Tensor,
    mean: Tuple[float, ...] = tuple(WAN21_LATENTS_MEAN),
    std: Tuple[float, ...] = tuple(WAN21_LATENTS_STD),
) -> torch.Tensor:

    m = torch.tensor(
        mean, device=normalized_latents.device,
        dtype=normalized_latents.dtype
    ).view(1, 16, 1, 1, 1)

    s = torch.tensor(
        std, device=normalized_latents.device,
        dtype=normalized_latents.dtype
    ).view(1, 16, 1, 1, 1)

    return normalized_latents * s + m


# ============================================================
# TIMESTEP EMBEDDING
# ============================================================

class SinusoidalTimestepEmbedding(nn.Module):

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
            * torch.arange(
                half_dim,
                device=timesteps.device,
                dtype=torch.float32,
            )
            / max(half_dim, 1)
        )

        args = timesteps.float().unsqueeze(-1) * freqs.unsqueeze(0)

        emb = torch.cat(
            [torch.sin(args), torch.cos(args)],
            dim=-1,
        )

        if self.hidden_dim % 2 == 1:
            emb = F.pad(emb, (0, 1))

        return self.mlp(
            emb.to(dtype=self.mlp[0].weight.dtype)
        )


# ============================================================
# DIT TRANSFORMER BLOCK
# ============================================================

class DiTBlock(nn.Module):

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(
            hidden_dim,
            elementwise_affine=False,
            eps=1e-6,
        )

        self.attn = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            batch_first=True,
        )

        self.norm2 = nn.LayerNorm(
            hidden_dim,
            elementwise_affine=False,
            eps=1e-6,
        )

        mlp_hidden = int(hidden_dim * mlp_ratio)

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, hidden_dim),
        )

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 6 * hidden_dim),
        )

        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:

        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = self.adaLN_modulation(cond).chunk(6, dim=-1)

        h = (
            self.norm1(x)
            * (1.0 + scale_msa.unsqueeze(1))
            + shift_msa.unsqueeze(1)
        )

        attn_out, _ = self.attn(
            h, h, h, need_weights=False
        )

        x = x + gate_msa.unsqueeze(1) * attn_out

        h = (
            self.norm2(x)
            * (1.0 + scale_mlp.unsqueeze(1))
            + shift_mlp.unsqueeze(1)
        )

        x = x + gate_mlp.unsqueeze(1) * self.mlp(h)

        return x


# ============================================================
# ACTION-CONDITIONED DIFFUSION TRANSFORMER
# ============================================================

class ActionConditionedDiT(nn.Module):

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
        action_feature_dim: int = 18,
        action_group_count: int = 4,
    ):
        super().__init__()

        assert latent_size % patch_size == 0

        self.in_channels = in_channels
        self.latent_size = latent_size
        self.patch_size = patch_size
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions
        self.action_feature_dim = action_feature_dim
        self.action_group_count = action_group_count

        self.grid_size = latent_size // patch_size

        self.num_spatial_tokens = (
            self.grid_size * self.grid_size
        )

        self.patch_embed = nn.Conv2d(
            in_channels,
            hidden_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

        self.spatial_pos_embed = nn.Parameter(
            torch.zeros(
                1,
                self.num_spatial_tokens,
                hidden_dim,
            )
        )

        self.temporal_pos_embed = nn.Parameter(
            torch.zeros(
                1,
                max_temporal_len + 1,
                1,
                hidden_dim,
            )
        )

        # Original discrete action pathway
        self.action_embed = nn.Embedding(
            num_actions,
            hidden_dim,
        )

        # New continuous action pathway
        self.action_feature_encoder = nn.Sequential(
            nn.LayerNorm(action_feature_dim),
            nn.Linear(action_feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.timestep_embed = SinusoidalTimestepEmbedding(
            hidden_dim
        )

        self.blocks = nn.ModuleList(
            [
                DiTBlock(hidden_dim, num_heads)
                for _ in range(num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(
            hidden_dim,
            elementwise_affine=False,
            eps=1e-6,
        )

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
            "action_feature_dim": action_feature_dim,
            "action_group_count": action_group_count,
        }

    # --------------------------------------------------------
    # ACTION CONDITIONING
    # --------------------------------------------------------

    def encode_actions(
        self,
        action_ids: Optional[torch.Tensor],
        action_features: Optional[torch.Tensor],
        action_valid_mask: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
        camera_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        if action_features is not None:
            if action_ids is not None:
                raise ValueError("Provide action_ids or action_features, not both")

            expected_shape = (
                batch_size,
                self.action_group_count,
                self.action_feature_dim,
            )

            if action_features.ndim != 3 or tuple(action_features.shape) != expected_shape:
                raise ValueError(
                    f"Expected action_features shape {expected_shape}, "
                    f"got {tuple(action_features.shape)}"
                )

            if not torch.isfinite(action_features).all():
                raise ValueError("action_features must contain finite values")

            features = action_features.to(
                device=device,
                dtype=self.action_feature_encoder[1].weight.dtype,
            )

            if camera_valid_mask is not None:
                if self.action_feature_dim < 15:
                    raise ValueError(
                        "camera_valid_mask requires at least 15 action features"
                    )
                if camera_valid_mask.shape != features.shape[:2]:
                    raise ValueError(
                        "camera_valid_mask must have shape [B, G]"
                    )
                if camera_valid_mask.dtype != torch.bool:
                    raise ValueError(
                        "camera_valid_mask must have dtype torch.bool"
                    )

                camera_mask = camera_valid_mask.to(device=device)
                features = features.clone()
                features[..., 10:15] = (
                    features[..., 10:15]
                    * camera_mask.unsqueeze(-1).to(features.dtype)
                )

            encoded = self.action_feature_encoder(features)

            if action_valid_mask is None:
                mask = torch.ones(
                    features.shape[:2], device=device, dtype=torch.bool
                )
            else:
                if action_valid_mask.shape != features.shape[:2]:
                    raise ValueError("action_valid_mask must have shape [B, G]")
                if action_valid_mask.dtype != torch.bool:
                    raise ValueError("action_valid_mask must have dtype torch.bool")
                mask = action_valid_mask.to(device=device)

            mask_float = mask.unsqueeze(-1).to(encoded.dtype)
            denominator = mask_float.sum(dim=1).clamp(min=1.0)

            return (encoded * mask_float).sum(dim=1) / denominator

        if action_valid_mask is not None:
            raise ValueError("action_valid_mask requires action_features")
        if camera_valid_mask is not None:
            raise ValueError("camera_valid_mask requires action_features")

        if action_ids is not None:
            if action_ids.shape != (batch_size,):
                raise ValueError(f"Expected action_ids shape ({batch_size},)")
            if action_ids.dtype != torch.long:
                raise ValueError("action_ids must have dtype torch.long")
            if torch.any(action_ids < 0) or torch.any(action_ids >= self.num_actions):
                raise ValueError(
                    f"Action IDs must be in range [0, {self.num_actions - 1}]"
                )
            return self.action_embed(action_ids.to(device=device))

        raise ValueError("Provide either action_ids or action_features")

    # --------------------------------------------------------
    # FORWARD
    # --------------------------------------------------------

    def forward(
        self,
        noisy_target: torch.Tensor,
        latent_history: torch.Tensor,
        action_ids: Optional[torch.Tensor],
        timesteps: torch.Tensor,
        action_features: Optional[torch.Tensor] = None,
        action_valid_mask: Optional[torch.Tensor] = None,
        camera_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if latent_history.ndim != 5:
            raise ValueError("latent_history must have shape [B, C, T, H, W]")

        b, c, t_lat, h, w = latent_history.shape

        if c != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {c}")
        if h != self.latent_size or w != self.latent_size:
            raise ValueError(
                f"Expected {self.latent_size}x{self.latent_size}, got {h}x{w}"
            )
        if t_lat < 1:
            raise ValueError("latent_history must contain at least one frame")
        if noisy_target.shape != (b, c, 1, h, w):
            raise ValueError("noisy_target must have shape [B, C, 1, H, W]")
        if t_lat + 1 > self.temporal_pos_embed.shape[1]:
            raise ValueError(f"T_lat={t_lat} exceeds configured maximum")
        if timesteps.shape != (b,):
            raise ValueError(
                f"Expected timesteps shape ({b},), got {tuple(timesteps.shape)}"
            )
        if not torch.isfinite(timesteps).all():
            raise ValueError("timesteps must contain only finite values")
        if torch.any(timesteps < 0) or torch.any(timesteps > 1000):
            raise ValueError("timesteps must be in the range [0, 1000]")

        action_condition = self.encode_actions(
            action_ids=action_ids,
            action_features=action_features,
            action_valid_mask=action_valid_mask,
            batch_size=b,
            device=latent_history.device,
            camera_valid_mask=camera_valid_mask,
        )

        time_condition = self.timestep_embed(timesteps)

        cond = action_condition + time_condition

        seq = torch.cat(
            [latent_history, noisy_target],
            dim=2,
        )

        total_t = t_lat + 1

        seq_flat = (
            seq.permute(0, 2, 1, 3, 4)
            .reshape(b * total_t, c, h, w)
        )

        tokens = self.patch_embed(seq_flat)

        tokens = tokens.flatten(2).transpose(1, 2)

        tokens = tokens.view(
            b,
            total_t,
            self.num_spatial_tokens,
            self.hidden_dim,
        )

        tokens = (
            tokens
            + self.spatial_pos_embed.unsqueeze(1)
            + self.temporal_pos_embed[:, :total_t]
        )

        tokens = tokens.reshape(
            b,
            total_t * self.num_spatial_tokens,
            self.hidden_dim,
        )

        for block in self.blocks:
            tokens = block(tokens, cond)

        target_tokens = tokens[
            :, -self.num_spatial_tokens:, :
        ]

        shift, scale = self.final_adaLN(cond).chunk(
            2, dim=-1
        )

        target_tokens = (
            self.final_norm(target_tokens)
            * (1.0 + scale.unsqueeze(1))
            + shift.unsqueeze(1)
        )

        target_tokens = target_tokens.transpose(
            1, 2
        ).view(
            b,
            self.hidden_dim,
            self.grid_size,
            self.grid_size,
        )

        output = self.unpatchify(target_tokens).unsqueeze(2)

        return output

    # --------------------------------------------------------
    # CHECKPOINT METHODS
    # --------------------------------------------------------

    def save_checkpoint(self, path: str) -> None:

        torch.save(
            {
                "config": self.config,
                "state_dict": self.state_dict(),
            },
            path,
        )

    @classmethod
    def load_checkpoint(
        cls,
        path: Optional[str] = None,
        device: str = "cpu",
        **override_kwargs,
    ) -> "ActionConditionedDiT":

        if path is None:
            model = cls(**override_kwargs)
            return model.to(device).eval()

        checkpoint = torch.load(
            path,
            map_location=device,
            weights_only=True,
        )

        config = {
            **checkpoint.get("config", {}),
            **override_kwargs,
        }

        model = cls(**config)

        model.load_state_dict(
            checkpoint["state_dict"]
        )

        return model.to(device).eval()


# ============================================================
# NEXT LATENT PREDICTION
# ============================================================

@torch.no_grad()
def predict_next_latent(
    model: ActionConditionedDiT,
    latent_history: torch.Tensor,
    action_ids: Optional[torch.Tensor] = None,
    denoising_steps: int = 4,
    normalize_input: bool = False,
    denormalize_output: bool = False,
    generator: Optional[torch.Generator] = None,
    action_features: Optional[torch.Tensor] = None,
    action_valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    history = latent_history.to(
        device=device,
        dtype=dtype,
    )

    if normalize_input:
        history = normalize_latents(history)

    b, c, _, h, w = history.shape

    x = torch.randn(
        (b, c, 1, h, w),
        device=device,
        dtype=dtype,
        generator=generator,
    )

    steps = max(denoising_steps, 1)
    dt = 1.0 / steps

    if action_features is not None:
        action_features = action_features.to(device=device)

    if action_valid_mask is not None:
        action_valid_mask = action_valid_mask.to(device=device)

    if action_ids is not None:
        action_ids = action_ids.to(
            device=device,
            dtype=torch.long,
        )

    for step in range(steps):

        t_value = 1.0 - step * dt

        timesteps = torch.full(
            (b,),
            t_value,
            device=device,
            dtype=dtype,
        )

        prediction = model(
            noisy_target=x,
            latent_history=history,
            action_ids=action_ids,
            timesteps=timesteps,
            action_features=action_features,
            action_valid_mask=action_valid_mask,
        )

        x = x - dt * prediction

    if denormalize_output:
        x = denormalize_latents(x)

    return x


# ============================================================
# BASIC MODEL TEST
# ============================================================

if __name__ == "__main__":

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("WorldForge DiT validation")
    print("Device:", device)

    model = ActionConditionedDiT().to(device).eval()

    batch_size = 2

    history = torch.randn(
        batch_size, 16, 4, 32, 32,
        device=device,
    )

    target = torch.randn(
        batch_size, 16, 1, 32, 32,
        device=device,
    )

    timesteps = torch.rand(
        batch_size,
        device=device,
    )

    # Original discrete pathway
    discrete_actions = torch.tensor(
        [
            ACTION_TO_ID["MOVE_FORWARD"],
            ACTION_TO_ID["TURN_LEFT"],
        ],
        dtype=torch.long,
        device=device,
    )

    discrete_output = model(
        target,
        history,
        discrete_actions,
        timesteps,
    )

    assert discrete_output.shape == (
        batch_size, 16, 1, 32, 32
    )

    # New continuous pathway
    continuous_actions = torch.randn(
        batch_size, 4, 18,
        device=device,
    )

    valid_mask = torch.tensor(
        [
            [True, True, True, True],
            [True, True, True, True],
        ],
        dtype=torch.bool,
        device=device,
    )

    continuous_output = model(
        target,
        history,
        None,
        timesteps,
        action_features=continuous_actions,
        action_valid_mask=valid_mask,
    )

    assert continuous_output.shape == (
        batch_size, 16, 1, 32, 32
    )

    # Prediction helper with continuous actions
    predicted = predict_next_latent(
        model,
        history,
        action_features=continuous_actions,
        action_valid_mask=valid_mask,
        denoising_steps=2,
    )

    assert predicted.shape == (
        batch_size, 16, 1, 32, 32
    )

    print("Discrete output:", tuple(discrete_output.shape))
    print("Continuous output:", tuple(continuous_output.shape))
    print("Prediction output:", tuple(predicted.shape))
    print("All basic model tests passed!")
