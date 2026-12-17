

# WorldForge ML Integration Contract



## 1. VAE Latent Configuration



- VAE: Wan 2.1

- Latent channels: 16

- Latent spatial dimensions: 32 x 32

- Tensor layout: [B, C, T, H, W]

- Prototype latent history: [B, 16, 2, 32, 32]

- Expected predicted output: [B, 16, 1, 32, 32]



## 2. Action ID Mapping



| Action | ID |

|---|---:|

| MOVE_FORWARD | 0 |

| TURN_LEFT | 1 |

| TURN_RIGHT | 2 |

| PICK_OBJECT | 3 |



## 3. DiT Model Interface



Model initialization:



ActionConditionedDiT(

    in_channels=16,

    latent_size=32,

    patch_size=2,

    hidden_dim=256,

    num_layers=4,

    num_heads=4,

    num_actions=4

)



Checkpoint loading:



ActionConditionedDiT.load_checkpoint(path, device="cpu")



Prediction function:



predict_next_latent(

    model,

    latent_history,

    action_ids,

    denoising_steps=4,

    normalize_input=False,

    denormalize_output=False

)



## 4. Input Specifications



- latent_history: FloatTensor [B, 16, T_lat, 32, 32]

- action_ids: LongTensor [B]

- T_lat: Configurable latent history length

- Supported action IDs: 0, 1, 2, 3



## 5. Expected Output



- Predicted next latent: FloatTensor

- Expected shape: [B, 16, 1, 32, 32]



## 6. Dependencies



- PyTorch >= 2.1.0



## 7. Latent Normalization



The backend includes latent normalization and denormalization

utilities using the exact Wan 2.1 VAE latents_mean and

latents_std values supplied by the VAE team member.



Normalization must be applied consistently between the VAE

and DiT components.



The normalize_input and denormalize_output options must be

configured carefully to avoid duplicate normalization.



## 8. Integration Status



- VAE latent normalization utilities implemented.

- Four backend action types implemented.

- Action-to-ID mapping implemented and tested.

- DiT interface confirmed by the model development team.

- Actual DiT implementation awaiting code delivery.

- FastAPI inference integration pending.

- End-to-end inference testing pending.
