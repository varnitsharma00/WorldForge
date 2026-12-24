import torch
from models.dit.dit_model import ActionConditionedDiT

torch.manual_seed(42)

model = ActionConditionedDiT()
model.train()

latent_history = torch.randn(1, 16, 4, 32, 32)
noisy_target = torch.randn(1, 16, 1, 32, 32)
action_features = torch.randn(1, 4, 18)
action_ids = None
valid_mask = torch.tensor([[True, True, True, True]])
timesteps = torch.tensor([10])

prediction = model(
    noisy_target=noisy_target,
    latent_history=latent_history,
    action_ids=action_ids,
    timesteps=timesteps,
    action_features=action_features,
    action_valid_mask=valid_mask,
)

target = torch.randn_like(prediction)
loss = torch.nn.functional.mse_loss(prediction, target)
loss.backward()

grads = [
    p.grad for p in model.parameters()
    if p.grad is not None
]

assert grads, "No gradients were produced"
assert all(torch.isfinite(g).all() for g in grads), "Non-finite gradients"

print("Loss:", loss.item())
print("Parameters with gradients:", len(grads))
print("All gradients finite: YES")
print("BACKWARD TEST PASSED")
