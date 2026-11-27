import math
import torch

old = torch.tensor(-1.625434160232544, dtype=torch.float64)
advantage = 0.75
for initial_ratio in (1.0, 1.4):
    current = torch.nn.Parameter(old + math.log(initial_ratio))
    optimizer = torch.optim.SGD([current], lr=0.1)

    ratio = (current - old).exp()
    clipped_ratio = ratio.clamp(0.80, 1.28)
    loss = -torch.minimum(ratio * advantage, clipped_ratio * advantage)

    before = current.item()
    loss.backward()
    gradient = current.grad.item()
    optimizer.step()
    after = current.item()
    print(f"ratio={ratio.item():.4f} clip={clipped_ratio.item():.4f} "
          f"loss={loss.item():.6f} grad={gradient:+.6f} "
          f"logprob={before:.6f} → {after:.6f}")
