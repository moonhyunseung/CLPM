import torch
from torch.optim import Optimizer

class CLPMDEC(Optimizer):
    r"""
    Cohomological Lock Parameter Manifold (CLPM) Optimizer via Discrete Exterior Calculus.
    
    Applies a topological constraint (1D chain complex) to parameter updates to 
    resist Catastrophic Forgetting in continual learning scenarios.
    """
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        a: float = 0.5,
        b: float = 1.0,
        lam: float = 1.0,
        weight_decay: float = 1e-4,
    ):
        if lr <= 0.0:
            raise ValueError(f"Invalid lr: {lr}")
            
        defaults = dict(lr=lr, a=a, b=b, lam=lam, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @staticmethod
    def d0_chain(x_flat: torch.Tensor) -> torch.Tensor:
        """Discrete exterior derivative (d0) on a 1D chain."""
        if x_flat.numel() <= 1:
            return torch.empty(0, device=x_flat.device, dtype=x_flat.dtype)
        return x_flat[1:] - x_flat[:-1]

    @staticmethod
    def delta1_chain(m_flat: torch.Tensor, n_vertices: int) -> torch.Tensor:
        """Discrete codifferential (delta1) computing the divergence flux."""
        out = torch.zeros(n_vertices, device=m_flat.device, dtype=m_flat.dtype)
        if m_flat.numel() == 0:
            return out
        out[0] = -m_flat[0]
        out[-1] = m_flat[-1]
        if n_vertices > 2:
            out[1:-1] = m_flat[:-1] - m_flat[1:]
        return out

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr, a, b = group["lr"], group["a"], group["b"]
            lam, weight_decay = group["lam"], group["weight_decay"]
            damp = 1.0 + lr * b

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                
                if weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)

                state = self.state[p]
                g_flat = grad.view(-1)
                n = g_flat.numel()

                if len(state) == 0:
                    state["memory"] = torch.zeros(max(n - 1, 0), device=p.device, dtype=p.dtype)

                m = state["memory"]

                # Memory update via d0
                edge_grad = self.d0_chain(g_flat)
                if m.numel() > 0:
                    m.mul_(1.0 / damp).add_(edge_grad, alpha=(lr * a) / damp)
                    topo_force = self.delta1_chain(m, n).view_as(p)
                else:
                    topo_force = torch.zeros_like(p)

                # Parameter update with topological anchor
                p.add_(grad + lam * topo_force, alpha=-lr)

        return loss
