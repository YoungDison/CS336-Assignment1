import torch
import math
import numpy as np

def cross_entropy(pred, label):
    # pred:[batch, vocab_size] before softmax; label:[batch]
    label = label.unsqueeze(-1)
    pred_max = torch.max(pred, dim=-1, keepdim=True).values
    pred_norm= pred-pred_max
    sum_of_exp = torch.sum(torch.exp(pred_norm), dim=-1, keepdim=True)
    gather_values = torch.gather(pred_norm, -1, label)
    value = -gather_values + torch.log(sum_of_exp)
    b, s = pred.shape[0], pred.shape[1]
    return torch.sum(value)/b


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr, weight_decay, betas, eps=1e-8):
        defaults = {"lr": lr, "weight_decay":weight_decay, "betas":betas, "eps": eps}
        super().__init__(params, defaults)
    def step(self, closure = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr, weight_decay, betas, eps = group["lr"], group["weight_decay"], group["betas"], group["eps"]
            beta1, beta2 = betas
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.data
                state = self.state[p]
                m = state.get("m", 0)
                m = beta1*m + (1-beta1)*grad
                state["m"] = m
                v = state.get("v", 0)
                v = beta2 * v + (1 - beta2) * grad**2
                state["v"] = v
                t = state.get("t", 1)
                state["t"] = t + 1
                alpha_t = lr * math.sqrt(1-beta2**t) / (1-beta1**t)
                data = p.data
                data = data- alpha_t * m / (torch.sqrt(v)+eps)
                data = data - lr * weight_decay * data
                p.data = data
        return loss

def cosine_learning_rate(it, max_learning_rate, min_learning_rate, warmup_iters, cosine_cycle_iters):
    if it < warmup_iters:
        return it / warmup_iters * max_learning_rate
    elif warmup_iters <= it and it <= cosine_cycle_iters:
        cos_value = math.cos((it-warmup_iters)/(cosine_cycle_iters-warmup_iters)*math.pi)
        return min_learning_rate + 1/2 * (1 + cos_value) * (max_learning_rate - min_learning_rate)
    else:
        return min_learning_rate
    
def gradient_clipping(params, M):
    total_norm_sq = 0.0
    for p in params:
        if p.grad is not None:
            total_norm_sq += torch.sum(p.grad.data**2)
    l2_norm = torch.sqrt(total_norm_sq)
    if l2_norm > M:
        scale_factor = M / (l2_norm + 1e-6)
        for p in params:
            if p.grad is not None:
                p.grad.data.mul_(scale_factor)

def data_load(token_seqs, batch_size, context_length, device):
    token_lens = len(token_seqs)
    end_idx = token_lens - context_length - 1
    input_idx = np.random.randint(0, end_idx+1, batch_size)
    inputs = torch.Tensor(np.array([token_seqs[k:k+context_length] for k in input_idx]), device=device)
    output_idx = 1 + input_idx
    outputs = torch.Tensor(np.array([token_seqs[k:k+context_length] for k in output_idx]), device=device)
    return inputs, outputs

def save_checkpoint(model, optimizer, iteration, out):
    dit = {"model_state" : model.state_dict(), "optimizer_state": optimizer.state_dict(), "iteration": iteration}
    torch.save(dit, out)

def load_checkpoint(src, model, optimizer):
    dit = torch.load(src)
    model.load_state_dict(dit["model_state"])
    optimizer.load_state_dict(dit["optimizer_state"])
    return dit["iteration"]
