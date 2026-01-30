from cs336_basics import bpe, tokenizer, basics, transformer_block, training_transformer
import numpy as np
import torch
from einops import rearrange
import wandb
import time


config = {
    "batchsize": 32,
    "num_layers": 6,
    "context_length": 256
}

wandb.init(
    project="cs336-transformer",
    name="run-v1-baseline",
    config=config
)

def training_loop(token_path, batchsize, context_len, vocab_size, d_model, num_layers, num_heads, rope_theta, context_length, d_ff, \
                  max_learning_rate, min_learning_rate, warmup_iters, cosine_iters, total_iters, weight_decay, betas, gradient_clip_M, \
                    checkpoint_path, device=torch.device('cpu'), ):
    token_seqs = np.load(token_path, mmap_mode='r')
    model = transformer_block.transformer_lm(vocab_size, d_model, num_layers, num_heads, rope_theta, context_length, d_ff).to(device=device)
    optimizer = training_transformer.AdamW(model.parameters(), lr, weight_decay, betas)

    for i in range(total_iters):
        start_time = time.time()
        inputs, labels = training_transformer.data_load(token_seqs, batchsize, context_len, device)
        lr = training_transformer.cosine_learning_rate(i, max_learning_rate, min_learning_rate, warmup_iters, cosine_iters)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad()
        outputs = model(inputs)
        outputs = outputs.view(-1, vocab_size)
        labels = labels.view(-1)
        loss = training_transformer.cross_entropy(outputs, labels)
        loss.backward()
        training_transformer.gradient_clipping(model.parameters(), gradient_clip_M)
        optimizer.step()
        print(f"Epoch {i}, Training Loss: {loss}")
        end_time = time.time()
        if i % 10 == 0:
            wandb.log({
                "train/loss": loss,
                "train/lr": lr,
                "train/ms_per_step": end_time - start_time
            })

    training_transformer.save_checkpoint(model, optimizer, total_iters, checkpoint_path)


wandb.finish()

