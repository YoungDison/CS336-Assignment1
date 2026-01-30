import torch


def decoding(prompt, model, end_token_id, max_generated_token, temperature, token_to_bytes, top_p_threshold):
    # prompt with shape [1,length]
    output = ""
    current_tokens = prompt
    for i in range(max_generated_token):
        with torch.no_grad():
            logits = model(current_tokens)
            last_logits = logits[0,-1,:] / temperature
            last_logits = torch.exp(last_logits - torch.max(last_logits).values)
            distribution = last_logits / torch.sum(last_logits)
            values, indices = torch.sort(distribution, descending=True)
            total_p = 0
            end_idx = 0
            for j in range(len(values)):
                total_p += values[j]
                end_idx = j
                if total_p >= top_p_threshold:
                    break
            values, indices = values[:end_idx+1], indices[:end_idx+1]
            next_token = indices[torch.multinomial(values, num_samples=1)].view(1,1)
            next_string = token_to_bytes[next_token.item()].decode("utf-8")
            output += next_string
            if next_token.item() == end_token_id:
                break
            current_tokens = torch.concat((current_tokens, next_token.to(prompt.device)), dim=-1)
    return output


