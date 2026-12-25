import torch
from torch.nn.utils.rnn import pad_sequence


class FrozenLLM:
    def __init__(self, path, device="cuda"):
        from transformers import AutoModelForCausalLM

        self.device = device
        self.llm = (
            AutoModelForCausalLM.from_pretrained(
                path,
                dtype=torch.bfloat16,
                local_files_only=True,
                attn_implementation="sdpa",
            )
            .to(device)
            .eval()
            .requires_grad_(False)
        )

    def entropy(self, states):
        pieces = []
        for segment in states.split(128):
            logits = self.llm.lm_head(segment).float()
            pieces.append(torch.logsumexp(logits, dim=-1) - (logits.softmax(-1) * logits).sum(-1))
        return torch.cat(pieces)

    @torch.inference_mode()
    def extract(self, sequences):
        lengths = list(map(len, sequences))
        tokens = pad_sequence(
            [torch.as_tensor(ids, dtype=torch.long) for ids in sequences],
            batch_first=True,
            padding_value=0,
        ).to(self.device)
        states = self.llm.model(input_ids=tokens, use_cache=False).last_hidden_state
        packed = torch.cat([row[:n] for row, n in zip(states, lengths, strict=True)])
        entropy = self.entropy(packed)
        if not torch.isfinite(entropy).all():
            raise ValueError("Nonfinite token entropy")
        return packed.cpu(), entropy.cpu()
