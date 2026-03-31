from dataclasses import dataclass

@dataclass
class ModelConfig:
    model_name: str = "microsoft/DialoGPT-medium"
    max_new_tokens: int = 200
    max_history_turns: int = 5        # how many conversation turns to remember
    temperature: float = 0.7          # creativity: lower = more focused, higher = more random
    top_p: float = 0.9                # nucleus sampling: keeps top 90% probability mass
    top_k: int = 50                   # limits vocab to top 50 tokens at each step
    do_sample: bool = True            # if False, always picks highest prob token (greedy)
    pad_token_id: int = 50256 #DialoGPT uses the EOS token as padding

config=ModelConfig()