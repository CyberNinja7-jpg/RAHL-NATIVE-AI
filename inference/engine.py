import torch
from pathlib import Path

from neural_network.config import config
from neural_network.model import RAHLModel

from tokenizer.tokenizer import RAHLTokenizer
from tokenizer.serialization import load_tokenizer
from tokenizer.special_tokens import (
    BOS_TOKEN,
    EOS_TOKEN,
    SPECIAL_TOKEN_IDS
)


class RAHLInference:
    """Generate responses using the trained RAHL Native AI model."""

    def __init__(
        self,
        model_path="checkpoints/best.pt",
        tokenizer_path="tokenizer/rahl_tokenizer.json"
    ):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.tokenizer = RAHLTokenizer()

        load_tokenizer(
            self.tokenizer,
            tokenizer_path
        )

        config.VOCAB_SIZE = self.tokenizer.vocab_size

        self.model = RAHLModel().to(self.device)

        checkpoint_path = Path(model_path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"RAHL model checkpoint not found: {model_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

    @torch.no_grad()
    def generate(
        self,
        prompt,
        max_new_tokens=100,
        temperature=0.8,
        code_mode=False
    ):
        """Generate a response from a text prompt."""

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive.")

        if temperature <= 0:
            raise ValueError("Temperature must be positive.")

        token_ids = self.tokenizer.encode(
            prompt,
            add_special_tokens=False,
            code_mode=code_mode
        )

        token_ids.insert(
            0,
            SPECIAL_TOKEN_IDS[BOS_TOKEN]
        )

        input_tensor = torch.tensor(
            [token_ids],
            dtype=torch.long,
            device=self.device
        )

        generated_ids = self.model.generate(
            input_tensor,
            max_new_tokens=max_new_tokens,
            temperature=temperature
        )

        generated_tokens = generated_ids[0].tolist()

        # Remove the original prompt and BOS token.
        generated_tokens = generated_tokens[len(token_ids):]

        # Stop at the end-of-sequence token.
        eos_id = SPECIAL_TOKEN_IDS[EOS_TOKEN]

        if eos_id in generated_tokens:
            generated_tokens = generated_tokens[
                :generated_tokens.index(eos_id)
            ]

        response = self.tokenizer.decode(generated_tokens)

        return response
