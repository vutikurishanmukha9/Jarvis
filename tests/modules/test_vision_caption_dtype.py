from types import SimpleNamespace

import pytest
from PIL import Image


def test_conditional_blip_caption_preserves_integer_token_ids(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from src.modules.vision.engine.llm_integration import LLMProcessor

    class Processor:
        tokenizer = SimpleNamespace(pad_token_id=0)

        def __call__(self, *, images, text, return_tensors):
            assert text == "A picture of"
            assert return_tensors == "pt"
            return TokenizedImage(input_ids=torch.tensor([[1, 2]]), pixel_values=torch.ones((1, 3, 2, 2)))

        def decode(self, sequence, *, skip_special_tokens):
            return "A picture of a blue square"

    class TokenizedImage(dict):
        def to(self, device, dtype=None):
            return TokenizedImage({key: value.to(device=device, dtype=dtype) for key, value in self.items()})

    def generate(*, input_ids, pixel_values, **kwargs):
        assert input_ids.dtype == torch.int64
        assert pixel_values.dtype == torch.float16
        assert not torch.is_grad_enabled()
        return torch.tensor([[1, 2, 3]])

    def load(processor):
        processor.processor = Processor()
        processor.model = SimpleNamespace(generate=generate)
        processor.model_loaded = True

    monkeypatch.setattr(LLMProcessor, "_load_model", load)
    captioner = LLMProcessor(device="cpu", torch_dtype="float16")

    result = captioner.caption_image(Image.new("RGB", (2, 2), "blue"), conditional_text="A picture of")

    assert result["caption"] == "A picture of a blue square", result
