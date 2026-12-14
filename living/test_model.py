"""Offline plumbing test with a tiny random Qwen3 and a toy tokenizer."""
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.tokenization_utils_base import BatchEncoding
from server import Pilot, concepts


class Tokens:
    def apply_chat_template(self, messages, **kwargs):
        return messages[0]['content']

    def encode(self, text, **kwargs):
        return [ord(c) % 128 for c in text]

    def __call__(self, text, **kwargs):
        return BatchEncoding({'input_ids': torch.tensor([self.encode(text)])})


def test_pilot():
    assert concepts("winter forest becoming a machine") == ["winter forest", "machine"]
    torch.set_num_threads(1)
    brain = Pilot.__new__(Pilot)
    brain.torch, brain.device, brain.anchors = torch, 'cpu', None
    brain.tok = Tokens()
    brain.net = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=128, num_hidden_layers=10, hidden_size=32, head_dim=8,
        intermediate_size=48, num_attention_heads=4, num_key_value_heads=2
    )).eval()
    result = brain.decide(dict(mode=4, bench=True, goal="alternate", options=["X", "Y"],
                               sight="00", recent=[], **{"global": "2 lamps"}))
    assert result["edit"] in (0, 1)
    for mode in range(5):
        d = brain.decide(dict(mode=mode, goal='forest and river', options=['left', 'right'],
                              materials=['pine', 'mill'], sight='open', recent=[], **{'global':'empty'}))
        assert 0 <= d['direction'] < 2
        if mode == 3:
            assert len(d['mix']) == 6 and abs(sum(d['mix']) - 1) < 1e-5
        else:
            assert 0 <= d['material'] < 2


if __name__ == '__main__':
    test_pilot()
    print('All five model paths passed.')
