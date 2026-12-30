"""Runs the CosyVoice2 pipeline with random weights, no model download needed.

On a machine with an Intel or NVIDIA gpu, each stage is also compared with cpu.
"""
import copy
import os
import sys

os.environ.setdefault('PYTORCH_ENABLE_XPU_FALLBACK', '1')
ROOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path[:0] = [ROOT_DIR, os.path.join(ROOT_DIR, 'third_party/Matcha-TTS')]

import pytest
import torch
from hyperpyyaml import load_hyperpyyaml
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten
from transformers import Qwen2Config, Qwen2ForCausalLM

from cosyvoice.cli.model import CosyVoice2Model
from cosyvoice.utils import device as device_utils
from cosyvoice.utils.common import set_all_random_seed

YAML = os.path.join(ROOT_DIR, 'examples/libritts/cosyvoice2/conf/cosyvoice2.yaml')
GPU = device_utils.get_device()
needs_gpu = pytest.mark.skipif(GPU.type == 'cpu', reason='no gpu')


@pytest.fixture(scope='module')
def configs(tmp_path_factory):
    qwen_dir = str(tmp_path_factory.mktemp('qwen'))
    Qwen2ForCausalLM(Qwen2Config(vocab_size=1000, hidden_size=896, intermediate_size=512, num_hidden_layers=2,
                                 num_attention_heads=14, num_key_value_heads=2)).save_pretrained(qwen_dir)
    with open(YAML) as f:
        head = f.read().split('# gan related module')[0]
    configs = load_hyperpyyaml(head, overrides={'qwen_pretrain_path': qwen_dir})
    for name in ['llm', 'flow', 'hift']:
        configs[name].eval()
    return configs


def build(configs, monkeypatch, name, fp16=False):
    monkeypatch.setenv('COSYVOICE_DEVICE', name)
    model = CosyVoice2Model(configs['llm'], configs['flow'], configs['hift'], fp16)
    for module in [model.llm, model.flow, model.hift]:
        module.to(model.device)
    return model


def inputs():
    torch.manual_seed(0)
    embedding = torch.randn(1, 192)
    return dict(text=torch.randint(0, 1000, (1, 12)), prompt_text=torch.randint(0, 1000, (1, 5)),
                flow_prompt_speech_token=torch.randint(0, 6561, (1, 30)), prompt_speech_feat=torch.randn(1, 60, 80),
                llm_embedding=embedding, flow_embedding=embedding)


def mel_and_speech(model):
    x, device = inputs(), model.device
    token = torch.randint(0, 6561, (1, 40), generator=torch.Generator().manual_seed(1))
    mel, _ = model.flow.inference(token=token.to(device), token_len=torch.tensor([40]).to(device),
                                  prompt_token=x['flow_prompt_speech_token'].to(device), prompt_token_len=torch.tensor([30]).to(device),
                                  prompt_feat=x['prompt_speech_feat'].to(device), prompt_feat_len=torch.tensor([60]).to(device),
                                  embedding=x['flow_embedding'].to(device), streaming=False, finalize=True)
    # decode is the deterministic part of the vocoder, the source generator adds random noise
    generator = torch.Generator().manual_seed(2)
    source = torch.randn(1, 1, mel.shape[2] * 480, generator=generator)
    feat = torch.randn(mel.shape, generator=generator)
    with torch.inference_mode():
        speech = model.hift.decode(x=feat.to(device), s=source.to(device))
    return mel.cpu(), speech.cpu()


class NoFloat64(TorchDispatchMode):
    """Arc A-series has no float64, any such tensor on the card is an error."""

    def __init__(self):
        super().__init__()
        self.ops, self.bad = set(), set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        self.ops.add(func.name())
        if any(isinstance(i, torch.Tensor) and i.dtype in (torch.float64, torch.complex128) for i in tree_flatten((args, kwargs, out))[0]):
            self.bad.add(func.name())
        return out


@pytest.mark.parametrize('due, whole', [(True, False), (True, True), (False, False)])
def test_speech_in_parts(configs, monkeypatch, due, whole):
    from cosyvoice.cli.model import WHOLE
    model = build(configs, monkeypatch, str(GPU))
    made, llm = [], model.llm.inference
    monkeypatch.setattr(model.llm, 'inference', lambda **kwargs: (made.append(i) or i for i in llm(**kwargs)))
    set_all_random_seed(0)
    expected = next(model.tts(**inputs()))['tts_speech'].shape[1]
    tokens = made[:]
    made.clear()
    set_all_random_seed(0)
    parts = model.tts_parts(lambda: due, first_tokens=4, next_tokens=4, lookahead=2, **inputs())
    speech = [next(parts)]
    if whole and not speech[0][1]:
        assert parts.send(WHOLE) is None
        speech = []
    speech += list(parts)
    # the words must not depend on how the speech is cut
    assert made == tokens
    assert sum(i.shape[1] for i, _ in speech) == expected and all(torch.isfinite(i).all() for i, _ in speech)
    assert [last for _, last in speech] == [False] * (len(speech) - 1) + [True]
    assert not due or whole or len(speech) > 1
    assert not model.tts_speech_token_dict and not model.hift_cache_dict


def test_openvino_runs_one_model_at_a_time():
    import threading
    import time
    from cosyvoice.utils.openvino_backend import _infer
    running, most = [], []

    class Request:
        def infer(self, inputs):
            running.append(1)
            most.append(len(running))
            time.sleep(0.01)
            running.pop()
    threads = [threading.Thread(target=_infer, args=(Request(), {})) for _ in range(5)]
    [i.start() for i in threads]
    [i.join() for i in threads]
    assert max(most) == 1


@pytest.mark.parametrize('stream', [False, True])
def test_tts_end_to_end(configs, monkeypatch, stream):
    model = build(configs, monkeypatch, str(GPU))
    set_all_random_seed(0)
    chunks = [i['tts_speech'] for i in model.tts(**inputs(), stream=stream)]
    speech = torch.concat(chunks, dim=1)
    assert speech.device.type == 'cpu' and speech.shape[1] > 0 and torch.isfinite(speech).all()
    assert not model.tts_speech_token_dict and not model.hift_cache_dict


def test_no_float64(configs, monkeypatch):
    model, x = build(configs, monkeypatch, 'cpu'), inputs()
    with NoFloat64() as mode:
        list(model.llm.inference(text=x['text'], text_len=torch.tensor([12]), prompt_text=x['prompt_text'], prompt_text_len=torch.tensor([5]),
                                 prompt_speech_token=torch.zeros(1, 0, dtype=torch.int32), prompt_speech_token_len=torch.tensor([0]),
                                 embedding=x['llm_embedding']))
        mel, _ = mel_and_speech(model)
        model.hift.inference(speech_feat=mel)
    if os.environ.get('DUMP_OPS'):
        with open(os.environ['DUMP_OPS'], 'w') as f:
            f.write('\n'.join(sorted(mode.ops)))
    assert not mode.bad


def test_fixed_shapes_keep_output(configs, monkeypatch):
    model, x, results = build(configs, monkeypatch, str(GPU)), inputs(), []
    for value in '01':
        monkeypatch.setenv('COSYVOICE_FIXED_SHAPES', value)
        set_all_random_seed(0)
        tokens = list(model.llm.inference(text=x['text'].to(model.device), text_len=torch.tensor([12]), prompt_text=x['prompt_text'].to(model.device),
                                          prompt_text_len=torch.tensor([5]), prompt_speech_token=torch.zeros(1, 0, dtype=torch.int32, device=model.device),
                                          prompt_speech_token_len=torch.tensor([0]), embedding=x['llm_embedding']))
        results.append((tokens, mel_and_speech(model)[0]))
    assert len(results[0][0]) > 1 and results[0][1].shape == results[1][1].shape
    if model.device.type == 'cpu':
        assert results[0][0] == results[1][0]
    # frames next to the padding differ a little, the rest must agree
    assert (results[0][1] - results[1][1]).abs()[:, :, :-10].mean() < 0.05


@pytest.mark.parametrize('weights', ['int8', 'f16'])
def test_openvino_matches_torch(configs, monkeypatch, tmp_path, weights):
    pytest.importorskip('openvino')
    from cosyvoice.utils.openvino_backend import use_openvino
    model = build(configs, monkeypatch, 'cpu')
    # use_openvino removes layers, the other tests still need them
    converted = build({k: copy.deepcopy(configs[k]) for k in ['llm', 'flow', 'hift']}, monkeypatch, 'cpu')
    use_openvino(converted, str(tmp_path), 'CPU', weights)
    xs = torch.randn(1, 20, 896, generator=torch.Generator().manual_seed(0)) * 0.02
    # twice, the second sequence must not see the first one's cache
    for _ in range(2):
        converted.llm.openvino.start()
        cache = None
        with torch.inference_mode():
            for part in [xs[:, :15], *xs[:, 15:].split(1, dim=1)]:
                y, cache = model.llm.llm.forward_one_step(part, torch.ones(1, part.shape[1], part.shape[1], dtype=torch.bool), cache)
                expected = model.llm.llm_decoder(y[:, -1]).log_softmax(-1)
                assert torch.allclose(converted.llm.openvino.step(part), expected, atol=1e-2 if weights == 'f16' else 0.2)
    from cosyvoice.utils.openvino_backend import warm_up
    warm_up(converted, 30, 64)
    for pad in [False, True]:
        converted.flow.pad_lengths = converted.hift.decode_spectrum.pad = pad
        difference = (mel_and_speech(model)[0] - mel_and_speech(converted)[0]).abs()
        # frames next to the padding differ a little
        assert difference[:, :, :-10].mean() < 0.05
        mel = mel_and_speech(model)[0]
        channels, frames = model.hift.istft_params['n_fft'] + 2, mel.shape[2]
        source = torch.randn(1, channels, frames * 120 + 1, generator=torch.Generator().manual_seed(1)) * 0.1
        with torch.inference_mode():
            expected, spectrum = model.hift.decode_spectrum(mel, source), converted.hift.decode_spectrum(mel, source)
        assert spectrum.shape == expected.shape and (spectrum - expected)[:, :, :-1200].abs().max() < 0.05
    speech = torch.concat([i['tts_speech'] for i in converted.tts(**inputs())], dim=1)
    assert speech.shape[1] > 0 and torch.isfinite(speech).all()


@needs_gpu
def test_gpu_matches_cpu(configs, monkeypatch):
    reference = mel_and_speech(build(configs, monkeypatch, 'cpu'))
    result = mel_and_speech(build(configs, monkeypatch, str(GPU)))
    for a, b in zip(reference, result):
        assert torch.allclose(a, b, atol=1e-2, rtol=1e-2), (a - b).abs().max()


@needs_gpu
def test_fp16(configs, monkeypatch):
    model = build(configs, monkeypatch, str(GPU), fp16=True)
    speech = torch.concat([i['tts_speech'] for i in model.tts(**inputs())], dim=1)
    assert torch.isfinite(speech).all()


def test_device_override(monkeypatch):
    monkeypatch.setenv('COSYVOICE_DEVICE', 'cpu')
    assert device_utils.get_device().type == 'cpu'
    monkeypatch.setenv('COSYVOICE_DEVICE', 'mps')
    with pytest.raises(ValueError):
        device_utils.get_device()


def test_device_priority(monkeypatch):
    monkeypatch.delenv('COSYVOICE_DEVICE', raising=False)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(device_utils, 'xpu_is_available', lambda: True)
    assert device_utils.get_device().type == 'xpu'
    monkeypatch.setenv('COSYVOICE_DEVICE', 'xpu')
    monkeypatch.setattr(device_utils, 'xpu_is_available', lambda: False)
    with pytest.raises(RuntimeError):
        device_utils.get_device()


def test_prompt_token():
    from yue_tts import format_instruct
    assert format_instruct('用粤语说这句话') == '用粤语说这句话<|endofprompt|>'
    assert format_instruct('a<|endofprompt|>') == 'a<|endofprompt|>'
