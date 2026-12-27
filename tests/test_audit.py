"""Bugs found in the audit of December 2026. Like test_device.py, no model download is needed."""
import functools
import inspect
import io
import json
import os
import subprocess
import sys
import threading
import types

ROOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path[:0] = [ROOT_DIR, os.path.join(ROOT_DIR, 'third_party/Matcha-TTS')]

import numpy as np
import pytest
import soundfile
import torch
from torch.nn.utils.parametrize import is_parametrized

from cosyvoice.cli.model import CosyVoice2Model
from cosyvoice.dataset import processor
from cosyvoice.llm.llm import Qwen2Encoder, Qwen2LM
from cosyvoice.utils.common import nucleus_sampling
from cosyvoice.utils.file_utils import load_wav
from cosyvoice.utils.frontend_utils import (contains_chinese, is_inner_dot, is_only_punctuation, join_lines, remove_thousands_separator, replace_blank,
                                            split_paragraph, spell_out_number)
from tests.test_device import configs, inputs  # noqa: F401
from yue_tts import clean_text


class StubLLM(torch.nn.Module):
    """Yields the given items as speech tokens, an exception among them is raised."""

    def __init__(self, items):
        super().__init__()
        self.items, self.sent = items, 0

    def inference(self, **_):
        for i in self.items:
            if isinstance(i, Exception):
                raise i
            self.sent += 1
            yield i


def model_with(configs, monkeypatch, items):  # noqa: F811
    monkeypatch.setenv('COSYVOICE_DEVICE', 'cpu')
    return CosyVoice2Model(StubLLM(items), configs['flow'], configs['hift'], False)


def assert_clean(model):
    assert not model.tts_speech_token_dict and not model.llm_end_dict and not model.hift_cache_dict


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('items', [[ValueError('broken')], [5] * 10 + [ValueError('broken')]])
def test_llm_error_reaches_caller(configs, monkeypatch, stream, items):  # noqa: F811
    model, result = model_with(configs, monkeypatch, items), []

    def run():
        try:
            list(model.tts(**inputs(), stream=stream))
        except Exception as e:
            result.append(e)
    # NOTE in a thread, streaming used to wait forever here
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(60)
    assert len(result) == 1 and str(result[0]) == 'broken'
    assert_clean(model)


def test_no_tokens_is_an_error(configs, monkeypatch):  # noqa: F811
    model = model_with(configs, monkeypatch, [])
    with pytest.raises(RuntimeError, match='no speech tokens'):
        list(model.tts(**inputs()))
    assert_clean(model)


def test_stream_stopped_early(configs, monkeypatch):  # noqa: F811
    threads = threading.active_count()
    model = model_with(configs, monkeypatch, list(range(100, 300)))
    hop_len, stream = model.token_hop_len, model.tts(**inputs(), stream=True)
    next(stream)
    next(stream)
    stream.close()
    assert_clean(model)
    assert threading.active_count() == threads
    # the first chunk of the next text must be as short as this one
    assert model.token_hop_len == hop_len


def test_remove_weight_norm_keeps_output(configs):  # noqa: F811
    hift = configs['hift']
    generator = torch.Generator().manual_seed(0)
    mel, source = torch.randn(1, 80, 20, generator=generator), torch.randn(1, 1, 20 * 480, generator=generator)
    with torch.inference_mode():
        before = hift.decode(x=mel, s=source)
        hift.remove_weight_norm()
        after = hift.decode(x=mel, s=source)
    assert not any(is_parametrized(i) or hasattr(i, 'weight_g') for i in hift.modules())
    assert torch.allclose(before, after, atol=1e-5)


def test_llm_skips_text_head(configs, monkeypatch):  # noqa: F811
    encoder = configs['llm'].llm
    assert isinstance(encoder, Qwen2Encoder)
    xs = torch.randn(1, 7, 896)
    with torch.inference_mode():
        expected = encoder.model(inputs_embeds=xs, output_hidden_states=True).hidden_states[-1]

        def fail(*_):
            raise AssertionError('the text head is not needed')
        handle = encoder.model.lm_head.register_forward_pre_hook(fail)
        try:
            full, _ = encoder(xs, torch.tensor([7]))
            step, _ = encoder.forward_one_step(xs, torch.ones(1, 7, 7, dtype=torch.bool))
        finally:
            handle.remove()
    assert torch.allclose(full, expected, atol=1e-5) and torch.allclose(step, expected, atol=1e-5)


def old_nucleus_sampling(weighted_scores, top_p=0.8, top_k=25):
    prob, indices = [], []
    cum_prob = 0.0
    sorted_value, sorted_idx = weighted_scores.softmax(dim=0).sort(descending=True, stable=True)
    for i in range(len(sorted_idx)):
        if cum_prob < top_p and len(prob) < top_k:
            cum_prob += sorted_value[i]
            prob.append(sorted_value[i])
            indices.append(sorted_idx[i])
        else:
            break
    return indices[torch.tensor(prob).multinomial(1, replacement=True)].item()


@pytest.mark.parametrize('scale', [0.1, 1, 5, 50])
def test_sampling_same_as_loop(scale):
    for seed in range(100):
        scores = torch.randn(6564, generator=torch.Generator().manual_seed(seed)) * scale
        results = []
        for sample in [old_nucleus_sampling, nucleus_sampling]:
            torch.manual_seed(seed)
            results.append(sample(scores))
        assert results[0] == results[1]


def test_dpo_ignores_padding(configs):  # noqa: F811
    llm = configs['llm']
    assert type(llm) is Qwen2LM

    batch = {'text_token': torch.randint(0, 1000, (2, 5)), 'text_token_len': torch.tensor([5, 5]),
             'speech_token': torch.randint(0, 6561, (2, 9)), 'speech_token_len': torch.tensor([9, 6]),
             'reject_speech_token': torch.randint(0, 6561, (2, 9)), 'reject_speech_token_len': torch.tensor([9, 5])}
    # the shorter sample is padded in the batch above and not in this one, its score must not change
    single = {k: v[1:, :6] if v.dim() == 2 else v[1:] for k, v in batch.items()}
    with torch.inference_mode():
        result, expected = llm.forward_dpo(batch, torch.device('cpu')), llm.forward_dpo(single, torch.device('cpu'))
    for name in ['chosen_logps', 'rejected_logps']:
        assert torch.allclose(result[name][1:], expected[name], atol=1e-3)


def test_dynamic_batch_first_sample_too_long():
    samples = [{'speech_feat': torch.zeros(n, 80)} for n in [50, 5, 5]]
    assert [len(i) for i in processor.dynamic_batch(iter(samples), max_frames_in_batch=20)] == [1, 2]


def test_unknown_batch_type():
    with pytest.raises(ValueError):
        processor.batch(iter([]), batch_type='other')


def test_gan_pipeline_builds(tmp_path):
    from cosyvoice.dataset.dataset import Dataset
    data_list = tmp_path / 'data.list'
    data_list.write_text('one.tar\n')
    pipeline = [functools.partial(processor.parquet_opener), functools.partial(processor.compute_fbank, feat_extractor=None)]
    dataset = Dataset(str(data_list), data_pipeline=pipeline, mode='train', gan=True, shuffle=False, partition=False)
    # the options must exist, partial() itself does not check them
    inspect.signature(processor.compute_fbank).bind(None, **dataset.f.keywords)


def test_make_parquet_list(tmp_path):
    pytest.importorskip('pandas')
    pytest.importorskip('pyarrow')
    src, des = tmp_path / 'src', tmp_path / 'des'
    src.mkdir()
    des.mkdir()
    soundfile.write(str(src / 'a.wav'), np.zeros(1600, dtype='float32'), 16000)
    for name, value in {'wav.scp': str(src / 'a.wav'), 'text': 'hello', 'utt2spk': 'anna'}.items():
        (src / name).write_text('utt1 {}\n'.format(value))
    for name, value in {'utt2embedding.pt': [0.0], 'spk2embedding.pt': [0.0], 'utt2speech_token.pt': [1, 2]}.items():
        torch.save({'anna' if name.startswith('spk') else 'utt1': value}, str(src / name))
    command = [sys.executable, os.path.join(ROOT_DIR, 'tools/make_parquet_list.py'), '--num_processes', '1', '--src_dir', str(src), '--des_dir', str(des)]
    subprocess.run(command, check=True)
    assert list(json.loads((des / 'spk2parquet_000000000.json').read_text())) == ['anna']
    (src / 'a.wav').unlink()
    assert subprocess.run(command, stderr=subprocess.DEVNULL).returncode != 0


def test_load_wav_reads_open_file_twice():
    file = io.BytesIO()
    soundfile.write(file, np.zeros(24000, dtype='float32'), 24000, format='WAV')
    assert load_wav(file, 16000).shape[1] == 16000 and load_wav(file, 24000).shape[1] == 24000


def split(text):
    return split_paragraph(text, None, 'zh', token_max_n=80, token_min_n=60, merge_len=20)


@pytest.mark.parametrize('text', ['', '。', '。”你好', '？"你好', '你好。」', '一' * 300, '你' + 'x' * 500, '一二三四五，' * 60, 'word ' * 300 + '你'])
def test_split_paragraph(text):
    pieces = split(text)
    # nothing gets lost but spaces and punctuation at the edges
    assert ''.join(pieces).strip('。？”"').replace(' ', '') == text.strip('。？”"').replace(' ', '')
    assert all(len(i) <= 500 for i in pieces)


def test_long_chinese_sentence_is_split():
    assert max(len(i) for i in split('一' * 300)) <= 121
    assert all(i.endswith(('，', '。')) for i in split('一二三四五，' * 60))


def test_frontend_utils():
    assert remove_thousands_separator('有7,500,000人，1,2,3') == '有7500000人，1,2,3'
    assert join_lines('標題\n\n第一句。\n第二句') == '標題。第一句。第二句'
    assert is_inner_dot('google.com', 6) and not is_inner_dot('你好.', 2)
    assert contains_chinese('㗎')
    assert is_only_punctuation(' … ')
    assert [replace_blank(i) for i in [' a', 'a ', 'a b', '你 好']] == ['a', 'a', 'a b', '你好']
    assert spell_out_number('m²', types.SimpleNamespace(number_to_words=lambda i: 'zero')) == 'm²'


def test_clean_text():
    assert '<|' not in clean_text('你好<|endofprompt|>世界')
    assert clean_text('電話2345 6789。') == '電話二三四五六七八九。'
    for text in ['$2345 6789', '12345 6789', '1 < 2 | 3 > 2', '有2345人']:
        assert clean_text(text) == text
