# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Runs the language model and flow estimator of CosyVoice2 with OpenVINO.

PyTorch starts about 1000 small operations per speech token. OpenVINO compiles each stage into one graph,
which is faster on cpu, and avoids a cost per operation that dominates on Arc A-series.
"""
import os
import sys

import numpy as np
import torch
from transformers import DynamicCache

from cosyvoice.utils.device import round_up
from cosyvoice.utils.file_utils import logging

FLOW_INPUTS = ['x', 'mask', 'mu', 't', 'spks', 'cond']
# NOTE raise this when the conversion changes, so older converted files are not used
VERSION = 1


class _LLM(torch.nn.Module):
    def __init__(self, llm):
        super().__init__()
        self.core, self.head, self.num_layers = llm.llm.model.model, llm.llm_decoder, len(llm.llm.model.model.layers)

    def forward(self, inputs_embeds, position_ids, past):
        cache = DynamicCache.from_legacy_cache(tuple((past[2 * i], past[2 * i + 1]) for i in range(self.num_layers)))
        length, past_length = inputs_embeds.shape[1], past[0].shape[2]
        mask = torch.full((length, past_length + length), -65504.0).triu(past_length + 1)[None, None]
        outs = self.core(inputs_embeds=inputs_embeds, position_ids=position_ids, attention_mask=mask, past_key_values=cache, use_cache=True, return_dict=True)
        logp = self.head(outs.last_hidden_state[:, -1]).log_softmax(-1)
        return (logp, *[i for layer in outs.past_key_values.to_legacy_cache() for i in layer])


class _Flow(torch.nn.Module):
    def __init__(self, estimator):
        super().__init__()
        self.estimator = estimator

    def forward(self, x, mask, mu, t, spks, cond):
        return self.estimator(x, mask, mu, t, spks, cond, streaming=False)


def _import_openvino():
    # NOTE openvino's converter reports usage to google analytics when this package is importable, it works the same without it
    sys.modules['openvino_telemetry'] = None
    import openvino
    return openvino


def _save(ov, model, path):
    # NOTE write next to the target and rename, so an interrupted run leaves no broken file. The .bin is looked up by name, so it goes first
    ov.save_model(model, path + '.tmp.xml')
    os.replace(path + '.tmp.bin', path + '.bin')
    os.replace(path + '.tmp.xml', path + '.xml')


def _convert_llm(ov, llm, path):
    from openvino._offline_transformations import apply_make_stateful_transformation
    config = llm.llm.model.config
    count, heads, size = 2 * config.num_hidden_layers, config.num_key_value_heads, config.hidden_size // config.num_attention_heads
    example = (torch.randn(1, 3, config.hidden_size), torch.arange(5, 8)[None], [torch.zeros(1, heads, 5, size) for _ in range(count)])
    model = ov.convert_model(_LLM(llm).eval(), example_input=example)
    shapes = {model.inputs[0]: [1, -1, config.hidden_size], model.inputs[1]: [1, -1]}
    model.inputs[0].get_tensor().set_names({'inputs_embeds'})
    model.inputs[1].get_tensor().set_names({'position_ids'})
    model.outputs[0].get_tensor().set_names({'logp'})
    for i in range(count):
        model.inputs[2 + i].get_tensor().set_names({'past.{}'.format(i)})
        model.outputs[1 + i].get_tensor().set_names({'present.{}'.format(i)})
        shapes[model.inputs[2 + i]] = [1, heads, -1, size]
    model.reshape(shapes)
    apply_make_stateful_transformation(model, {'past.{}'.format(i): 'present.{}'.format(i) for i in range(count)})
    _save(ov, model, path)


def _convert_flow(ov, estimator, path):
    example = (torch.randn(2, 80, 100), torch.ones(2, 1, 100), torch.randn(2, 80, 100), torch.rand(2), torch.randn(2, 80), torch.randn(2, 80, 100))
    model = ov.convert_model(_Flow(estimator).eval(), example_input=example)
    for port, name in zip(model.inputs, FLOW_INPUTS):
        port.get_tensor().set_names({name})
    model.reshape({'x': [2, 80, -1], 'mask': [2, 1, -1], 'mu': [2, 80, -1], 't': [2], 'spks': [2, 80], 'cond': [2, 80, -1]})
    _save(ov, model, path)


class OpenVINOLLM:
    """Decodes one sequence at a time, the cache is kept inside the request."""

    def __init__(self, compiled):
        self.request, self.position = compiled.create_infer_request(), 0

    def start(self):
        self.request.reset_state()
        self.position = 0

    def step(self, xs):
        position_ids = np.arange(self.position, self.position + xs.shape[1])[None]
        self.position += xs.shape[1]
        outs = self.request.infer({'inputs_embeds': xs.float().cpu().numpy(), 'position_ids': position_ids})
        return torch.from_numpy(outs['logp'].copy())


class OpenVINOEstimator(torch.nn.Module):
    def __init__(self, compiled):
        super().__init__()
        self.request = compiled.create_infer_request()

    def forward(self, x, mask, mu, t, spks, cond, streaming=False):
        assert streaming is False, 'the openvino flow does not support streaming'
        inputs = {name: value.float().cpu().numpy() for name, value in zip(FLOW_INPUTS, [x, mask, mu, t, spks, cond])}
        return torch.from_numpy(self.request.infer(inputs)[0].copy()).to(x)


def warm_up(model, prompt_tokens, speech_tokens=512):
    """Run the flow once at each length it pads to, so the first sentences are not slow."""
    for tokens in range(round_up(prompt_tokens + 1, 64), round_up(prompt_tokens + speech_tokens, 64) + 1, 64):
        frames = torch.zeros(2, 80, tokens * model.flow.token_mel_ratio)
        model.flow.decoder.estimator(frames, frames[:, :1] + 1, frames, torch.zeros(2), frames[:, :, 0], frames)


def use_openvino(model, cache_dir, device):
    """Replace the two heavy stages of a loaded CosyVoice2Model. device is an OpenVINO name such as CPU or GPU."""
    ov = _import_openvino()
    core = ov.Core()
    # NOTE ask for this device only, listing all devices loads every plugin and driver
    try:
        logging.info('openvino uses {}'.format(core.get_property(device, 'FULL_DEVICE_NAME')))
    except RuntimeError as e:
        raise RuntimeError('openvino cannot use device {}'.format(device)) from e
    os.makedirs(cache_dir, exist_ok=True)
    parts = [('llm', _convert_llm, model.llm), ('flow', _convert_flow, model.flow.decoder.estimator)]
    # NOTE compiled gpu kernels are kept here too, so only the first start is slow
    options = {'PERFORMANCE_HINT': 'LATENCY', 'CACHE_DIR': os.path.join(cache_dir, 'compiled')}
    if device.startswith('CPU'):
        options['INFERENCE_PRECISION_HINT'] = 'f32'
    compiled = {}
    for name, convert, module in parts:
        path = os.path.join(cache_dir, '{}-v{}'.format(name, VERSION))
        if not os.path.exists(path + '.xml'):
            logging.info('converting {} for openvino, this happens once'.format(name))
            with torch.no_grad():
                convert(ov, module, path)
        compiled[name] = core.compile_model(path + '.xml', device, options)
    model.llm.openvino = OpenVINOLLM(compiled['llm'])
    model.flow.decoder.estimator = OpenVINOEstimator(compiled['flow'])
    # a length not seen before took about 2 seconds more on an A380
    model.flow.pad_lengths = not device.startswith('CPU')
    # only the text embedding of the pytorch language model is still used
    del model.llm.llm.model.model.layers
