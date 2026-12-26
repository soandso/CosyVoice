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
"""Device selection for inference on NVIDIA (cuda), Intel (xpu) or cpu."""
import os
from contextlib import nullcontext

import torch


def xpu_is_available():
    return hasattr(torch, 'xpu') and torch.xpu.is_available()


def get_device():
    """Pick cuda, then xpu, then cpu. Set COSYVOICE_DEVICE (e.g. xpu, xpu:1, cpu) to override."""
    name = os.environ.get('COSYVOICE_DEVICE', '').strip()
    if name:
        device = torch.device(name)
        available = {'cuda': torch.cuda.is_available, 'xpu': xpu_is_available, 'cpu': lambda: True}
        if device.type not in available:
            raise ValueError('COSYVOICE_DEVICE={} is not supported, use cuda, xpu or cpu'.format(name))
        if not available[device.type]():
            raise RuntimeError('COSYVOICE_DEVICE={} but this torch build ({}) sees no {} device'.format(name, torch.__version__, device.type))
        return device
    if torch.cuda.is_available():
        return torch.device('cuda')
    if xpu_is_available():
        return torch.device('xpu')
    return torch.device('cpu')


def fixed_shapes(device):
    """Whether to keep tensor shapes constant. Intel kernels are prepared per shape, so a new shape at each step is slow."""
    value = os.environ.get('COSYVOICE_FIXED_SHAPES', '').strip()
    return value == '1' if value else device.type == 'xpu'


def round_up(value, step):
    return -(-value // step) * step


def autocast(device, enabled):
    """fp16 autocast on gpu, no-op otherwise."""
    if not enabled or device.type == 'cpu':
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.float16)


def new_stream_context(device):
    # NOTE only cuda gets a dedicated llm stream, xpu runs everything on its default in-order queue
    if device.type == 'cuda':
        return torch.cuda.stream(torch.cuda.Stream(device))
    return nullcontext()


def release_memory(device):
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.current_stream().synchronize()
    elif device.type == 'xpu':
        torch.xpu.synchronize()
        torch.xpu.empty_cache()
