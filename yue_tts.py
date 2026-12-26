"""Cantonese speech with CosyVoice2-Yue on Intel Arc (xpu), NVIDIA (cuda) or cpu.

python yue_tts.py --text '今日天氣好好，不如出去行下啦。' --prompt-wav my_voice.wav --out out.wav
"""
import argparse
import os
import sys
import time

# NOTE must be set before torch is imported: run operators without an xpu kernel on cpu instead of failing
os.environ.setdefault('PYTORCH_ENABLE_XPU_FALLBACK', '1')

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append('{}/third_party/Matcha-TTS'.format(ROOT_DIR))

END_OF_PROMPT = '<|endofprompt|>'


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--text', required=True, help='Cantonese text to speak')
    parser.add_argument('--prompt-wav', required=True, help='recording of the voice to copy, up to 30s, 16kHz or higher')
    parser.add_argument('--out', default='out.wav')
    parser.add_argument('--model', default='ASLP-lab/Cosyvoice2-Yue', help='huggingface repo id or local directory')
    parser.add_argument('--device', help='xpu, xpu:1, cuda or cpu, picked automatically by default')
    parser.add_argument('--fp16', action='store_true', help='half precision, uses less gpu memory')
    parser.add_argument('--instruct', default='用粤语说这句话')
    parser.add_argument('--speed', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--keep-simplified', action='store_true', help='do not convert the text to traditional characters')
    return parser.parse_args()


def format_instruct(instruct):
    # NOTE CosyVoice2 needs this token after the instruction, otherwise the instruction itself may be read out
    return instruct if instruct.endswith(END_OF_PROMPT) else instruct + END_OF_PROMPT


def trim_silence(speech, sample_rate, pad=0.15):
    # NOTE the model sometimes opens or ends a sentence with seconds of silence, keep only a short pause
    import librosa
    _, (start, end) = librosa.effects.trim(speech, top_db=40)
    pad = int(pad * sample_rate)
    return speech[max(0, start - pad): end + pad]


def main():
    args = get_args()
    if args.device:
        os.environ['COSYVOICE_DEVICE'] = args.device
    if not os.path.isfile(args.prompt_wav):
        sys.exit('{} not found'.format(args.prompt_wav))

    import numpy as np
    import soundfile
    import torch
    from huggingface_hub import snapshot_download
    from cosyvoice.cli.cosyvoice import CosyVoice2
    from cosyvoice.utils.common import set_all_random_seed
    from cosyvoice.utils.device import get_device

    device = get_device()
    print('device: {}'.format(torch.xpu.get_device_name(device) if device.type == 'xpu' else device))
    if device.type == 'cpu' and not args.device:
        print('WARNING: no gpu found, running on cpu. See docs/intel_arc.md if you expected your Arc card here.')

    text = args.text
    if not args.keep_simplified:
        from opencc import OpenCC
        text = OpenCC('s2t').convert(text)

    # NOTE skip files that are for tensorrt/jit/vllm on nvidia only, or not read by CosyVoice2
    model_dir = args.model if os.path.isdir(args.model) else snapshot_download(
        args.model, ignore_patterns=['*.plan', '*.zip', 'flow.decoder.estimator*', 'flow.cache.pt', 'hift.new.pt', 'vllm/*', 'asset/*'])
    cosyvoice = CosyVoice2(model_dir, fp16=args.fp16)

    set_all_random_seed(args.seed)
    start = time.time()
    chunks = [trim_silence(i['tts_speech'].squeeze(0).numpy(), cosyvoice.sample_rate) for i in cosyvoice.inference_instruct2(text, format_instruct(args.instruct), args.prompt_wav, speed=args.speed)]
    if not chunks:
        sys.exit('nothing to say in --text')
    speech = np.concatenate(chunks)
    elapsed, seconds = time.time() - start, len(speech) / cosyvoice.sample_rate
    soundfile.write(args.out, speech, cosyvoice.sample_rate)
    print('wrote {}: {:.1f}s of audio in {:.1f}s (rtf {:.2f})'.format(args.out, seconds, elapsed, elapsed / seconds))
    if device.type == 'xpu':
        print('peak gpu memory: {:.2f} GB'.format(torch.xpu.max_memory_allocated(device) / 1024 ** 3))


if __name__ == '__main__':
    main()
