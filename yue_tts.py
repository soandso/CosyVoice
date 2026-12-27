"""Cantonese speech with CosyVoice2-Yue on Intel Arc (xpu), NVIDIA (cuda) or cpu.

python yue_tts.py --text '今日天氣好好，不如出去行下啦。' --prompt-wav my_voice.wav --out out.wav
"""
import argparse
import json
import logging
import os
import re
import sys
import time

# NOTE must be set before torch is imported: run operators without an xpu kernel on cpu instead of failing
os.environ.setdefault('PYTORCH_ENABLE_XPU_FALLBACK', '1')

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append('{}/third_party/Matcha-TTS'.format(ROOT_DIR))

END_OF_PROMPT = '<|endofprompt|>'
LEAD_IN = os.path.join(ROOT_DIR, 'asset/cantonese_lead_in.json')


def add_model_args(parser):
    parser.add_argument('--prompt-wav', required=True, help='recording of the voice to copy, up to 30s, 16kHz or higher')
    parser.add_argument('--model', default='ASLP-lab/Cosyvoice2-Yue', help='huggingface repo id or local directory')
    parser.add_argument('--device', help='xpu, xpu:1, cuda or cpu, picked automatically by default')
    parser.add_argument('--openvino', metavar='DEVICE', help='run the two heavy stages with OpenVINO on CPU or GPU, the rest runs on --device')
    parser.add_argument('--fp16', action='store_true', help='half precision, uses less gpu memory')
    parser.add_argument('--instruct', default='用粤语说这句话')
    parser.add_argument('--keep-simplified', action='store_true', help='do not convert the text to traditional characters')


def format_instruct(instruct):
    # NOTE CosyVoice2 needs this token after the instruction, otherwise the instruction itself may be read out
    return instruct if instruct.endswith(END_OF_PROMPT) else instruct + END_OF_PROMPT


def clean_text(text):
    # NOTE <|...|> are control tokens of the model, text to speak must not contain them
    text = re.sub(r'<\|.*?\|>', ' ', text)
    # read a Hong Kong phone number digit by digit, not as two numbers in thousands
    return re.sub(r'(?<![\d.,$-])[2-9]\d{3} \d{4}(?![\d.,]*\d)', lambda m: ''.join('零一二三四五六七八九'[int(i)] for i in m.group() if i != ' '), text)


def trim_silence(speech, sample_rate, pad=0.15):
    # NOTE the model sometimes opens or ends a sentence with seconds of silence, keep only a short pause
    import librosa
    _, (start, end) = librosa.effects.trim(speech, top_db=40)
    pad = int(pad * sample_rate)
    return speech[max(0, start - pad): end + pad]


class Progress:
    """Estimates how much of a text is spoken. Another thread may call value() while speak() runs."""
    TOKENS_PER_CHARACTER = 6
    FLOW_STEPS = 10

    def __init__(self, model):
        self.model, self.llm_share = model, 0.5
        self.start([])
        model.flow.decoder.estimator.register_forward_pre_hook(self.on_flow_step)

    def start(self, pieces):
        self.lengths, self.done = [max(len(i), 1) for i in pieces], 0
        self.start_piece()

    def start_piece(self):
        self.steps, self.started, self.flow_started = 0, time.time(), None

    def on_flow_step(self, *_):
        self.flow_started = self.flow_started or time.time()
        self.steps += 1

    def finish_piece(self):
        if self.flow_started:
            # the balance between the stages differs a lot between devices, so learn it from the last piece
            self.llm_share = (self.flow_started - self.started) / max(time.time() - self.started, 1e-3)
        self.done += 1
        self.start_piece()

    def value(self):
        lengths, done = self.lengths, self.done
        if done >= len(lengths):
            return 1.0 if lengths else 0.0
        if self.steps:
            piece = self.llm_share + (1 - self.llm_share) * min((self.steps - 1) / self.FLOW_STEPS, 1)
        else:
            # NOTE the number of speech tokens is not known in advance, so stop short of the end of the stage
            tokens = sum(len(i) for i in list(self.model.tts_speech_token_dict.values()))
            piece = self.llm_share * min(tokens / (self.TOKENS_PER_CHARACTER * lengths[done]), 0.95)
        return (sum(lengths[:done]) + piece * lengths[done]) / sum(lengths)


class YueTTS:
    def __init__(self, args):
        if args.device:
            os.environ['COSYVOICE_DEVICE'] = args.device
        if not os.path.isfile(args.prompt_wav):
            sys.exit('{} not found'.format(args.prompt_wav))

        import torch
        from huggingface_hub import snapshot_download
        from cosyvoice.cli.cosyvoice import CosyVoice2
        from cosyvoice.utils.device import get_device

        logging.getLogger('numba').setLevel(logging.WARNING)  # logs every compiled function otherwise
        self.args, self.device = args, get_device()
        print('device: {}'.format(torch.xpu.get_device_name(self.device) if self.device.type == 'xpu' else self.device))
        if self.device.type == 'cpu' and not args.device:
            print('WARNING: no gpu found, running on cpu. See docs/intel_arc.md if you expected your Arc card here.')
        # NOTE skip files that are for tensorrt/jit/vllm on nvidia only, or not read by CosyVoice2
        ignore = ['*.plan', '*.zip', 'flow.decoder.estimator*', 'flow.cache.pt', 'hift.new.pt', 'vllm/*', 'asset/*']
        model_dir = args.model if os.path.isdir(args.model) else snapshot_download(args.model, ignore_patterns=ignore)
        self.cosyvoice = CosyVoice2(model_dir, fp16=args.fp16)
        self.sample_rate = self.cosyvoice.sample_rate
        if args.openvino:
            from cosyvoice.utils.openvino_backend import use_openvino
            cache = os.path.join(os.environ.get('XDG_CACHE_HOME') or os.path.expanduser('~/.cache'), 'yue-tts')
            # NOTE one folder per model, named after its weights files so another model does not reuse it
            weights = [os.stat(os.path.join(model_dir, name)) for name in ['llm.pt', 'flow.pt']]
            name = '-'.join('{}-{}'.format(i.st_size, int(i.st_mtime)) for i in weights)
            use_openvino(self.cosyvoice.model, os.path.join(cache, name), args.openvino)
        # read the voice recording once, not for every sentence
        self.add_voice()
        self.progress = Progress(self.cosyvoice.model)
        self.convert = str
        if not args.keep_simplified:
            from opencc import OpenCC
            self.convert = OpenCC('s2t').convert

    def add_voice(self):
        """Store the voice, with a Cantonese sentence that the model continues from.

        The instruction alone is not enough for standard written Chinese such as 真心好吃, which often came out in Mandarin.
        The sentence is written that way too but spoken in Cantonese. Its speech tokens carry no voice, so it fits any recording.
        """
        import torch
        prompt, lead_in = format_instruct(self.args.instruct), None
        if '粤' in prompt or '粵' in prompt:
            with open(LEAD_IN, encoding='utf-8') as f:
                lead_in = json.load(f)
            prompt += lead_in['text']
        self.cosyvoice.add_zero_shot_spk(prompt, self.args.prompt_wav, 'voice')
        voice = self.cosyvoice.frontend.spk2info['voice']
        tokens = torch.tensor([lead_in['speech_tokens'] if lead_in else []], dtype=torch.int32, device=self.device)
        voice['llm_prompt_speech_token'] = tokens
        voice['llm_prompt_speech_token_len'] = torch.tensor([tokens.shape[1]], dtype=torch.int32, device=self.device)

    def warm_up(self):
        if self.cosyvoice.model.flow.pad_lengths:
            from cosyvoice.utils.openvino_backend import warm_up
            warm_up(self.cosyvoice.model, self.cosyvoice.frontend.spk2info['voice']['flow_prompt_speech_token'].shape[1])
            self.speak('你好。')

    def speak(self, text, speed=1.0, seed=0):
        """Return mono float32 samples, empty if there is nothing to say."""
        import numpy as np
        from cosyvoice.utils.common import set_all_random_seed
        pieces = self.cosyvoice.frontend.text_normalize(self.convert(clean_text(text)), split=True)
        # NOTE a second time, numbers and dates are written out in simplified characters
        pieces = [self.convert(i) for i in pieces if i.strip()]
        self.progress.start(pieces)
        set_all_random_seed(seed)
        chunks = []
        for piece in pieces:
            for i in self.cosyvoice.inference_zero_shot(piece, '', self.args.prompt_wav, zero_shot_spk_id='voice', speed=speed, text_frontend=False):
                chunks.append(trim_silence(i['tts_speech'].squeeze(0).numpy(), self.sample_rate))
            self.progress.finish_piece()
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--text', required=True, help='Cantonese text to speak')
    parser.add_argument('--out', default='out.wav')
    parser.add_argument('--speed', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=0)
    add_model_args(parser)
    args = parser.parse_args()

    tts = YueTTS(args)
    start = time.time()
    speech = tts.speak(args.text, args.speed, args.seed)
    if len(speech) == 0:
        sys.exit('nothing to say in --text')
    elapsed, seconds = time.time() - start, len(speech) / tts.sample_rate

    import soundfile
    import torch
    soundfile.write(args.out, speech, tts.sample_rate)
    print('wrote {}: {:.1f}s of audio in {:.1f}s (rtf {:.2f})'.format(args.out, seconds, elapsed, elapsed / seconds))
    if tts.device.type == 'xpu':
        print('peak gpu memory: {:.2f} GB'.format(torch.xpu.max_memory_allocated(tts.device) / 1024 ** 3))


if __name__ == '__main__':
    main()
