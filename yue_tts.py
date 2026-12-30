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
# scores below this were often Mandarin to a second, larger language detector
CANTONESE_SCORE = 0.9
# the language check is often unsure about Cantonese clips shorter than this many seconds, so do not spend every try on them
SHORT_CLIP, SHORT_CLIP_TRIES = 1.0, 3
# speech may be heard before all of a sentence is made, once this many seconds of its start sound Cantonese
EARLY_CHECK = 1.2
# a part this many times louder than the speech before it is noise. Noise reached 3 to 4 times, normal speech about 2
TOO_LOUD = 2.7
LEAD_IN = os.path.join(ROOT_DIR, 'asset/cantonese_lead_in.json')
RESPELL = os.path.join(ROOT_DIR, 'asset/cantonese_respell.json')


def add_model_args(parser):
    parser.add_argument('--prompt-wav', required=True, help='recording of the voice to copy, up to 30s, 16kHz or higher')
    parser.add_argument('--model', default='ASLP-lab/Cosyvoice2-Yue', help='huggingface repo id or local directory')
    parser.add_argument('--device', help='xpu, xpu:1, cuda or cpu, picked automatically by default')
    parser.add_argument('--openvino', metavar='DEVICE', help='run the three heavy stages with OpenVINO on CPU or GPU, the rest runs on --device')
    parser.add_argument('--llm-weights', choices=['int8', 'f16'], default='int8', help='for --openvino, int8 is faster')
    parser.add_argument('--flow-steps', type=int, default=5, help='steps to shape the sound, up to 10. Fewer is faster but can sound rougher')
    parser.add_argument('--fp16', action='store_true', help='half precision, uses less gpu memory')
    parser.add_argument('--instruct', default='用粤语说这句话')
    parser.add_argument('--tries', type=int, default=5, help='speak a sentence up to this many times until it sounds Cantonese, 1 turns the check off')
    parser.add_argument('--keep-simplified', action='store_true', help='do not convert the text to traditional characters')


def format_instruct(instruct):
    # NOTE CosyVoice2 needs this token after the instruction, otherwise the instruction itself may be read out
    return instruct if instruct.endswith(END_OF_PROMPT) else instruct + END_OF_PROMPT


def is_cantonese(instruct):
    return '粤' in instruct or '粵' in instruct


def load_words():
    """Words that the model reads in Mandarin, with characters that sound the same in Cantonese."""
    with open(RESPELL, encoding='utf-8') as f:
        return json.load(f)


def spellings(text, words):
    """Ways to write a text for the model only, best first. The words spoken stay the same."""
    for word, same_sound in words.items():
        text = text.replace(word, same_sound)
    # NOTE the model tends to read 這 in Mandarin, 者 sounds the same in Cantonese (ze2). Often 這 is fine too, so it stays as another try
    return list(dict.fromkeys([text.replace('這', '者').replace('什麼', '甚麼'), text]))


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


class SilenceTrimmer:
    """trim_silence for speech that comes in parts. A pause is held back until more speech follows."""

    def __init__(self, sample_rate):
        self.sample_rate, self.speech, self.sent, self.start = sample_rate, None, 0, None

    def add(self, part, last=False, pad=0.15):
        import librosa
        import numpy as np
        self.speech = part if self.speech is None else np.concatenate([self.speech, part])
        _, (start, end) = librosa.effects.trim(self.speech, top_db=40)
        pad = int(pad * self.sample_rate)
        if self.start is None:
            self.sent = self.start = max(0, start - pad)
        # NOTE before the end only up to the last sound, how long the pause gets is not known yet
        end = max(self.sent, end + pad if last else end)
        ready, self.sent = self.speech[self.sent: end], min(end, len(self.speech))
        return ready


def loudness(speech):
    return float((speech.astype('float64') ** 2).mean() ** 0.5) if len(speech) else 0.0


class Listener:
    """Follows how much speech is still to be heard, to make the next part just in time. Longer parts sound better and cost less."""

    def __init__(self):
        self.until, self.asked, self.cost = 0.0, None, 0.7

    def due(self):
        now = time.time()
        if now < self.until - 1.5 * self.cost - 0.2:
            return False
        self.asked = now
        return True

    def hears(self, seconds):
        now = time.time()
        if self.asked is not None:
            self.cost, self.asked = now - self.asked, None
        self.until = max(self.until, now) + seconds


class Progress:
    """Estimates how much of a text is spoken. Another thread may call value() while speak() runs."""
    TOKENS_PER_CHARACTER = 6

    def __init__(self, model):
        self.model, self.llm_share = model, 0.5
        self.start([])
        model.flow.decoder.estimator.register_forward_pre_hook(self.on_flow_step)

    def start(self, pieces):
        self.lengths, self.done, self.shown = [max(len(i), 1) for i in pieces], 0, 0.0
        self.start_piece()

    def start_piece(self):
        self.steps, self.started, self.flow_started = 0, time.time(), None

    def on_flow_step(self, *_):
        self.flow_started = self.flow_started or time.time()
        self.steps += 1

    def finish_piece(self):
        if self.flow_started and self.steps <= self.model.flow.n_timesteps:
            # the balance between the stages differs a lot between devices, so learn it from the last piece
            self.llm_share = (self.flow_started - self.started) / max(time.time() - self.started, 1e-3)
        self.done += 1
        self.start_piece()

    def value(self):
        lengths, done = self.lengths, self.done
        if done >= len(lengths):
            return 1.0 if lengths else 0.0
        if self.steps:
            piece = self.llm_share + (1 - self.llm_share) * min((self.steps - 1) / self.model.flow.n_timesteps, 1)
        else:
            # NOTE the number of speech tokens is not known in advance, so stop short of the end of the stage
            tokens = sum(len(i) for i in list(self.model.tts_speech_token_dict.values()))
            piece = self.llm_share * min(tokens / (self.TOKENS_PER_CHARACTER * lengths[done]), 0.95)
        # NOTE a sentence that is spoken again starts over, but the progress must not go back
        self.shown = max(self.shown, (sum(lengths[:done]) + piece * lengths[done]) / sum(lengths))
        return self.shown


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
            use_openvino(self.cosyvoice.model, os.path.join(cache, name), args.openvino, args.llm_weights)
        self.cosyvoice.model.flow.n_timesteps = args.flow_steps
        # read the voice recording once, not for every sentence
        self.add_voice()
        self.check = self.load_check()
        self.best_tries, self.words = {}, load_words()
        self.progress = Progress(self.cosyvoice.model)
        self.convert = str
        if not args.keep_simplified:
            from opencc import OpenCC
            self.convert = OpenCC('s2t').convert

    def add_voice(self):
        """Store the voice, once for each Cantonese sentence that the model continues from.

        The instruction alone is not enough for standard written Chinese such as 真心好吃, which often came out in Mandarin.
        The first sentence is written that way too but spoken in Cantonese. The second is everyday Cantonese, for another try.
        Their speech tokens carry no voice, so they fit any recording.
        """
        import torch
        prompt, lead_ins = format_instruct(self.args.instruct), [{'text': '', 'speech_tokens': []}]
        if is_cantonese(prompt):
            with open(LEAD_IN, encoding='utf-8') as f:
                lead_ins = json.load(f)
        self.voices = ['voice{}'.format(i) for i in range(len(lead_ins))]
        for name, lead_in in zip(self.voices, lead_ins):
            self.cosyvoice.add_zero_shot_spk(prompt + lead_in['text'], self.args.prompt_wav, name)
            voice = self.cosyvoice.frontend.spk2info[name]
            tokens = torch.tensor([lead_in['speech_tokens']], dtype=torch.int32, device=self.device)
            voice['llm_prompt_speech_token'] = tokens
            voice['llm_prompt_speech_token_len'] = torch.tensor([tokens.shape[1]], dtype=torch.int32, device=self.device)

    def load_check(self):
        if self.args.tries < 2 or not is_cantonese(self.args.instruct):
            return None
        from cantonese_check import CantoneseCheck
        try:
            return CantoneseCheck()
        except Exception as e:
            # speech still works without it, some sentences may be in Mandarin
            logging.warning('no language check, its model could not be loaded: {}'.format(e))
            return None

    def warm_up(self):
        if self.cosyvoice.model.flow.pad_lengths:
            from cosyvoice.utils.openvino_backend import warm_up
            warm_up(self.cosyvoice.model, self.cosyvoice.frontend.spk2info[self.voices[0]]['flow_prompt_speech_token'].shape[1])
            self.speak('你好。')

    def speak_piece(self, piece, speed, seed, listener=None):
        """Speak one sentence, again if it came out in Mandarin. The model picks at random, so another try often differs.

        Yields the speech in one part. With a listener, in several parts while it is being made, once its start sounds Cantonese.
        """
        import numpy as np
        from cosyvoice.cli.model import WHOLE
        from cosyvoice.utils.common import set_all_random_seed
        check = self.check if re.search('[\u3400-\u9fff]', piece) else None
        # every spelling with every lead-in, so that another try differs in more than the random numbers
        texts = spellings(piece, self.words) if is_cantonese(self.args.instruct) else [piece]
        variants = [(text, voice) for voice in self.voices for text in texts]
        tries = self.args.tries if check else 1
        # NOTE a try always gives the same speech for the same seed, so go straight to the one that was best last time
        known = self.best_tries.get((piece, speed, seed))
        best, best_score, best_attempt, done = np.zeros(0, dtype=np.float32), -1.0, 0, 0
        for attempt in range(tries) if known is None else [known]:
            if done:
                self.progress.start_piece()
            text, voice = variants[attempt % len(variants)]
            set_all_random_seed((seed + attempt) % 2 ** 32)
            if listener:
                parts, trimmer = self.speech_parts(text, voice, speed, listener), SilenceTrimmer(self.sample_rate)
                try:
                    part, last = next(parts)
                    start = trimmer.add(part, last)
                    if not last and (known is not None or not check or
                                     (len(start) * speed >= EARLY_CHECK * self.sample_rate and check.score(start, self.sample_rate) >= CANTONESE_SCORE)):
                        self.remember(piece, speed, seed, attempt)
                        logging.info('sentence of {} characters: {} tries, played early'.format(len(piece), done + 1))
                        yield start
                        for part, last in parts:
                            if self.is_noise(part, trimmer.speech):
                                break
                            yield trimmer.add(part, last)
                        else:
                            return
                        # the same words again in one go, and on from where the good speech ended
                        logging.warning('noise in a sentence of {} characters, making it again'.format(len(piece)))
                        parts.close()
                        set_all_random_seed((seed + attempt) % 2 ** 32)
                        rest = self.speak_whole(text, voice, speed)[len(trimmer.speech):]
                        if self.is_noise(rest, trimmer.speech) and check and check.score(rest, self.sample_rate) < 0.5:
                            rest = rest[:0]
                        yield trimmer.add(rest, last=True)
                        return
                    if not last:
                        # its start may be in Mandarin, so finish it and check all of it
                        parts.send(WHOLE)
                        part, last = next(parts)
                finally:
                    parts.close()
                speech = trim_silence(part, self.sample_rate)
            else:
                speech = trim_silence(self.speak_whole(text, voice, speed), self.sample_rate)
            done += 1
            if known is not None:
                yield speech
                return
            score = check.score(speech, self.sample_rate) if check else 1.0
            if score > best_score:
                best, best_score, best_attempt = speech, score, attempt
            if score >= CANTONESE_SCORE or (done >= SHORT_CLIP_TRIES and len(best) * speed < SHORT_CLIP * self.sample_rate):
                break
        if check:
            self.remember(piece, speed, seed, best_attempt)
            logging.info('sentence of {} characters: {} tries, cantonese score {:.2f}'.format(len(piece), done, best_score))
        yield best

    def remember(self, piece, speed, seed, attempt):
        if len(self.best_tries) >= 10000:
            self.best_tries.clear()
        self.best_tries[piece, speed, seed] = attempt

    def speak_whole(self, text, voice, speed):
        import numpy as np
        outs = self.cosyvoice.inference_zero_shot(text, '', self.args.prompt_wav, zero_shot_spk_id=voice, speed=speed, text_frontend=False)
        return np.concatenate([i['tts_speech'].squeeze(0).numpy() for i in outs])

    def is_noise(self, part, before):
        # NOTE a language model that misses the end of a sentence goes on into loud noise, to its limit of about 0.8 s per character
        return len(part) >= self.sample_rate / 2 and loudness(part) > TOO_LOUD * loudness(trim_silence(before, self.sample_rate))

    def speech_parts(self, text, voice, speed, listener):
        frontend = self.cosyvoice.frontend
        parts = self.cosyvoice.model.tts_parts(listener.due, speed=speed, **frontend.frontend_zero_shot(text, '', self.args.prompt_wav, self.sample_rate, voice))
        try:
            answer = None
            while True:
                part = parts.send(answer)
                answer = yield part and (part[0].squeeze(0).numpy(), part[1])
        except StopIteration:
            pass
        finally:
            parts.close()

    def speak(self, text, speed=1.0, seed=0):
        """Return mono float32 samples, empty if there is nothing to say."""
        import numpy as np
        return np.concatenate([np.zeros(0, dtype=np.float32), *self.speak_parts(text, speed, seed, early=False)])

    def speak_parts(self, text, speed=1.0, seed=0, early=True):
        """Yield mono float32 samples to play one after another, the first as early as possible."""
        pieces = self.cosyvoice.frontend.text_normalize(self.convert(clean_text(text)), split=True)
        # NOTE a second time, numbers and dates are written out in simplified characters
        pieces = [self.convert(i) for i in pieces if i.strip()]
        self.progress.start(pieces)
        listener = Listener() if early else None
        for piece in pieces:
            for part in self.speak_piece(piece, speed, seed, listener):
                if listener:
                    listener.hears(len(part) / self.sample_rate)
                if len(part):
                    yield part
            self.progress.finish_piece()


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
