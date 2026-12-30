"""Times each stage of CosyVoice2-Yue, to find what is slow on a device. Makes no audio.

python tools/bench_yue.py                      # downloads the model if needed
python tools/bench_yue.py --model DIR --quick  # skip the half precision runs
"""
import argparse
import os
import sys
import time

os.environ.setdefault('PYTORCH_ENABLE_XPU_FALLBACK', '1')
ROOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path[:0] = [ROOT_DIR, os.path.join(ROOT_DIR, 'third_party/Matcha-TTS')]


def main():
    from yue_tts import YueTTS, add_model_args, format_instruct
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(parser)
    parser.set_defaults(tries=1)
    for action in parser._actions:
        if action.dest == 'prompt_wav':
            action.required, action.default = False, os.path.join(ROOT_DIR, 'asset/zero_shot_prompt.wav')
    parser.add_argument('--tokens', type=int, default=75, help='speech tokens to make, 25 is one second')
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()

    import torch
    from cosyvoice.utils.common import set_all_random_seed
    from cosyvoice.utils.device import autocast
    import logging
    tts = YueTTS(args)
    logging.disable(logging.CRITICAL)
    model, device = tts.cosyvoice.model, tts.device

    def timed(run):
        start = time.time()
        result = run()
        if device.type != 'cpu':
            getattr(torch, device.type).synchronize()
        return time.time() - start, result

    def best(run, repeat=3):
        return min(timed(run)[0] for _ in range(repeat))

    print('torch {} on {}'.format(torch.__version__, device))
    if args.openvino:
        print('openvino {}, {} language model, {} flow steps'.format(args.openvino, args.llm_weights, args.flow_steps))
    if device.type == 'xpu':
        print(torch.xpu.get_device_properties(device))

    # raw speed of the device
    small, copied = torch.ones(64, 64, device=device), torch.ones(16 * 1024 * 1024)
    for dtype in [torch.float32, torch.float16] if device.type != 'cpu' else [torch.float32]:
        big = torch.ones(2048, 2048, device=device, dtype=dtype)
        print('matmul {}: {:.0f} GFLOPS'.format(dtype, 10 * 2 * 2048 ** 3 / best(lambda big=big: [big @ big for _ in range(10)]) / 1e9))
    print('small operation: {:.1f} us'.format(best(lambda: [small + 1 for _ in range(1000)]) * 1000))
    print('copy to device: {:.1f} GB/s'.format(copied.numel() * 4 / best(lambda: copied.to(device)) / 1e9))
    print('read one value back: {:.1f} us'.format(best(lambda: [small[0, 0].item() for _ in range(200)]) * 5000))

    x = tts.cosyvoice.frontend.frontend_instruct2('今日天氣好好，不如出去行下啦。', format_instruct(args.instruct), args.prompt_wav, tts.sample_rate, '')
    prompt_token, prompt_feat = x['flow_prompt_speech_token'].to(device), x['prompt_speech_feat'].to(device)

    def llm(extra):
        # extra repeats text, so the input has a length not seen before
        text = torch.concat([x['prompt_text'], x['text'], x['text'][:, :extra]], dim=1).to(device)
        lm = model.llm
        lm_input = torch.concat([lm.llm_embedding.weight[lm.sos].reshape(1, 1, -1), lm.llm.model.model.embed_tokens(text),
                                 lm.llm_embedding.weight[lm.task_id].reshape(1, 1, -1)], dim=1)
        times, start = [], time.time()
        # NOTE min_len above max_len, so the end token is never picked and the run has a set length
        for _ in lm.inference_wrapper(lm_input, 25, args.tokens + 1, args.tokens, ''):
            times.append(time.time() - start)
            start = time.time()
        return times

    def flow(length):
        token = torch.randint(0, 6561, (1, length), generator=torch.Generator().manual_seed(0)).to(device)
        return model.flow.inference(token=token, token_len=torch.tensor([length]).to(device), prompt_token=prompt_token,
                                    prompt_token_len=torch.tensor([prompt_token.shape[1]]).to(device), prompt_feat=prompt_feat,
                                    prompt_feat_len=torch.tensor([prompt_feat.shape[1]]).to(device), embedding=x['flow_embedding'].to(device),
                                    streaming=False, finalize=True)[0]

    for fp16 in [False] if args.quick or args.openvino or device.type == 'cpu' else [False, True]:
        for fixed in '0' if args.openvino else '01':
            os.environ['COSYVOICE_FIXED_SHAPES'] = fixed
            print('\n== {}, fixed shapes {} =='.format('fp16' if fp16 else 'fp32', 'on' if fixed == '1' else 'off'))
            with torch.inference_mode(), autocast(device, fp16):
                for name, extra in [('first run', 0), ('same length again', 0), ('new length', 3)]:
                    set_all_random_seed(0)
                    times = llm(extra)
                    print('llm  {:18} first token {:7.0f} ms, then {:7.1f} ms per token (slowest {:.0f} ms)'.format(
                        name, times[0] * 1000, sum(times[1:]) / len(times[1:]) * 1000, max(times[1:]) * 1000))
                for name, length in [('first run', args.tokens), ('same length again', args.tokens), ('new length', args.tokens + 2)]:
                    seconds, mel = timed(lambda length=length: flow(length))
                    with torch.autocast(device.type, enabled=False):
                        hift_seconds, _ = timed(lambda mel=mel: model.hift.inference(speech_feat=mel.float()))
                    print('flow {:18} {:7.2f} s    vocoder {:7.2f} s    for {:.1f} s of speech'.format(name, seconds, hift_seconds, length / 25), flush=True)

    if args.openvino:
        print('\n== whole sentences, without the language check ==')
        seconds, _ = timed(tts.warm_up)
        print('warm up {:.1f} s'.format(seconds))
        for text in ['真心好吃！', '今日天氣好好，不如出去行下啦。', '我哋聽日朝早喺車站見面，跟住一齊去海邊影相，好唔好呀？']:
            for _ in range(2):
                seconds, speech = timed(lambda text=text: tts.speak(text))
                print('{:.1f} s of speech in {:.2f} s'.format(len(speech) / tts.sample_rate, seconds), flush=True)
            # each part must arrive before the ones before it have been heard, or there is a gap
            start, length, gaps, first = time.time(), 0.0, 0.0, None
            for part in tts.speak_parts(text):
                now = time.time() - start
                first = first or now
                gaps += max(0.0, now - first - length - gaps)
                length += len(part) / tts.sample_rate
            print('    early: first sound after {:.2f} s, all after {:.2f} s, gaps {:.2f} s'.format(first, time.time() - start, gaps), flush=True)


if __name__ == '__main__':
    main()
