# CosyVoice2-Yue on Intel Arc (A380)

This fork of [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) runs on Intel GPUs through PyTorch's built-in `xpu` device.

**Status: works on an A380, best with [OpenVINO](#use-openvino-on-the-a380).** On one A380 without Resizable BAR, plain PyTorch took about 480 ms per speech token, slower than that computer's CPU. OpenVINO took about 22 ms. There are 25 tokens in a second of speech.

## Set up

1. Install the Intel GPU driver, following [Intel's PyTorch prerequisites](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpus.html). PyTorch 2.8 lists Arc A-Series on Windows 11, Ubuntu 24.04, Ubuntu 24.10 and WSL2.
2. Turn on Resizable BAR in your BIOS. Arc cards are much slower without it.
3. Install Python 3.11 and the packages:

   ```sh
   git clone --recursive https://github.com/soandso/CosyVoice.git
   cd CosyVoice
   python3.11 -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install "setuptools<80" wheel "numpy==1.26.4" cython
   pip install --no-build-isolation -r requirements-xpu.txt
   ```

On Arch Linux, follow [arch_linux.md](arch_linux.md) instead, which also sets up a background service.

## Check the card

```sh
python -c "import torch; print(torch.xpu.is_available(), torch.xpu.get_device_name(0))"
python -m pytest tests -v
```

The first command should print `True` and the card's name. The tests use random weights, so they need no model download. `test_gpu_matches_cpu` and `test_fp16` must pass, not be skipped.

## Speak Cantonese

```sh
python yue_tts.py --text '今日天氣好好，不如出去行下啦。' --prompt-wav my_voice.wav --out out.wav
```

`my_voice.wav` is a clean recording of the voice to copy, up to 30 seconds, 16 kHz or higher. Use a voice you have the right to copy. The first run downloads about 4 GB of model files.

The last lines show the speed and peak GPU memory. An `rtf` below 1 is faster than real time. Add `--fp16` if memory is short, and compare the sound, because half precision can change it.

If it is slow, `python tools/bench_yue.py` times each stage and compares the settings.

## Use OpenVINO on the A380

PyTorch starts about 1,000 small operations for each speech token, and on the A380 above each took about 0.36 ms to start. OpenVINO compiles the language model and the flow stage into one graph each, which avoids most of that. PyTorch still runs the rest, on the CPU.

It needs Intel's OpenCL driver (`intel-opencl-icd` on Ubuntu, `intel-compute-runtime` on Arch) and is tested in its own environment:

```sh
python3.11 -m venv .venv-openvino
source .venv-openvino/bin/activate
pip install "setuptools<80" wheel "numpy==1.26.4" cython
pip install --no-build-isolation -r requirements-openvino.txt
python yue_tts.py --device cpu --openvino GPU --text '今日天氣好好' --prompt-wav my_voice.wav
```

Measured on the A380, for 1.6 seconds of speech:

| Stage | PyTorch on the A380 | OpenVINO on the A380 |
| --- | --- | --- |
| Language model, per token | about 480 ms | 22 ms |
| Flow, for a length seen before | not measured at this length | 0.56 s |
| Flow, for a new length | not measured at this length | 2.1 s |

It used about 1 GB of the card's memory. With the model loaded, a short sentence of 3.6 seconds took about 4.5 seconds. Because new lengths are slow, `yue_server.py` prepares a set of lengths when it starts, and the flow stage pads to them. With that, new sentences are as fast as repeated ones.

With 8 bit weights for the language model, 5 flow steps and the vocoder on the card too, which are the defaults now, 5.7 seconds of speech took 3.4 to 3.9 seconds. That is before the language check.

### Hear speech while it is being made

Send `"stream": true` to `/tts` to get the speech in parts, as raw samples (16 bit little endian, 24 kHz, mono). The web page does this. The first part is about 1.4 seconds long, and it is sent once it sounds Cantonese to the language check. If the check is unsure, the sentence is made in full and checked as before. A sentence that turns to Mandarin after its first part is not caught. In 162 test clips, checking only the first 1.3 seconds passed 0 of the 38 clips that fail the full check.

On an A380 the first version of this sometimes ran on into loud noise, because the language model gave different results while the flow ran at the same time. Now only one model runs at a time. If a part is still much louder than the speech before it, the sentence is made again in one go and continues from there.

When making the speech fails halfway, the answer ends without the usual end mark, so clients see a broken connection and not a short clip. To stop early, close the connection.

### Options

`yue_server.py` takes the same options. `--openvino CPU` runs these stages on the CPU instead. `--llm-weights f16 --flow-steps 10` gives the slower, uncompressed version. The first run converts the model, which takes under a minute, and keeps about 2 GB in `~/.cache/yue-tts`. Delete that folder to undo it. To time each stage, run `python tools/bench_yue.py --device cpu --openvino GPU`.

### If OpenVINO crashes in a container

OpenVINO 2026.5.1 crashes with messages such as `free(): invalid next size` when the CPU numbers it is given have gaps, as in some Proxmox containers. Check with:

```sh
cat /sys/devices/system/cpu/online      # "0-7" is fine, "3,6,26,29" is not
```

Give only the speech service a list without gaps. Use as many CPUs as the container has:

```sh
echo 0-7 | sudo tee /etc/yue-tts-cpus
```

Then add this to the `[Service]` part of a system service in `/etc/systemd/system`, and restart it:

```ini
BindReadOnlyPaths=/etc/yue-tts-cpus:/sys/devices/system/cpu/online
```

This is in use in the A380's container. For a single command, use `sudo unshare -m`, then `mount --bind /etc/yue-tts-cpus /sys/devices/system/cpu/online` in that shell.

## What differs from upstream

- The device is picked in the order cuda, xpu, cpu. Set `COSYVOICE_DEVICE` or `--device` to override it.
- On xpu, token sampling and the vocoder's small Fourier transform run on the CPU, as do the two ONNX models that read the voice recording.
- On xpu, the language model decodes with a preallocated cache and the flow stage pads to set lengths, so tensor shapes repeat. Set `COSYVOICE_FIXED_SHAPES=0` to turn this off.
- TensorRT, vLLM and the JIT files are NVIDIA only and are turned off on other devices.
- Checkpoints that carry training counters (`epoch`, `step`), as CosyVoice2-Yue does, load. Upstream rejects them.
- `yue_tts.py` trims long silences that the model sometimes adds at the start or end of a sentence.
- `yue_tts.py` gives the model a short Cantonese example (`asset/cantonese_lead_in.json`) before each text. Without it, lines in standard written Chinese such as 真心好吃 often came out in Mandarin.
- It then checks the language of each sentence with SenseVoice Small (240 MB, downloaded once, runs on cpu) and speaks it again if it sounds Mandarin, up to `--tries` times (5). If none passes, it keeps the closest one, so a few short lines can still come out in Mandarin. Clips under a second get 3 tries, because the check is unsure about them. A sentence spoken before goes straight to its best try, until the server restarts. `--tries 1` turns the check off.
- `asset/cantonese_respell.json` lists words that still come out in Mandarin, with characters that sound the same in Cantonese, such as 椒牌 for 招牌. Only the model sees them. Add a word there and restart the server.
- `yue_tts.py` adds the `<|endofprompt|>` token that upstream no longer adds to CosyVoice2 instructions by itself.
