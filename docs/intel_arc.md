# CosyVoice2-Yue on Intel Arc (A380)

This fork of [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) runs on Intel GPUs through PyTorch's built-in `xpu` device.

**Status: works on an A380, but slowly.** On one A380 without Resizable BAR, all the tests passed and 3 seconds of speech took about 62 seconds, more than on that computer's CPU (about 19 seconds). Half precision was slower still. Use `--device cpu` for now, or try [OpenVINO](#try-openvino).

## Set up

1. Install the Intel GPU driver, following [Intel's PyTorch prerequisites](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpus.html). PyTorch 2.8 lists Arc A-Series on Windows 11, Ubuntu 24.04, Ubuntu 24.10 and WSL2.
2. Turn on Resizable BAR in your BIOS. Arc cards are much slower without it.
3. Install Python 3.11 and the packages:

   ```sh
   git clone --recursive https://github.com/soandso/cantonese-tts.git
   cd cantonese-tts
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

## Try OpenVINO

PyTorch starts about 1,000 small operations for each speech token, and there are 25 tokens in a second of speech. On the A380 above, one small operation took about 0.36 ms, which accounts for most of the delay. OpenVINO compiles the language model and the flow stage into one graph each, which should avoid that cost.

Use a separate environment. The Intel build of PyTorch brings its own OpenCL files, and OpenVINO crashed next to them on the A380's computer.

```sh
python3.11 -m venv .venv-openvino
source .venv-openvino/bin/activate
pip install "setuptools<80" wheel "numpy==1.26.4" cython
pip install --no-build-isolation -r requirements-openvino.txt
python yue_tts.py --device cpu --openvino CPU --text '今日天氣好好' --prompt-wav my_voice.wav
```

`--openvino CPU` is tested. **`--openvino GPU` has not been run on any card yet.** It needs Intel's OpenCL driver (`intel-opencl-icd` on Ubuntu, `intel-compute-runtime` on Arch). Use it with `--device cpu`, so that PyTorch does not take memory on the card too. `yue_server.py` takes the same options.

The first run converts the model, which takes under a minute, and keeps about 2 GB in `~/.cache/yue-tts`. Delete that folder to undo it. To time each stage, run `python tools/bench_yue.py --device cpu --openvino CPU`.

## What differs from upstream

- The device is picked in the order cuda, xpu, cpu. Set `COSYVOICE_DEVICE` or `--device` to override it.
- On xpu, token sampling and the vocoder's small Fourier transform run on the CPU, as do the two ONNX models that read the voice recording.
- On xpu, the language model decodes with a preallocated cache and the flow stage pads to set lengths, so tensor shapes repeat. Set `COSYVOICE_FIXED_SHAPES=0` to turn this off.
- TensorRT, vLLM and the JIT files are NVIDIA only and are turned off on other devices.
- Checkpoints that carry training counters (`epoch`, `step`), as CosyVoice2-Yue does, load. Upstream rejects them.
- `yue_tts.py` trims long silences that the model sometimes adds at the start or end of a sentence.
- `yue_tts.py` adds the `<|endofprompt|>` token that upstream no longer adds to CosyVoice2 instructions by itself.
