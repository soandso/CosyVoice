# CosyVoice2-Yue on Intel Arc (A380)

This fork of [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) runs on Intel GPUs through PyTorch's built-in `xpu` device.

**Status: not yet run on a real A380.** The real CosyVoice2-Yue model produces Cantonese speech with this code and the Intel build of PyTorch 2.8, but only on CPU so far. Run the checks below on your card first.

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

## What differs from upstream

- The device is picked in the order cuda, xpu, cpu. Set `COSYVOICE_DEVICE` or `--device` to override it.
- On xpu, token sampling and the vocoder's small Fourier transform run on the CPU, as do the two ONNX models that read the voice recording.
- On xpu, the language model decodes with a preallocated cache and the flow stage pads to set lengths, so tensor shapes repeat. Set `COSYVOICE_FIXED_SHAPES=0` to turn this off.
- TensorRT, vLLM and the JIT files are NVIDIA only and are turned off on other devices.
- Checkpoints that carry training counters (`epoch`, `step`), as CosyVoice2-Yue does, load. Upstream rejects them.
- `yue_tts.py` trims long silences that the model sometimes adds at the start or end of a sentence.
- `yue_tts.py` adds the `<|endofprompt|>` token that upstream no longer adds to CosyVoice2 instructions by itself.
