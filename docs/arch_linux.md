# Running as a background service on Arch Linux

No Docker is needed. The service runs as your own user, keeps the model loaded, and only accepts requests from the same computer.

Intel's PyTorch pages list Ubuntu and Windows, not Arch, so this setup is untested on Arch hardware. The Python steps were tested on Linux, on CPU.

## Install

```sh
sudo pacman -Syu --needed git base-devel uv intel-compute-runtime level-zero-loader
git clone --recursive https://github.com/soandso/cantonese-tts.git ~/cantonese-tts
cd ~/cantonese-tts
uv venv --python 3.11 --seed .venv
source .venv/bin/activate
pip install "setuptools<80" wheel "numpy==1.26.4" cython
pip install --no-build-isolation -r requirements-xpu.txt
```

`uv` supplies Python 3.11, because the pinned packages do not support Arch's own newer Python. On a machine without an Intel Arc card, the two `intel-compute-runtime level-zero-loader` packages are optional.

Then do the checks in [intel_arc.md](intel_arc.md#check-the-card). If the card is not found, add yourself to the `render` group with `sudo usermod -aG render $USER` and log in again.

## Start it at login

Put your voice recording at `~/cantonese-tts/my_voice.wav`, then:

```sh
mkdir -p ~/.config/systemd/user
cp contrib/yue-tts.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now yue-tts
journalctl --user -u yue-tts -f      # wait for "ready on http://127.0.0.1:50050"
```

The first start downloads about 4 GB of model files.

## Use it

```sh
curl -H 'Content-Type: application/json' -d '{"text": "唔該，請問去中環點行呀？"}' http://127.0.0.1:50050/tts -o out.wav
pw-play out.wav
```

## Without an Arc card

It also runs on the CPU, using about 6 GB of memory. On a 4-core cloud machine it took about 5 seconds to make each second of speech. Integrated graphics such as Iris Xe are not on PyTorch's list of tested Intel GPUs. If PyTorch picks one up and fails, add `--device cpu` to `ExecStart` in the service file.
