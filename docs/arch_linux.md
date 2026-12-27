# Running as a background service on Arch Linux

No Docker is needed. The service runs as your own user, keeps the model loaded, and only accepts requests from the same computer unless you [open it up](#use-it-from-another-computer).

Intel's PyTorch pages list Ubuntu and Windows, not Arch, so this setup is untested on Arch hardware. The Python steps were tested on Linux, on CPU.

## Install

```sh
sudo pacman -Syu --needed git base-devel uv intel-compute-runtime level-zero-loader
git clone --recursive https://github.com/soandso/CosyVoice.git ~/CosyVoice
cd ~/CosyVoice
uv venv --python 3.11 --seed .venv
source .venv/bin/activate
pip install "setuptools<80" wheel "numpy==1.26.4" cython
pip install --no-build-isolation -r requirements-xpu.txt
```

`uv` supplies Python 3.11, because the pinned packages do not support Arch's own newer Python. On a machine without an Intel Arc card, the two `intel-compute-runtime level-zero-loader` packages are optional.

Then do the checks in [intel_arc.md](intel_arc.md#check-the-card). If the card is not found, add yourself to the `render` group with `sudo usermod -aG render $USER` and log in again.

## Start it at login

Put your voice recording at `~/CosyVoice/my_voice.wav`, then:

```sh
mkdir -p ~/.config/systemd/user
cp contrib/yue-tts.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now yue-tts
journalctl --user -u yue-tts -f      # wait for "ready on http://127.0.0.1:50050"
```

The first start downloads about 4 GB of model files.

## Use it

Open <http://127.0.0.1:50050> in a browser, type some Cantonese and press **Speak**. Or from a terminal:

```sh
curl -H 'Content-Type: application/json' -d '{"text": "唔該，請問去中環點行呀？"}' http://127.0.0.1:50050/tts -o out.wav
pw-play out.wav
```

## Use it from another computer

On the computer that runs the service, make a token:

```sh
(umask 077; echo "YUE_TTS_TOKEN=$(openssl rand -hex 32)" > ~/.config/yue-tts.env)
```

Add `--host` and the address to listen on to `ExecStart` in the service file. Use the machine's Tailscale address to accept only your Tailscale network, or `0.0.0.0` for every network it is on. The server refuses to start on a network address without a token. Then run `systemctl --user daemon-reload` and `systemctl --user restart yue-tts`.

From the other computer, open `http://HOST:50050` in a browser and enter the token once. Or from a terminal, with `HOST` and `TOKEN` set to yours:

```sh
curl -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d '{"text": "你好"}' "http://$HOST:50050/tts" -o out.wav
```

The server does not encrypt traffic. Tailscale does, so prefer it, and do not open the port to the internet.

To speak text from web pages, add the [Chrome extension](chrome_extension.md).

To offer an Android app on the page, put its file at `~/.local/share/yue-tts/speak-cantonese.apk` in the home of the user that runs the service, or set `YUE_TTS_APK` to its path. Installed copies of the app compare the checksum in `/health` with their own and update themselves from the same file, so replacing the file is enough to release a new version.

## Without an Arc card

It also runs on the CPU, using about 6 GB of memory. On a 4-core cloud machine it took about 5 seconds to make each second of speech. Integrated graphics such as Iris Xe are not on PyTorch's list of tested Intel GPUs. If PyTorch picks one up and fails, add `--device cpu` to `ExecStart` in the service file.
