# Photo translation server

Reads Chinese text in a photo, written Cantonese included, and translates it to English on your own computer. It is separate from the speech server: it has its own environment, port and token, and does not use the graphics card.

| Step | Model | Licence |
|---|---|---|
| Find the lines and make a quick draft | [PP-OCRv6 small](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx), through [RapidOCR](https://github.com/RapidAI/RapidOCR) | Apache 2.0 |
| Read them carefully | [PaddleOCR-VL 1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) | Apache 2.0 |
| Translate | [Hy-MT3-7B](https://huggingface.co/tencent/Hy-MT3-7B), 4-bit | Apache 2.0 |

The second reader is needed because PP-OCRv6 has no 喺, 哋, 餸 or 嗰 in its character list.

## Needs

- Memory: 8.3 GB at most in our runs, so give a container 10 GB.
- Disk: 6.5 GB for the models and about 1 GB for the environment.
- Processor: all the threads it is given while it works on a photo (`--threads`, at most 16 by default), next to nothing otherwise.

On 4 cloud processor cores, a 7-item menu took 26 s, a 6-line sign 28 s and a menu of 7 dishes with a price column 39 s, with the first draft after 1 to 2 s. On two Xeon E5-2696 v3 a 7-item menu took 37 s with 8, 12 or 16 threads. Most of that is the translation model writing the English, which is why lines are shown as they are written.

## Install

`llama-cpp-python` is compiled during the install, which needs a C++ compiler and CMake and takes a few minutes. Install it on the computer that will run it, so that it is built for that processor.

```sh
python3 -m venv .venv-photo
.venv-photo/bin/pip install -r photo/requirements.txt
.venv-photo/bin/python photo/server.py --download
.venv-photo/bin/python photo/server.py
```

If the download fails at `cas-server.xethub.hf.co`, set `HF_HUB_DISABLE_XET=1` to use plain HTTPS.

To accept other computers, set `PHOTO_TOKEN` (16 characters or more) and pass `--host 0.0.0.0`. `contrib/photo-translation.service` runs it as a systemd user service.

## Requests

Send `Authorization: Bearer <token>` with everything but `/health` when a token is set.

| Request | Answer |
|---|---|
| `POST /photo`, the image as the body, `Content-Type` `image/jpeg`, `image/png` or `image/webp`, up to 20 MB | `202 {"id": "..."}`, or `503` when four photos are already waiting |
| `GET /photo/<id>` | the job, see below |
| `DELETE /photo/<id>` | cancels the job and forgets it |
| `GET /health` | `{"status": "ok", "token_required": true}` |

Errors are `{"error": "..."}`. Ask for the job about once a second:

```json
{"state": "translating", "progress": 0.5, "width": 3000, "height": 2250, "error": null,
 "blocks": [{"text": "凍檸茶少甜 $22", "translation": null, "draft": false,
             "boxes": [[[120, 80], [610, 95], [608, 150], [118, 136]]]}]}
```

- `state` is `waiting`, `finding`, `reading`, `translating`, `done` or `failed`.
- A block is a sign line, a menu line with its price, or a paragraph, in reading order. The number of blocks and their order do not change once they appear.
- `translation` is filled in block by block during `translating`. It is final once `state` is `done`: until then it can change or go back to null.
- `draft` is true while the text comes from the quick reader.
- `boxes` has the four corners of each line, in pixels of the upright photo, which is `width` by `height`.

Photos are never written to disk. A photo is dropped when its job ends, and the result 10 minutes later.

## Limits

- Tested on images drawn by script, with tilt, blur, noise and uneven light. Not yet on real photos, handwriting or curved signs.
- A blurred 冇 was read as 方, which turned "no Octopus card" into its opposite. Show the photo next to the translation.
- Vertical signs work when the characters of a column are close together. Widely spaced ones are read in the wrong order.
- At most the 80 largest lines of a photo are read.
- `photo/glossary.py` tells the translator about Hong Kong words it gets wrong, such as 西多士. Add more there.

## Tests

```sh
.venv-photo/bin/pip install pytest
.venv-photo/bin/python -m pytest tests/test_photo.py
```
