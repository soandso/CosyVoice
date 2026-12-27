"""Tells whether a clip is spoken in Cantonese, with the language output of SenseVoice Small (240 MB, runs on cpu)."""
import os

import numpy as np

REPO, REVISION = 'csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17', '2365baeacb507f821a0c8120fcee3d484dba7a07'
SAMPLE_RATE = 16000
# rows of the language output, see tokens.txt of the model
MANDARIN, CANTONESE = 24884, 24888


class CantoneseCheck:
    def __init__(self, path=None):
        import onnxruntime
        if not path:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(REPO, 'model.int8.onnx', revision=REVISION)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        self.session = onnxruntime.InferenceSession(path, options, providers=['CPUExecutionProvider'])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.mean, self.scale = [np.array(meta[i].split(','), dtype=np.float32) for i in ['neg_mean', 'inv_stddev']]
        self.text_norm = int(meta['without_itn'])

    def features(self, speech, sample_rate):
        import torch
        import torchaudio
        speech = torch.from_numpy(np.asarray(speech, dtype=np.float32))[None]
        speech = torchaudio.functional.resample(speech, sample_rate, SAMPLE_RATE) * 32768
        frames = torchaudio.compliance.kaldi.fbank(speech, num_mel_bins=80, window_type='hamming', snip_edges=False, sample_frequency=SAMPLE_RATE).numpy()
        # NOTE the model reads 7 frames at a time, every 6 frames
        count = max(1, (len(frames) - 7) // 6 + 1)
        index = np.minimum(np.arange(count)[:, None] * 6 + np.arange(7), len(frames) - 1)
        return (frames[index].reshape(count, -1) + self.mean) * self.scale

    def score(self, speech, sample_rate):
        """How much more likely Cantonese is than Mandarin, from 0 to 1."""
        x = self.features(speech, sample_rate)
        inputs = {'x': x[None], 'x_length': [len(x)], 'language': [0], 'text_norm': [self.text_norm]}
        inputs = {k: v if k == 'x' else np.array(v, dtype=np.int32) for k, v in inputs.items()}
        logits = self.session.run(None, inputs)[0][0, 0]
        return float(1 / (1 + np.exp(np.clip(logits[MANDARIN] - logits[CANTONESE], -50, 50))))
