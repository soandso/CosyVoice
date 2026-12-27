"""Reads the text in a photo and translates it to English, with three models that run on the CPU."""
import base64
import ctypes

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

from glossary import explain
from layout import CJK, Line, blocks, common, join, similarity, split_reading, stacks

READER = ('PaddlePaddle/PaddleOCR-VL-1.8-GGUF', '160d75aebaf1c56c6bd3b8b195e14d2a2b9b52a2',
          'PaddleOCR-VL-1.8-GGUF.gguf', 'PaddleOCR-VL-1.8-GGUF-mmproj.gguf')
TRANSLATOR = ('tencent/Hy-MT3-7B-GGUF', '4447cb3fa166b0a9b7219fe942a7fa979ac46423', 'Hy-MT3-7B-Q4_K_M.gguf')
MAX_SIDE = 3000  # pixels, larger photos are scaled down for reading
MAX_LINES = 80
LINE_HEIGHT = 48  # pixels a line is scaled to for the reader
ORIENTATION = 0x0112  # EXIF tag
CHUNK = 500  # characters translated in one go
PROMPT = ('Translate the following text into English. Note that you should '
          '**only output the translated result without any additional explanation**:\n\n{}')
PROMPT_IN_CONTEXT = ('[Background Information]\n{}\n\nPlease translate the following text into English, taking the provided '
                     'background information into consideration. **Only output the translated result**.\n\n[Source Text]\n{}')


class Cancelled(Exception):
    pass


def download():
    """Return the paths of the model files, fetching them the first time."""
    repo, revision, *names = READER
    paths = [hf_hub_download(repo, name, revision=revision) for name in names]
    repo, revision, name = TRANSLATOR
    return [*paths, hf_hub_download(repo, name, revision=revision)]


def load_photo(file):
    """Return the photo upright and small enough to read, and its full size."""
    image = Image.open(file)
    width, height = image.size
    if image.getexif().get(ORIENTATION, 1) in (5, 6, 7, 8):
        width, height = height, width
    image.draft('RGB', (MAX_SIDE, MAX_SIDE))
    image = ImageOps.exif_transpose(image).convert('RGB')
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR), (width, height)


def crop(photo, line):
    """Cut a line out of the photo and straighten it."""
    scale = LINE_HEIGHT / max(min(line.width, line.height), 1)
    w, h = max(int(line.width * scale), 1), max(int(line.height * scale), 1)
    matrix = cv2.getPerspectiveTransform(line.box, np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32))
    return cv2.copyMakeBorder(cv2.warpPerspective(photo, matrix, (w, h)), 10, 10, 6, 6, cv2.BORDER_REPLICATE)


def stack(crops):
    width = max(c.shape[1] for c in crops)
    return np.vstack([cv2.copyMakeBorder(c, 0, 0, 0, width - c.shape[1], cv2.BORDER_REPLICATE) for c in crops])


def lines_of(text):
    return [line.strip() for line in text.split('\n') if line.strip()]


def chunks(todo):
    """Split blocks into groups that are translated in one go."""
    group, size = [], 0
    for block in todo:
        if group and size + len(block.text) > CHUNK:
            yield group
            group, size = [], 0
        group.append(block)
        size += len(block.text)
    if group:
        yield group


@ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)
def quiet(level, text, user_data):
    pass


class PhotoTranslator:
    def __init__(self, threads):
        import llama_cpp
        from llama_cpp import mtmd_cpp
        from llama_cpp.llama_chat_format import MTMDChatHandler
        from rapidocr import RapidOCR
        reader, projector, translator = download()
        mtmd_cpp.mtmd_log_set(quiet, None)
        mtmd_cpp.mtmd_helper_log_set(quiet, None)
        # lines the fast reader is unsure about are kept, the better reader looks at them again
        self.finder = RapidOCR(params={'Global.text_score': 0.3, 'Global.log_level': 'warning',
                                       'EngineConfig.onnxruntime.intra_op_num_threads': threads})
        # NOTE with mmap, llama.cpp keeps the weights in memory twice on the CPU, as in the file and rearranged for speed
        options = {'n_ctx': 4096, 'n_threads': threads, 'n_threads_batch': threads, 'use_mmap': False, 'verbose': False}
        self.reader = llama_cpp.Llama(reader, chat_handler=MTMDChatHandler(clip_model_path=projector, verbose=False), **options)
        self.translator = llama_cpp.Llama(translator, **options)

    def find(self, photo):
        found = self.finder(photo)
        if found.boxes is None:
            return []
        lines = [Line(box, text.strip(), score) for box, text, score in zip(found.boxes, found.txts, found.scores) if text.strip()]
        # keep the largest lines of a photo with very much text
        return sorted(lines, key=lambda line: -min(line.width, line.height))[:MAX_LINES]

    def read(self, image):
        url = 'data:image/png;base64,' + base64.b64encode(cv2.imencode('.png', image)[1]).decode()
        content = [{'type': 'image_url', 'image_url': {'url': url}}, {'type': 'text', 'text': 'OCR:'}]
        answer = self.reader.create_chat_completion([{'role': 'user', 'content': content}], temperature=0, max_tokens=400)
        return answer['choices'][0]['message']['content'].strip()

    def read_lines(self, photo, lines):
        """Replace the drafts of some lines with a more careful reading."""
        crops = [crop(photo, line) for line in lines]
        if len(lines) > 1:
            texts = split_reading(self.read(stack(crops)), [line.text for line in lines])
            if texts:
                for line, text in zip(lines, texts):
                    line.text = common(text, line.text)
                return
        for line, image in zip(lines, crops):
            text = self.read(image).replace('\n', '')
            # the drafts of vertical lines are less reliable, so they are not used as a check
            if text and len(text) < 3 * len(line.text) + 10 and (line.vertical or similarity(text, line.text) >= 0.3):
                line.text = common(text, line.text)

    def ask(self, prompt, follow):
        """Return the answer to a prompt. The follow function gets the text so far with each step and can stop it."""
        text = ''
        for part in self.translator.create_chat_completion([{'role': 'user', 'content': prompt}], temperature=0, repeat_penalty=1.05,
                                                           max_tokens=1500, stream=True):
            text += part['choices'][0]['delta'].get('content') or ''
            follow(text)
        return text.strip()

    def translate(self, group, job, done, total):
        """Translate some blocks together, so that each one helps with the others. Each line is shown once it is written."""
        texts, prices = zip(*(block.split_price() for block in group))
        source = '\n'.join(texts)

        def show(answers):
            for block, answer, price in zip(group, answers, prices):
                block.translation = join([answer, price])
            job.update(progress=0.5 + 0.5 * (done + min(len(answers), len(group))) / total)

        def follow(text):
            job.check()
            show(lines_of(text[:text.rfind('\n') + 1]))

        answers = lines_of(self.ask(explain(source) + PROMPT.format(source), follow))
        if len(group) == 1:
            answers = [' '.join(answers)]
        elif len(answers) != len(group):
            # it is not clear which line belongs to which block, so ask for them one by one
            for block in group:
                block.translation = None
            answers = []
            for text in texts:
                answer = self.ask(explain(text) + PROMPT_IN_CONTEXT.format(source, text), lambda _: job.check())
                answers.append(' '.join(answer.split()))
                show(answers)
        show(answers)

    def run(self, file, job):
        """Work through one photo and keep the job up to date. The job says when to stop."""
        job.update(state='finding', progress=0.0)
        photo, size = load_photo(file)
        lines = self.find(photo)
        found = blocks(lines)
        job.update(size=size, scale=size[0] / photo.shape[1], blocks=found, state='reading', progress=0.05)
        lines = [line for block in found for line in block.lines if not line.finished]
        done = 0
        for group in stacks(lines):
            job.check()
            self.read_lines(photo, group)
            for line in group:
                line.finished = True
            for block in found:
                block.draft = not all(line.finished for line in block.lines)
            done += len(group)
            job.update(progress=0.05 + 0.45 * done / len(lines))
        for block in found:
            if not CJK.search(block.text):
                block.translation = block.text
        todo = [block for block in found if block.translation is None]
        job.update(state='translating', progress=0.5)
        done = 0
        for group in chunks(todo):
            job.check()
            self.translate(group, job, done, len(todo))
            done += len(group)
        job.update(state='done', progress=1.0)
