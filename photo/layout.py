"""Puts the lines found in a photo into reading order and groups them into blocks: sign lines, menu lines, paragraphs."""
import difflib
import re

import numpy as np

CJK = re.compile('[\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af]')
PRICE = re.compile(r'(.*[^\s$＄])\s*([$＄]\s*\d[\d.,]*)')
CANTONESE = '𨋢𡃁𠝹𠮶𡁻𢱕𠸎𡃉𨳒𥄫'  # rare in general but used in Cantonese
SENTENCE_END = '。！？!?：:'
WRAPPED = 15  # a line with fewer characters is taken as complete, not as part of a paragraph
STACK = 6  # lines read together, which is faster and gives the reader context


class Line:
    """One line of text: its corners in the photo and what has been read so far."""

    def __init__(self, box, text, score=0.0):
        self.box = np.asarray(box, dtype=np.float32)
        self.text = text
        # the fast reader is good at prices and phone numbers
        self.finished = score > 0.9 and not CJK.search(text)
        self.width = float(np.linalg.norm(self.box[1] - self.box[0]))
        self.height = float(np.linalg.norm(self.box[3] - self.box[0]))
        self.vertical = self.height > 1.5 * self.width
        self.left = self.top = self.right = self.bottom = 0.0


class Block:
    def __init__(self, lines):
        self.lines, self.draft, self.translation = lines, True, None

    @property
    def text(self):
        return join([line.text for line in self.lines])

    def split_price(self):
        """Return the text to translate and the price at its end, which only has to be copied."""
        lines = [line.text for line in self.lines]
        words = len(lines)
        while words > 1 and not CJK.search(lines[words - 1]):
            words -= 1
        text, price = join(lines[:words]), join(lines[words:])
        match = PRICE.fullmatch(text)
        if match and not price:
            text, price = match.groups()
        return text, price


def join(texts):
    """Join pieces of a block, with a space only next to letters and digits."""
    joined = ''
    for text in texts:
        if joined and text and (joined[-1].isascii() or text[0].isascii()):
            joined += ' '
        joined += text
    return joined


def level(lines):
    """Measure where the lines are as if the photo was held straight."""
    flat = [line for line in lines if not line.vertical]
    edges = [line.box[1] - line.box[0] for line in flat] or [line.box[1] - line.box[0] for line in lines]
    angle = np.median([np.arctan2(y, x) for x, y in edges])
    c, s = np.cos(-angle), np.sin(-angle)
    for line in lines:
        x, y = (line.box @ np.array([[c, s], [-s, c]])).T
        line.left, line.right = float(x.min()), float(x.max())
        line.top, line.bottom = float(y.min()), float(y.max())


def rows(lines):
    """Split horizontal lines into rows, from top to bottom and left to right."""
    found = []
    for line in sorted(lines, key=lambda x: (x.top + x.bottom) / 2):
        middle = (line.top + line.bottom) / 2
        if found:
            last = found[-1][-1]
            if abs(middle - (last.top + last.bottom) / 2) < 0.5 * min(line.height, last.height):
                found[-1].append(line)
                continue
        found.append([line])
    return [sorted(row, key=lambda x: x.left) for row in found]


def continues(line, following, column):
    """Tell whether a sentence runs on from this line into the next one."""
    return (len(line.text) >= WRAPPED
            and line.text[-1] not in SENTENCE_END
            and max(line.height, following.height) < 1.35 * min(line.height, following.height)
            and abs(line.left - following.left) < 1.5 * line.height
            and following.top - line.bottom < line.height
            and line.right - line.left > 0.9 * column)


def blocks(lines):
    """Group lines into blocks in reading order. The groups stay the same when better text replaces the drafts."""
    if not lines:
        return []
    level(lines)
    grouped = []
    for row in rows([line for line in lines if not line.vertical]):
        for i, line in enumerate(row):
            # a price or number belongs to the item on its left
            if i and not CJK.search(line.text) and CJK.search(grouped[-1].text):
                grouped[-1].lines.append(line)
            else:
                grouped.append(Block([line]))
    merged = []
    for block in grouped:
        last = merged[-1] if merged else None
        if last and len(block.lines) == 1:
            width = max(line.right - line.left for line in last.lines + block.lines)
            if continues(last.lines[-1], block.lines[0], width):
                last.lines.append(block.lines[0])
                continue
        merged.append(block)
    # columns of vertical writing go from right to left
    columns = [Block([line]) for line in sorted((x for x in lines if x.vertical), key=lambda x: -x.right)]
    if columns and merged and min(b.lines[0].top for b in columns) < merged[0].lines[0].top:
        return columns + merged
    return merged + columns


def stacks(lines):
    """Split lines into groups to read in one go. Vertical lines are read on their own."""
    group = []
    for line in lines:
        shape = line.width / max(line.height, 1)
        if group and (line.vertical or len(group) == STACK or not 0.5 < shape / (group[0].width / max(group[0].height, 1)) < 2):
            yield group
            group = []
        group.append(line)
        if line.vertical:
            yield group
            group = []
    if group:
        yield group


def similarity(a, b):
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def common(text, draft):
    """Undo rare characters that the better reader sometimes gives for everyday ones, such as a variant of 羅."""
    if not any(ord(c) > 0xffff and c not in CANTONESE for c in text):
        return text
    fixed = ''
    for tag, a, b, c, d in difflib.SequenceMatcher(None, draft, text, autojunk=False).get_opcodes():
        old, new = draft[a:b], text[c:d]
        if tag == 'replace' and len(old) == len(new):
            new = ''.join(x if ord(y) > 0xffff and y not in CANTONESE else y for x, y in zip(old, new))
        fixed += new
    return fixed


def split_reading(text, drafts):
    """Divide the text read from stacked lines among the lines, using the drafts as a guide. None if they do not match."""
    pieces = [piece.strip() for piece in text.split('\n') if piece.strip()]
    if len(pieces) != len(drafts):
        # the reader joined or split lines, so find each draft's end in the text
        whole, read = ''.join(drafts), ''.join(pieces)
        matches = difflib.SequenceMatcher(None, whole, read, autojunk=False).get_matching_blocks()
        ends, position = [0], 0
        for draft in drafts[:-1]:
            position += len(draft)
            a = b = 0
            for match in matches:
                if match.a >= position:
                    # inside a stretch that was read differently
                    b = min(b + position - a, match.b)
                    break
                a, b = match.a + match.size, match.b + match.size
                if a >= position:
                    b -= a - position
                    break
            ends.append(b)
        ends.append(len(read))
        pieces = [read[start:end].strip() for start, end in zip(ends, ends[1:])]
    if any(similarity(piece, draft) < 0.4 for piece, draft in zip(pieces, drafts)):
        return None
    return pieces
