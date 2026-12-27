# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu, Zhihao Du)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re
import regex
chinese_char_pattern = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003ffff]+')


# whether contain chinese character
def contains_chinese(text):
    return bool(chinese_char_pattern.search(text))


# 7,500,000 -> 7500000, otherwise each group is read as a number of its own
def remove_thousands_separator(text):
    return re.sub(r'(?<![\d,.])\d{1,3}(?:,\d{3})+(?![\d,])', lambda m: m.group().replace(',', ''), text)


# end each line like a sentence, otherwise a title runs into the text below it
def join_lines(text):
    lines = [i.strip() for i in text.splitlines() if i.strip()]
    return ''.join(i if n == len(lines) - 1 or regex.search(r'\p{P}$', i) else i + '。' for n, i in enumerate(lines))


# replace special symbol
def replace_corner_mark(text):
    text = text.replace('²', '平方')
    text = text.replace('³', '立方')
    return text


# remove meaningless symbol
def remove_bracket(text):
    text = text.replace('（', '').replace('）', '')
    text = text.replace('【', '').replace('】', '')
    text = text.replace('`', '').replace('`', '')
    text = text.replace("——", " ")
    return text


# spell Arabic numerals
def spell_out_number(text: str, inflect_parser):
    new_text = []
    st = None
    for i, c in enumerate(text):
        # NOTE isdigit is also true for characters such as ², which inflect reads as zero
        if not c.isdecimal():
            if st is not None:
                num_str = inflect_parser.number_to_words(text[st: i])
                new_text.append(num_str)
                st = None
            new_text.append(c)
        else:
            if st is None:
                st = i
    if st is not None and st < len(text):
        num_str = inflect_parser.number_to_words(text[st:])
        new_text.append(num_str)
    return ''.join(new_text)


# roughly the number of syllables, a latin word counts by its length and any other character as one
def count_syllables(text: str):
    return sum(1 + len(i) // 4 if i[0].isalpha() and i.isascii() else 1 for i in re.findall(r'[A-Za-z]+|\S', text))


# cut text without a sentence end into parts of at most max_len, at commas where possible
def split_long(text: str, length, max_len: int):
    def join(units, limit):
        parts = ['']
        for unit in units:
            if parts[-1] and length(parts[-1] + unit) > limit:
                parts.append('')
            parts[-1] += unit
        return parts

    parts = []
    for clause in re.findall(r'[^，,、]+[，,、]*|[，,、]+', text):
        if length(clause) > max_len:
            # keep words whole, unless a word alone is too long
            words = [w[i: i + max_len] for w in re.findall(r'[!-~]+ ?|.', clause, re.S) for i in range(0, len(w), max_len)]
            parts.extend(join(words, max_len))
        else:
            parts.append(clause)
    return join(parts, max_len)


# split paragrah logic：
# 1. per sentence max len token_max_n, min len token_min_n, merge if last sentence len less than merge_len
# 2. cal sentence len according to lang
# 3. split sentence according to puncatation
# 4. a sentence longer than 1.5 * token_max_n is also split at commas, the model loses track in very long ones
def split_paragraph(text: str, tokenize, lang="zh", token_max_n=80, token_min_n=60, merge_len=20, comma_split=False):
    def calc_utt_length(_text: str):
        if lang == "zh":
            return len(_text)
        else:
            return len(tokenize(_text))

    def should_merge(_text: str):
        if lang == "zh":
            return len(_text) < merge_len
        else:
            return len(tokenize(_text)) < merge_len

    if lang == "zh":
        pounc = ['。', '？', '！', '；', '：', '、', '.', '?', '!', ';']
    else:
        pounc = ['.', '?', '!', ';', ':']
    if comma_split:
        pounc.extend(['，', ','])

    if text == "":
        return []
    if text[-1] not in pounc:
        if lang == "zh":
            text += "。"
        else:
            text += "."

    st = 0
    utts = []
    for i, c in enumerate(text):
        # NOTE i < st when c was already added as a closing quote. The dot in google.com does not end a sentence
        if i >= st and c in pounc and not is_inner_dot(text, i):
            end = i + 1
            if end < len(text) and text[end] in ['"', '”', '」', '』']:
                end += 1
            if i > st:
                utts.append(text[st: end])
            elif utts:
                utts[-1] += text[st: end]
            st = end
    if st < len(text):
        utts.append(text[st:])

    spoken_length = count_syllables if lang == "zh" else calc_utt_length
    max_len = token_max_n + token_max_n // 2
    utts = [i for utt in utts for i in (split_long(utt, spoken_length, token_max_n) if spoken_length(utt) > max_len else [utt])]

    final_utts = []
    cur_utt = ""
    for utt in utts:
        too_long = spoken_length(cur_utt + utt) > max_len
        if cur_utt and (too_long or (calc_utt_length(cur_utt + utt) > token_max_n and calc_utt_length(cur_utt) > token_min_n)):
            final_utts.append(cur_utt)
            cur_utt = ""
        cur_utt = cur_utt + utt
    if len(cur_utt) > 0:
        if should_merge(cur_utt) and len(final_utts) != 0:
            final_utts[-1] = final_utts[-1] + cur_utt
        else:
            final_utts.append(cur_utt)

    return final_utts


# whether text[i] is a dot inside a name or number, such as google.com
def is_inner_dot(text: str, i: int):
    return text[i] == '.' and re.fullmatch(r'[A-Za-z0-9]\.[A-Za-z0-9]', text[max(i - 1, 0): i + 2]) is not None


# remove blank between chinese character
def replace_blank(text: str):
    out_str = []
    for i, c in enumerate(text):
        if c == " ":
            if 0 < i < len(text) - 1 and ((text[i + 1].isascii() and text[i + 1] != " ") and
                                          (text[i - 1].isascii() and text[i - 1] != " ")):
                out_str.append(c)
        else:
            out_str.append(c)
    return "".join(out_str)


def is_only_punctuation(text):
    # Regular expression: Match strings that consist only of punctuation marks or are empty.
    punctuation_pattern = r'^[\p{P}\p{S}\s]*$'
    return bool(regex.fullmatch(punctuation_pattern, text))
