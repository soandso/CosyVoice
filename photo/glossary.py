"""Hong Kong words that the translation model gets wrong or puts oddly. It is told about the ones that are in a photo."""
TERMS = {
    '八達通': 'Octopus card',
    '西多士': 'Hong Kong-style French toast',
    '絲襪奶茶': 'Hong Kong-style milk tea',
    '凍檸茶': 'iced lemon tea',
    '鴛鴦': 'coffee with milk tea',
    '例湯': 'soup of the day',
    '雲吞': 'wonton',
    '羅漢齋': "Buddha's delight (mixed vegetables)",
    '菠蘿包': 'pineapple bun',
    '蛋撻': 'egg tart',
    '豉汁': 'black bean sauce',
    '叉燒': 'char siu',
    '乾炒牛河': 'dry-fried beef ho fun',
    '魷魚鬚': 'squid tentacles',
    '魚蛋': 'fish balls',
    '腸粉': 'rice noodle rolls',
    '燒賣': 'siu mai',
    '蝦餃': 'har gow (shrimp dumplings)',
    '走青': 'no spring onion',
    '蚊': 'dollars',
    '少甜': 'less sugar',
    '加底': 'extra noodles or rice',
    '收早': 'closing early',
    '跌打': 'bone-setting',
    '𨋢': 'lift',
}


def explain(text):
    """Return the part of a prompt that explains the terms in a text, or nothing."""
    known = ['{} translates to {}'.format(term, english) for term, english in TERMS.items() if term in text]
    return 'Reference the following translations:\n{}\n\n'.format('\n'.join(known)) if known else ''
