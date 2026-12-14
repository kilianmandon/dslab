"""Detect degenerate ("garbled") model output: long verbatim loops, Hangul/Thai/Cyrillic runs, or
CJK runs in the answer text. Seen with Gemma on the SwissAI endpoint under heavy load (token salad
such as 'la la laL로 la나나나'); the check is model independent. CJK in the reasoning text is allowed
(some models think in Chinese)."""
import re

_LOOP = re.compile(r'(\S.{6,60}?)\1{7,}', re.S)          # >= 8 verbatim repeats of a 8-60 char unit
_RARE = re.compile(r'[Ѐ-ӿ฀-๿ᄀ-ᇿ가-힯]{4,}')   # Cyrillic, Thai, Hangul
_CJK = re.compile(r'[぀-ヿ一-鿿]{6,}')
_TOKENS = re.compile(r'<unused\d+>|<start_of_turn>|<end_of_turn>|<\|"\|>')


def _loop(text):
    for m in _LOOP.finditer(text):
        unit = m.group(1)
        if len(m.group(0)) >= 200 and len(set(unit.strip())) >= 3 and re.search(r'[A-Za-zÀ-￿]', unit):
            return True
    return False


def garbled(response, thinking=''):
    """Reason string if the output looks degenerate, else None."""
    response, thinking = response or '', thinking or ''
    for name, text in (('response', response), ('thinking', thinking)):
        if _loop(text):
            return f'loop in {name}'
        if _RARE.search(text):
            return f'foreign-script run in {name}'
    if _CJK.search(response):
        return 'CJK run in response'
    if _TOKENS.search(response):
        return 'template token in response'
    return None
