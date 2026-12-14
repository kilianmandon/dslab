"""Find problems and split them into subparts (a), b), ...) from PDF page text, without a model.

Exams mark a problem with "N)" at the start of a line (or "N)a)", "Na)") and its subparts with
"a)", "b)", ... or "Na)" / "N a)" / "(a)". Look-alikes inside subparts: numbered lists "1) 2)",
roman numerals "i) ii)", multiple-choice options "(a) (b)", repeated letters. Hence:
  - a line "M)" starts problem M only if the next numbered or lettered marker after it is not
    "M+1)" (that would be a numbered list), and problem starts must increase;
  - a subpart marker is accepted only if it is the NEXT expected letter (one skipped letter is
    tolerated); everything else stays in the current subpart.

    problem_starts(pages, numbers)  -> {number: (page, line_index)} for the problem numbers found
    split_problem(pages, number, next_number=None)
        -> {"intro": str, "parts": [{"label": "a", "text": str, "page": int}, ...], "found_start": bool}

pages: list of (page_number, text), text from page.get_text("text", sort=True) like the solver input.
"""
import re
import string

LETTERS = string.ascii_lowercase
# optional problem number, optional "(", one letter, ")"   e.g. "a)", "1a)", "1 a)", "(a)", "3)a)"
_PART = re.compile(r"^\s{0,8}(?:(\d{1,2})\s*\)?\s*)?\(?([a-z])\)(?!\))")
_NUMBER = re.compile(r"^\s{0,8}(\d{1,2})\s*\)")
_STARTS_WITH_LETTER = re.compile(r"^\s{0,8}\d{1,2}\s*\)?\s*\(?[a-z]\)")


def _lines(pages):
    return [(page, line) for page, text in pages for line in text.split("\n")]


def _is_start(lines, i, number):
    line = lines[i][1]
    if re.match(rf"^\s{{0,8}}{number}\s*[a-z]\)", line):          # "2a) ..." starts problem 2 directly
        return True
    m = _NUMBER.match(line)
    if not m or int(m.group(1)) != number:
        return False
    if _STARTS_WITH_LETTER.match(line):                           # "2) a) ..." / "2)a)"
        return True
    for _, nxt in lines[i + 1:]:                                   # next marker decides: list or problem
        n = _NUMBER.match(nxt)
        if n and not _STARTS_WITH_LETTER.match(nxt):
            return int(n.group(1)) != number + 1
        if _PART.match(nxt):
            return True
    return True


def problem_starts(pages, numbers):
    lines, found, after = _lines(pages), {}, -1
    for number in numbers:
        i = next((i for i in range(after + 1, len(lines)) if _is_start(lines, i, number)), None)
        if i is not None:
            found[number] = (lines[i][0], i)
            after = i
    return found


def split_problem(pages, problem_number, next_problem_number=None, max_gap=1, all_numbers=None, expected=None):
    """all_numbers: every problem number of the exam in order; starts are then found in order
    over all problems (more robust when pages before this problem contain "N)" list items).

    expected: the subpart letters known to exist, in order (e.g. from a rubric). A marker is then
    accepted only if it is the next expected letter, however many letters lie in between; the
    result gets "missing": expected letters that were not found."""
    lines = _lines(pages)
    nums = [problem_number] + ([next_problem_number] if next_problem_number is not None else [])
    starts = problem_starts(pages, all_numbers if all_numbers else nums)
    found_start = problem_number in starts
    start = starts[problem_number][1] if found_start else 0
    end = starts[next_problem_number][1] if next_problem_number in starts else len(lines)
    want = list(expected) if expected is not None else None
    intro, parts, expected = [], [], 0
    for page, line in lines[start:end]:
        m = _PART.match(line)
        if m and (m.group(1) is None or int(m.group(1)) == problem_number):
            idx = LETTERS.index(m.group(2))
            if want is not None:
                ok = len(parts) < len(want) and m.group(2) == want[len(parts)]
            else:
                ok = expected <= idx <= expected + max_gap
            if ok:
                # "i)" right after "h)" is a letter; elsewhere a roman numeral (too far ahead -> ignored)
                parts.append({"label": m.group(2), "text": line[m.end():].strip(), "page": page})
                expected = idx + 1
                continue
        if parts:
            parts[-1]["text"] += "\n" + line
        else:
            intro.append(line)
    for p in parts:
        p["text"] = p["text"].strip()
    result = {"intro": "\n".join(intro).strip(), "parts": parts, "found_start": found_start}
    if want is not None:
        result["missing"] = want[len(parts):]
    return result


def problem_page_ranges(pages, numbers, min_lines_before=1, min_words_last=10):
    """Page list per problem number from the start markers, or None if a start is missing.

    A problem runs from its start page to the page where the next problem starts; that page is
    included only if at least `min_lines_before` text lines of this problem precede the next
    start on it. The last problem runs to the last page with at least `min_words_last` words."""
    starts = problem_starts(pages, numbers)
    if any(n not in starts for n in numbers):
        return None
    lines = _lines(pages)
    page_numbers = [p for p, _ in pages]
    text_of = dict(pages)
    ranges = {}
    for k, n in enumerate(numbers):
        first = starts[n][0]
        if k + 1 < len(numbers):
            next_page, next_line = starts[numbers[k + 1]]
            before = [l for (p, l) in lines[:next_line] if p == next_page and len(l.strip()) > 3]
            # lines on next_page before the next start that belong to this problem (not header noise)
            own = before if first < next_page else [l for (p, l) in lines[starts[n][1]:next_line] if p == next_page]
            last = next_page if len(own) >= min_lines_before else max(first, next_page - 1)
        else:
            last = max([p for p in page_numbers if p >= first and len(re.findall(r"[^\W\d_]{3,}", text_of[p])) >= min_words_last]
                       or [first])
        ranges[n] = [p for p in page_numbers if first <= p <= last]
    return ranges
