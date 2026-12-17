"""Exact cross-document matches for screen.reuse, using only the standard library."""
from collections import defaultdict
import re
import unicodedata


_REFS = re.compile(r"^[^\S\n]*(?:references|bibliography|参考文献)[^\S\n]*[:：]?[^\S\n]*$", re.M | re.I)
_MIN = 120
_STEP = _MIN // 2


def _body(group):
    for where, raw in group:
        heading = _REFS.search(raw)
        if heading:
            raw = raw[:heading.start()]
        text = unicodedata.normalize("NFKC", raw).lower()
        text = "".join(c for c in text if c.isalnum())
        if len(text) >= _MIN:
            yield where, text
        if heading:
            break


def _match(a, b, x, y):
    """The anchor at x,y matches. The preceding full stride does not."""
    while x and y and a[x - 1] == b[y - 1]:
        x -= 1
        y -= 1
    limit = min(len(a) - x, len(b) - y)
    if limit < _MIN or a[x:x + _MIN] != b[y:y + _MIN]:
        return None
    # Extend by blocks, then locate the first mismatch inside the final block.
    n = _MIN
    while n < limit:
        hi = min(n * 2, limit)
        if a[x + n:x + hi] == b[y + n:y + hi]:
            n = hi
            continue
        while hi - n > 1:
            mid = (hi + n) // 2
            if a[x + n:x + mid] == b[y + n:y + mid]:
                n = mid
            else:
                hi = mid
        break
    return n, x, y


def _distinct(candidates):
    """Keep distinct occurrences even if one passage is repeated on just one side."""
    kept = []
    columns = defaultdict(set)
    rows = defaultdict(set)
    # A periodic passage can match at many shifts. Merge a shorter match only
    # when both locations overlap and at least one is entirely contained.
    # A longer interval intersecting a shorter one covers one of its endpoints.
    for n, x, y in sorted(candidates, key=lambda m: (-m[0], m[1], m[2])):
        x0, x1 = x // _MIN, (x + n - 1) // _MIN
        y0, y1 = y // _MIN, (y + n - 1) // _MIN
        ids = (columns[x0] | columns[x1]) & (rows[y0] | rows[y1])
        for k in ids:
            size, i, j = kept[k]
            if (x < i + size and i < x + n and y < j + size and j < y + n
                    and (i <= x <= i + size - n or j <= y <= j + size - n)):
                break
        else:
            for col in range(x0, x1 + 1):
                columns[col].add(len(kept))
            for row in range(y0, y1 + 1):
                rows[row].add(len(kept))
            kept.append((n, x, y))
    return sorted(kept, key=lambda m: (m[1], m[2]))


def _finding(first, second, text, n, x, y):
    left = dict(where=first, start=x + 1, end=x + n)
    right = dict(where=second, start=y + 1, end=y + n)
    return dict(
        rule="T01", title="两份输入有连续相同文字",
        where=(f"{first} · 归一化字符 {x + 1}–{x + n} ↔ "
               f"{second} · 归一化字符 {y + 1}–{y + n}"),
        left=left, right=right, length=n,
        evidence=f"归一化后连续相同 {n} 个字符。片段节选：" + text[y:y + min(n, 150)],
        review="回看两侧原段及引文，核查是否为相同文件、预印本、补充材料、标准方法、授权引用或同一项目多版本。",
    )


def reuse(groups):
    """Compare pages across groups, never between pages of the same input."""
    findings = []
    notes = []
    checked = {"T01": 0}
    result = dict(findings=findings, checked=checked, notes=notes)
    if len(groups) < 2:
        notes.append("跨文比对需两份以上含文本的输入。")
        return result
    pages = []
    index = defaultdict(lambda: defaultdict(list))
    for group in groups:
        current = list(_body(group))
        for second, b in current:
            if not index:
                break
            matches = defaultdict(list)
            for y in range(len(b) - _STEP + 1):
                hits = index.get(b[y:y + _STEP])
                if not hits:
                    continue
                # Every qualifying run contains a complete stride of the
                # indexed page. Use only the first such stride on each alignment.
                before = b[y - _STEP:y] if y >= _STEP else None
                for context, positions in hits.items():
                    if context is not None and context == before:
                        continue
                    for p, x in positions:
                        match = _match(pages[p][1], b, x, y)
                        if match:
                            matches[p].append(match)
            for p in sorted(matches):
                for n, x, y in _distinct(matches[p]):
                    findings.append(_finding(pages[p][0], second, b, n, x, y))
        # Defer insertion until the whole group has been searched.
        for first, a in current:
            p = len(pages)
            pages.append((first, a))
            for x in range(0, len(a) - _STEP + 1, _STEP):
                before = a[x - _STEP:x] if x else None
                index[a[x:x + _STEP]][before].append((p, x))
                checked["T01"] += 1
    notes.append("跨文统计为索引片段数。仅比对不同输入间同一页或文本分段内连续相同的 120 个及以上归一化字符。各输入遇独立参考文献标题后停止。")
    notes.append("位置按各页或分段单独计算，文本经 NFKC 归一化、转小写并仅保留字母和数字（含汉字）。起止位置均从 1 计且含端点。双方均重叠且一侧被完整覆盖的匹配仅保留较长者。")
    return result
