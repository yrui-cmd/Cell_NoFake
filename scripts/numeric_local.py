"""Local consistency checks for selected, explicitly reported numeric results.

No inference about an author's intent. No network or file access. Each match
is evaluated independently. Missing matches are never counted as passes.
"""

from __future__ import annotations

import math
import re
import unicodedata
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext

from scipy.special import chdtrc, fdtrc, ndtr, stdtr


_D = Decimal
_NUMBER = r"(?:[0-9]{1,10}(?:\.[0-9]{1,12})?|\.[0-9]{1,12})"
_SIGNED = rf"[+-]?{_NUMBER}"
_COUNT = r"(?:[0-9]{1,3}(?:,[0-9]{3}){1,3}|[0-9]{1,10})"
# A truncated mantissa (e.g. the 2 in 2 × 10^-4) must not become a P value.
_END = r"(?![A-Za-z0-9]|\.[0-9]|\s*[×*x]\s*10)"
_S01 = re.compile(
    rf"""(?<![A-Za-z0-9_])
    (?:
        (?P<t>t)\s*\(\s*(?P<tdf>[0-9]{{1,8}})\s*\)
      | (?P<f>f)\s*\(\s*(?P<df1>[0-9]{{1,8}})\s*,\s*(?P<df2>[0-9]{{1,8}})\s*\)
      | (?P<chi>χ\s*\^?\s*2|chi[- ]?square(?:d)?|chi\^?2)
        \s*\(\s*(?P<cdf>[0-9]{{1,8}})\s*\)
      | (?P<z>z)
    )\s*=\s*(?P<stat>{_SIGNED})
    (?:\s*[,;、(]\s*|\s+)
    p(?:[- ]?value|值)?\s*(?P<op><=|>=|[=<>≤≥])\s*
    (?P<p>{_NUMBER}(?:[eE][+-]?[0-9]{{1,2}})?)""" + _END,
    re.IGNORECASE | re.VERBOSE,
)
_S02 = re.compile(
    rf"(?<![0-9./+-])(?<![0-9],)(?P<k>{_COUNT})\s*/\s*(?P<n>{_COUNT})"
    rf"\s*[(\[]\s*(?P<pct>{_NUMBER})\s*%\s*[)\]]"
)
_RATIO = r"(?<![A-Za-z0-9_])(?:[aA]|[cC]|[uU])?(?:OR|RR|HR)"
_CI = r"95\s*%\s*(?i:CI|confidence\s+interval|置信区间)"
_S03 = re.compile(
    rf"""{_RATIO}\s*
    (?:
        (?:=|:|为)?\s*(?P<estimate>{_SIGNED})\s*[,;]?\s*[(\[]?\s*{_CI}
        \s*(?:[:,;=]|为)?\s*[(\[]?
      | [(\[]\s*{_CI}\s*[)\]]\s*(?:=|:|为)?\s*(?P<post>{_SIGNED})\s*[(\[]
    )
    \s*(?P<low>{_SIGNED})\s*(?:[-~,]|(?i:to)|至)\s*(?P<high>{_SIGNED})"""
    + _END + r"[)\]]?",
    re.VERBOSE,
)
_S04 = re.compile(
    rf"(?<![A-Za-z0-9_])GRIM\s*\(\s*n\s*=\s*(?P<n>[0-9]{{1,10}})"
    rf"\s*,\s*mean\s*=\s*(?P<mean>{_SIGNED})\s*\)",
    re.IGNORECASE,
)
_ADJUSTED = re.compile(
    r"(?<!un)adjust(?:ed|ment)|(?<!un)correct(?:ed|ion)|bonferroni|holm\b|"
    r"benjamini|hochberg|fdr\b|fwer\b|permutation|bootstrap|monte\s*carlo|"
    r"多重比较|校正|调整后|置换检验|自助法",
    re.IGNORECASE,
)
_WEIGHTED = re.compile(
    r"\b(?:weighted|adjusted|standardized|standardised|kaplan[- ]meier)\b|"
    r"加权|调整后|标化率|标准化率",
    re.IGNORECASE,
)
_ONE = re.compile(r"(?:one|single|1)[- ]?(?:tailed|sided)|单[侧尾]", re.I)
_TWO = re.compile(r"(?:two|2)[- ]?(?:tailed|sided)|双[侧尾]", re.I)
_BREAK = re.compile(r"[\n;。!?]|\.(?=\s|$)")
_TRANSLATE = str.maketrans({c: "-" for c in "‐‑‒–—−﹣"})


def _context(text: str, match: re.Match[str]) -> str:
    """Look for qualifiers in the same local clause, not across the page."""
    start, end = match.span()
    before = _BREAK.split(text[max(0, start - 80):start])[-1]
    after = _BREAK.split(text[end:end + 80], maxsplit=1)[0]
    return before + " " + after


def _interval(raw: str) -> tuple[Decimal, Decimal]:
    """Conservative closed interval. Accept either rounding rule at a tie."""
    value = _D(raw)
    half = _D("0.5").scaleb(value.as_tuple().exponent)
    return value - half, value + half


def _p_ranges(m: re.Match[str], context: str) -> list[tuple[str, float, float]]:
    """Compute possible P intervals including rounding of the test statistic."""
    lo, hi = map(float, _interval(m["stat"]))
    if m["f"] or m["chi"]:
        if hi < 0:
            return []
        lo = max(0.0, lo)
        if m["f"]:
            a, b = int(m["df1"]), int(m["df2"])
            if min(a, b) <= 0:
                return []
            return [("右尾", float(fdtrc(a, b, hi)), float(fdtrc(a, b, lo)))]
        df = int(m["cdf"])
        if df <= 0:
            return []
        return [("右尾", float(chdtrc(df, hi)), float(chdtrc(df, lo)))]

    df = int(m["tdf"]) if m["t"] else None
    if df == 0:
        return []

    def cdf(x: float) -> float:
        return float(ndtr(x) if df is None else stdtr(df, x))

    one, two = bool(_ONE.search(context)), bool(_TWO.search(context))
    ranges = []
    if not one or two:
        small = 0.0 if lo <= 0 <= hi else min(abs(lo), abs(hi))
        large = max(abs(lo), abs(hi))
        ranges.append(("双侧", 2 * cdf(-large), 2 * cdf(-small)))
    if not two or one:
        ranges.extend([("右侧", cdf(-hi), cdf(-lo)), ("左侧", cdf(lo), cdf(hi))])
    return ranges


def _possible_p(op: str, raw: str, lo: float, hi: float) -> bool:
    p = _D(raw)
    if not 0 <= p <= 1:
        return False
    # Bias towards accepting ties at the numerical precision of the CDF.
    if op in ("<", "<=", "≤"):
        return lo <= float(p) * (1 + 1e-12)
    if op in (">", ">=", "≥"):
        return hi >= float(p) * (1 - 1e-12)
    left, right = _interval(raw)
    return hi >= float(left) * (1 - 1e-12) and lo <= float(right) * (1 + 1e-12)


def _fmt(x: Decimal) -> str:
    s = format(x, "f")
    return s.rstrip("0").rstrip(".") if "." in s else s


def scan_stats(text: str, where: str) -> dict:
    """Check one page or excerpt. 'checked' counts evaluated matches by rule."""
    text = unicodedata.normalize("NFKC", text).translate(_TRANSLATE)
    text = re.sub(r"\s+", lambda s: "\n" if "\n" in s[0] else " ", text)
    checked = dict.fromkeys(("S01", "S02", "S03", "S04"), 0)
    findings, notes = [], []
    skipped_p = skipped_pct = 0

    def flag(rule: str, m: re.Match[str], title: str, detail: str, review: str) -> None:
        snippet = " ".join(m[0].split())
        if snippet.count("(") > snippet.count(")") and text[m.end():m.end()+1] == ")":
            snippet += ")"
        line = text.count("\n", 0, m.start()) + 1
        col = m.start() - text.rfind("\n", 0, m.start())
        findings.append(dict(rule=rule, title=title, where=f"{where} · 提取文本第{line}行第{col}列",
                             evidence=f"{snippet}。{detail}", review=review))

    with localcontext() as ctx:
        ctx.prec = 60
        for m in _S01.finditer(text):
            context = _context(text, m)
            ranges = [] if _ADJUSTED.search(context) else _p_ranges(m, context)
            if not ranges or not all(math.isfinite(x) for _, a, b in ranges for x in (a, b)):
                skipped_p += 1
                continue
            checked["S01"] += 1
            if not any(_possible_p(m["op"], m["p"], a, b) for _, a, b in ranges):
                values = "，".join(f"{name} [{a:.6g}, {b:.6g}]" for name, a, b in ranges)
                flag("S01", m, "统计量与报告的 P 值不相容",
                     f"计入统计量舍入后，可能的 P 值范围为{values}。",
                     "核对原文的统计量、自由度、检验方向、校正方式和排版。此处按常规分布计算。")

        for m in _S02.finditer(text):
            if _WEIGHTED.search(_context(text, m)):
                skipped_pct += 1
                continue
            k, n = (int(m[key].replace(",", "")) for key in ("k", "n"))
            checked["S02"] += 1
            lo, hi = _interval(m["pct"])
            if n == 0:
                detail = "分母为零，无法计算比例。"
            elif k > n:
                detail = "分子大于分母，不能按普通人数占比解释。"
            elif not lo * n <= 100 * k <= hi * n:
                detail = f"按所列计数计算为 {100 * k / n:.8g}%。"
            else:
                continue
            flag("S02", m, "人数与百分比需核对", detail,
                 "核对该行分母、缺失值、加权比例和事件率。仅按未加权人数占比计算。")

        for m in _S03.finditer(text):
            checked["S03"] += 1
            a, b = _interval(m["estimate"] or m["post"])
            l_min, _ = _interval(m["low"])
            _, u_max = _interval(m["high"])
            if l_min > u_max:
                detail = "所列下限大于上限。"
            elif b < l_min or a > u_max:
                detail = "允许末位舍入后，点估计仍在所列区间外。"
            else:
                continue
            flag("S03", m, "效应量与 95% 置信区间需核对", detail,
                 "核对模型、比较组、单位和区间算法。部分自助法区间可能不包含点估计。")

        for m in _S04.finditer(text):
            n = int(m["n"])
            if n == 0:
                notes.append("S04 跳过样本量为零的 GRIM 输入。")
                continue
            checked["S04"] += 1
            lo, hi = (v * n for v in _interval(m["mean"]))
            if lo.to_integral_value(ROUND_CEILING) > hi.to_integral_value(ROUND_FLOOR):
                flag("S04", m, "整数评分的均数与样本量不相容",
                     f"按报告精度，评分总和须在 [{_fmt(lo)}, {_fmt(hi)}] 内，其中没有整数。",
                     "确认每人贡献一个整数，使用实际非缺失人数。加权、插补、条目平均和模型估计不适用。")

    if skipped_p:
        notes.append(f"S01 跳过 {skipped_p} 处可能经过校正或无法按常规分布计算的记录。")
    if skipped_pct:
        notes.append(f"S02 跳过 {skipped_pct} 处可能经过加权或调整的比例。")
    return {"findings": findings, "checked": checked, "notes": notes}
