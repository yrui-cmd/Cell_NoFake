"""DOI inventory and opt-in Crossref notices. No document text leaves the process."""

from __future__ import annotations

import http.client
import json
import re
import ssl
import time
from urllib.parse import quote, unquote


# A deliberately conservative subset of DOI syntax, not a validity test.
_DOI = re.compile(
    r"(?<![0-9a-z.])10\.[0-9]{4,9}/(?:[-._()/:a-z0-9]|;(?!10\.[0-9]{4,9}/)|%28|%29)+",
    re.ASCII | re.IGNORECASE,
)
_MAX_BYTES = 4 * 1024 * 1024
_TYPES = {
    "retraction": "撤稿",
    "partial_retraction": "部分撤回",
    "expression_of_concern": "关注声明",
    "correction": "更正",
    "erratum": "勘误",
    "corrigendum": "更正",
    "addendum": "补遗",
    "clarification": "澄清",
    "withdrawal": "撤回",
    "reinstatement": "恢复发表",
    "removal": "移除",
    "update": "更新",
}


def _inventory(pages):
    found = {}
    for where, text in pages:
        for match in _DOI.finditer(text):
            if match.end() - match.start() > 1536:
                continue
            doi = unquote(match.group()).lower().rstrip(".;:")
            while doi.endswith(")") and doi.count("(") < doi.count(")"):
                doi = doi[:-1].rstrip(".;:")
            suffix = doi.partition("/")[2]
            if not suffix or len(doi) > 512 or {"..", "."}.intersection(suffix.split("/")):
                continue
            found.setdefault(doi, {})[where] = None
    return [
        {"doi": doi, "where": "、".join(locations), "title": "", "status": "未联网", "updates": []}
        for doi, locations in found.items()
    ]


def _lookup(conn, doi):
    """One origin, no redirects, cookies, referring URL or document identifiers."""
    conn.request("GET", "/works/" + quote(doi, safe="/"), headers={
        "Accept": "application/json", "User-Agent": "IntegrityLab/0.1",
    })
    with conn.getresponse() as response:
        if response.status in (400, 404):
            conn.close()
            return None
        if response.status != 200:
            raise OSError(f"HTTP {response.status}")
        body = response.read(_MAX_BYTES + 1)
        if len(body) > _MAX_BYTES:
            raise ValueError("metadata too large")
    data = json.loads(body)
    item = data.get("message") if isinstance(data, dict) else None
    if not isinstance(item, dict) or str(item.get("DOI", "")).lower() != doi:
        raise ValueError("unexpected Crossref work")
    return item


def _date(value):
    if isinstance(value, dict):
        iso = value.get("date-time")
        if isinstance(iso, str) and re.match(r"\d{4}-\d{2}-\d{2}", iso):
            return iso[:10]
        parts = value.get("date-parts")
        if isinstance(parts, list) and parts and isinstance(parts[0], list):
            numbers = parts[0][:3]
            if numbers and all(type(n) is int for n in numbers):
                return "-".join(f"{n:02d}" for n in numbers)
    return ""


def _annotate(record, item):
    titles = item.get("title")
    if isinstance(titles, list) and titles and isinstance(titles[0], str):
        record["title"] = " ".join(titles[0].split())
    summaries = {}
    evidence = []
    for key, label in (("updated-by", "收到更新"), ("update-to", "指向其他文献")):
        links = item.get(key) or []
        if not isinstance(links, list):
            raise ValueError("unexpected Crossref update data")
        for link in links:
            if not isinstance(link, dict):
                raise ValueError("unexpected Crossref update data")
            kind = str(link.get("type") or "").lower().replace("-", "_").replace(" ", "_")
            name = _TYPES.get(kind) or kind or "类型未明"
            target = str(link.get("DOI") or "").lower()
            date = _date(link.get("updated"))
            source = str(link.get("source") or "")
            update = {"direction": key, "type": kind, "doi": target, "date": date, "source": source}
            if update in record["updates"]:
                continue
            record["updates"].append(update)
            summaries.setdefault(key, {})[name] = None
            evidence.append(f"{label}（{key}）{name}，{date or '日期未提供'}，"
                            f"{target or '关联 DOI 未提供'}，{source or '来源未标明'}")

    if not summaries:
        record["status"] = "Crossref 未返回更新关系"
        return None
    if "updated-by" not in summaries:
        record["status"] = "发出通知（update-to）" + "；".join(
            f"{_TYPES.get(u['type'], u['type'])} {u['date']} → {u['doi']}".strip()
            for u in record["updates"])
        return None
    if "update-to" in summaries:
        record["status"] = "双向更新关系，待核对"
    else:
        record["status"] = "收到更新（updated-by）" + "、".join(summaries["updated-by"])
    return {
        "rule": "R02",
        "title": "核对 DOI 的更新通知及其方向",
        "where": record["where"],
        "evidence": f'{record["doi"]} · {record["status"]}。' + "。".join(evidence),
        "review": "对照期刊原始通知，区分被更新的论文与通知本身，核实日期、版本及是否恢复发表。"
                  "若为引文，检查引用当时是否已有通知、是否专门讨论该通知，以及更正是否影响所引结论。"
                  "更新关系本身不能认定作者或引用者存在不端。",
    }


def scan_refs(pages: list[tuple[str, str]], online: bool = False) -> dict:
    """R01 counts unique DOI candidates. R02 counts retrieved work records."""
    records = _inventory(pages)
    result = {
        "findings": [], "checked": {"R01": len(records), "R02": 0},
        "records": records,
        "notes": [
            "按全文识别常见格式的 DOI，可能包含本文、正文及通知，未逐句验证引文支持度。"
            "无 DOI、跨行、特殊符号或扫描件可能漏检。"
        ],
    }
    notes = result["notes"]
    if online is not True:
        notes.append("离线模式仅提取 DOI，未查询出版状态。")
        return result
    if not records:
        return result
    notes.append("仅将候选 DOI 发给 Crossref，按首次出现顺序串行查询。"
                 "无记录或无更新信息不代表文献虚构或没有更正、关注声明及撤稿。")
    for record in records:
        record["status"] = "未查询（中断）"

    deadline = time.monotonic() + max(40, 2 * len(records))
    conn = http.client.HTTPSConnection("api.crossref.org", timeout=5)
    try:
        for index, record in enumerate(records):
            if time.monotonic() >= deadline:
                notes.append("已到联网查询时间上限，后续 DOI 未查。")
                break
            if index:
                time.sleep(0.25)
            try:
                try:
                    item = _lookup(conn, record["doi"])
                except (ssl.SSLEOFError, http.client.RemoteDisconnected, ConnectionResetError):
                    # A prematurely closed TLS/keep-alive socket gets one fresh attempt.
                    conn.close()
                    item = _lookup(conn, record["doi"])
                if item is None:
                    record["status"] = "Crossref 未匹配，待核对"
                    continue
                finding = _annotate(record, item)
                if finding:
                    result["findings"].append(finding)
                result["checked"]["R02"] += 1
            except (OSError, http.client.HTTPException, ValueError, RecursionError):
                record["status"] = "查询失败，待核对"
                notes.append("Crossref 连接失败、限流或返回异常，已停止联网查询。请稍后重试。")
                break
    finally:
        conn.close()
    return result
