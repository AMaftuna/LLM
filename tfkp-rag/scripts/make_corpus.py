"""PDF учебника -> corpus.jsonl (block_id, page, section, text). Детерминированно, без LLM.

python scripts/make_corpus.py --pdf data/Л_ТФКП_Горяйнов_Половинкин_2025.pdf \
    --output data/corpus.jsonl [--report data/corpus_report.txt]

Особенности этого PDF (pdfTeX, кириллица в шрифтах без ToUnicode):
  * русский текст набран шрифтами F41, F62, ... и извлекается как cp1251, прочитанный как
    latin-1 («Òåîðåìà» вместо «Теорема») — перекодируем по имени шрифта; служебные коды
    T1: 0x15 «–», 0x16 «—», «½» — открывающая кавычка «„»;
  * математика — шрифты Computer Modern (CMMI/CMR/CMSY/CMEX) и AMS (MSAM/MSBM); символы
    CMEX/MSBM частично без Unicode — таблицы ниже;
  * дробные черты и черта сопряжения (z̄) — это НАРИСОВАННЫЕ линии, а не символы. Поэтому
    формулы собираем геометрически: черта, под и над которой есть символы, — дробь
    «числитель/знаменатель»; короткая черта только над символом — сопряжение (z + U+0304);
    черта сразу за знаком корня — подкоренное выражение;
  * индексы и степени — мелкие символы со смещённой базовой линией: «u′_x», «z^2», «∑_{n=1}^∞».

Как режем на блоки:
  * строки страницы собираются по базовой линии; колонтитул (верх страницы) отбрасывается;
  * абзац начинается с красной строки (отступ) или со строки «§ N.»; выключные формулы
    остаются внутри абзаца — формула рядом с пояснением;
  * раздел (section) — последний встреченный заголовок «§ N. …»;
  * абзац, начинающийся с «Теорема/Лемма/Определение/Следствие/Замечание/Пример N.N»,
    всегда начинает новый блок — у каждой формулировки свой block_id;
  * короткие абзацы (< MIN_CHARS) приклеиваются к предыдущему блоку той же страницы;
  * длинные (> MAX_CHARS) режутся по границам предложений.
page — номер страницы PDF с 1.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter

import pymupdf

MIN_CHARS = 120
MAX_CHARS = 1400
HEADER_Y = 42.0          # всё выше — колонтитул (номер страницы, «ЛЕКЦИИ ПО ТФКП»)
SECTION_RE = re.compile(r"^\s*§\s*\d+\.\s*\S")
LABEL_RE = re.compile(r"^\s*((Теорема|Лемма|Определение|Следствие|Замечание|Пример|Утверждение|"
                      r"Предложение)(\s+\d+(\.\d+)?|\s*\(|\.)|Доказательство\.)")
INNER_LABEL_RE = re.compile(r"(?<=[.□])\s+(?=Доказательство\.|(?:Теорема|Следствие|Лемма|Замечание|"
                            r"Определение|Предложение|Утверждение)\s+\d+\.\d+[.\s(])")
ENUM_RE = re.compile(r"^\s*\((i{1,3}|iv|vi{0,3}|[a-eа-д]|\d)\)\s")

TEXT_SPECIAL = {"\x15": "–", "\x16": "—", "½": "„", "\x01": "", "­": ""}
CMEX = {
    "\x00": "(", "\x01": ")", "\x02": "[", "\x03": "]", "\x08": "{", "\x09": "}",
    "\x0c": "|", "\x10": "(", "\x11": ")", "\x12": "(", "\x13": ")", "\x14": "[", "\x15": "]",
    "\x1a": "{", "\x1b": "}", "\x1e": "/", "!": ")", "(": "{", ")": "}",
    "P": "∑", "X": "∑", "Q": "∏", "Y": "∏", "R": "∫", "Z": "∫", "H": "∮", "I": "∮",
    "[": "⋃", "S": "⋃", "b": "", "c": "", "e": "", "f": "", "n": "{", "o": "}",
    "p": "√", "q": "√", "r": "√", "s": "√",
    "": "(", "": ")", "": "[", "": "]", "": "{", "": "}",
}
DISPLAY_OPS = set("XYZI[")  # выключные ∑ ∏ ∫ ∮ ⋃: пределы над и под знаком
MSBM = {"C": "ℂ", "R": "ℝ", "N": "ℕ", "Z": "ℤ", "D": "𝔻", "T": "𝕋", "S": "𝕊", "F": "𝔽"}
CMSY = {"\\": "∖", "O": "O", "C": "𝒞", "F": "ℱ", "H": "ℋ", "M": "ℳ", "7": "↦"}
SPACE_GAP = 0.18          # доля кегля: больший зазор между символами = пробел
OPS = set(" +-−=,±<>⩽⩾≤≥")
CYR = re.compile(r"[А-Яа-яЁё]")
FUNC_RE = re.compile(r"(?<![A-Za-z])(Res|Re|Im|Arg|arg|sin|cos|tg|ctg|sh|ch|exp|Ln|ln|log)"
                     r"(?=[A-Za-zα-ωϕϱ])")


# --------------------------------------------------------------------------- #
# 1. Символы и линии страницы
# --------------------------------------------------------------------------- #
def decode_char(c: str, font: str) -> str:
    if font.startswith("CMEX"):
        return CMEX.get(c, "" if (ord(c) < 32 or 0xF8E0 <= ord(c) <= 0xF8FF) else c)
    if font.startswith("MSBM"):
        return MSBM.get(c, c)
    if font.startswith("CMSY"):
        return CMSY.get(c, c)
    if font.startswith(("CM", "MS")):
        return c
    if c in TEXT_SPECIAL:
        return TEXT_SPECIAL[c]
    try:
        t = c.encode("latin-1").decode("cp1251")
    except UnicodeError:
        return c
    return "§" if t == "џ" else t  # 0x9F в шрифте заголовков — знак параграфа


def page_chars(page) -> list[dict]:
    out = []
    for b in page.get_text("rawdict")["blocks"]:
        for ln in b.get("lines", []):
            for s in ln["spans"]:
                for ch in s["chars"]:
                    if ch["c"].isspace():
                        continue
                    t = decode_char(ch["c"], s["font"])
                    if not t:
                        continue
                    x0, y0, x1, y1 = ch["bbox"]
                    ext = s["font"].startswith("CMEX")
                    out.append({"t": t, "x0": x0, "x1": x1, "y0": y0, "y1": y1,
                                "base": ch["origin"][1], "size": s["size"], "ext": ext,
                                "display": ext and ch["c"] in DISPLAY_OPS, "bar": None})
    return out


def page_rules(page) -> list[tuple[float, float, float]]:
    """Горизонтальные линии (x0, x1, y): дробные черты и черты сопряжения."""
    rules = []
    for d in page.get_drawings():
        for it in d["items"]:
            if it[0] == "l" and abs(it[1].y - it[2].y) < 0.5 and abs(it[2].x - it[1].x) > 2:
                xa, xb = sorted((it[1].x, it[2].x))
                rules.append((xa, xb, (it[1].y + it[2].y) / 2))
            elif it[0] == "re" and it[1].height < 1.0 and it[1].width > 2:
                r = it[1]
                rules.append((r.x0, r.x1, (r.y0 + r.y1) / 2))
    return sorted(rules, key=lambda r: r[1] - r[0])  # сначала короткие (вложенные дроби)


# --------------------------------------------------------------------------- #
# 2. Сборка строки из символов (индексы, степени, пробелы)
# --------------------------------------------------------------------------- #
def wrap(s: str) -> str:
    s = s.strip()
    if len(s) <= 1 or not any(ch in OPS for ch in s):
        return s
    if s[0] == "(" and s[-1] == ")":
        depth = 0
        for i, ch in enumerate(s):
            depth += ch == "("
            depth -= ch == ")"
            if depth == 0 and i < len(s) - 1:
                break
        else:
            return s
    return f"({s})"


def _line_base(chars: list[dict]) -> tuple[float, float]:
    ref = [c for c in chars if not c.get("small") and not c["ext"]] or \
          [c for c in chars if not c["ext"]] or chars
    base = Counter(round(c["base"], 0) for c in ref).most_common(1)[0][0]
    return base, max(c["size"] for c in ref)


def _join(chars: list[dict]) -> str:
    out, prev = [], None
    for c in chars:
        if prev is not None:
            gap = c["x0"] - prev["x1"]
            if gap > SPACE_GAP * c["size"] or ((c.get("frac") or prev.get("frac")) and gap > 0.8):
                out.append(" ")
        out.append(c["t"])
        prev = c
    return "".join(out)


def assemble(chars: list[dict]) -> str:
    """Символы одной строки -> текст. Мелкие символы со сдвинутой базовой линией —
    индексы (_) и степени (^); пределы под lim/∑/∫ — тоже индексы."""
    if not chars:
        return ""
    base, size = _line_base(chars)
    has_big = any(not c.get("small") and not c["ext"] for c in chars)
    normal, scripts = [], []
    for c in chars:
        role = c.get("force", "")
        if not role and has_big and c.get("small") and not c["ext"] and c["t"] not in "′″":
            d = c["base"] - base
            role = "_" if d > 0.08 * size else "^" if d < -0.12 * size else ""
        (scripts if role else normal).append((role, c))
    normal = [c for _, c in sorted(normal, key=lambda rc: (rc[1]["x0"], rc[1]["base"]))]
    # группы индексов: подряд идущие по x символы одной роли
    groups: list[dict] = []
    for role, c in sorted(scripts, key=lambda rc: (rc[0], rc[1]["x0"])):
        g = groups[-1] if groups else None
        if g and g["role"] == role and c["x0"] - g["x1"] < 0.45 * size \
                and abs(c["base"] - g["base"]) < 0.3 * size:
            g["chars"].append(c)
            g["x1"] = max(g["x1"], c["x1"])
        else:
            groups.append({"role": role, "chars": [c], "x0": c["x0"], "x1": c["x1"], "base": c["base"]})
    attach: dict[int, list[dict]] = {}
    for g in groups:
        over = [k for k, c in enumerate(normal) if c["x1"] > g["x0"] + 0.5 and c["x0"] < g["x1"] - 0.5]
        if over:  # предел под/над словом (lim, max) или знаком: после слова
            anchor = over[-1]
            while anchor + 1 < len(normal) and normal[anchor]["t"].isalpha() \
                    and normal[anchor + 1]["t"].isalpha() and normal[anchor + 1]["x0"] - normal[anchor]["x1"] < 0.5:
                anchor += 1
        else:     # обычный индекс: после ближайшего символа слева
            anchor = max((k for k, c in enumerate(normal) if c["x0"] < g["x0"]), default=-1)
        attach.setdefault(anchor, []).append(g)
    out_chars: list[dict] = []

    def emit_scripts(k: int) -> None:
        gs = attach.get(k, [])
        for role in ("_", "^"):
            parts = [g for g in gs if g["role"] == role]
            if not parts:
                continue
            txt = " ".join(_join(sorted(g["chars"], key=lambda c: c["x0"])) for g in parts).replace(" ", "")
            t = role + (txt if len(txt) == 1 else "{" + txt + "}")
            x1 = max(g["x1"] for g in parts)
            x0 = out_chars[-1]["x1"] if out_chars else min(g["x0"] for g in parts)
            out_chars.append({"t": t, "x0": x0, "x1": x1, "size": size})

    emit_scripts(-1)
    for k, c in enumerate(normal):
        out_chars.append(c)
        emit_scripts(k)
    return _join(out_chars)


def _pick(cols: list[dict], lo: float, hi: float, y: float, S: float,
          flo: float, fhi: float) -> list[dict]:
    """Символы числителя/знаменателя: крупные в окне [lo, hi]·S от черты + их индексы.
    Вложенная дробь (синтетический символ) может стоять дальше от черты: окно [flo, fhi]."""
    core = [c for c in cols if not c.get("small") and (lo * S <= c["base"] - y <= hi * S
            or (c.get("frac") and flo * S <= c["base"] - y <= fhi * S))]
    if not core:
        return [c for c in cols if lo * c["size"] <= c["base"] - y <= hi * c["size"]]
    cb = Counter(round(c["base"]) for c in core).most_common(1)[0][0]
    extra = [c for c in cols if c.get("small") and c not in core
             and -0.55 * S <= c["base"] - cb <= 0.4 * S]
    return core + extra


def apply_rules(chars: list[dict], rules: list[tuple[float, float, float]]) -> list[dict]:
    """Дроби, сопряжения и корни по нарисованным линиям."""
    alive = list(chars)
    for x0, x1, y in rules:
        cols = [c for c in alive if x0 - 1.0 <= (c["x0"] + c["x1"]) / 2 <= x1 + 1.0
                and not c["ext"]]
        if not cols:
            continue
        near = [c["size"] for c in cols if abs(c["base"] - y) < 14]
        if not near:
            continue
        S = max(near)
        num = _pick(cols, -0.62, -0.12, y, S, -2.0, -0.12)
        den = _pick(cols, 0.62, 1.3, y, S, 0.62, 2.2)
        if any(CYR.match(c["t"]) for c in num + den):  # линия рисунка/подчёркивание, не дробь
            continue
        below = [c for c in cols if 0.3 * c["size"] <= c["base"] - y <= 0.8 * c["size"]
                 and not c.get("frac")]
        root = [c for c in alive if c["t"] == "√" and abs(c["x1"] - x0) < 3.0 and c["y0"] <= y + 3]
        if root and (below or den):
            inner = below or den
            txt = assemble(inner)
            for c in inner:
                alive.remove(c)
            ref = max(inner, key=lambda c: c["size"])
            alive.append({**ref, "t": "(" + txt + ")" if len(txt) > 1 else txt,
                          "x0": x0, "x1": x1, "small": False})
            continue
        if num and den:
            nt, dt = assemble(num), assemble(den)
            for c in num + den:
                alive.remove(c)
            sz = max(c["size"] for c in num + den)
            alive.append({"t": f"{wrap(nt)}/{wrap(dt)}", "x0": x0, "x1": x1, "y0": y - sz,
                          "y1": y + sz, "base": y + 0.25 * sz, "size": sz, "ext": False,
                          "frac": True, "small": sz < 8.5})
            continue
        if below and not num:
            # сопряжение: одна буква -> z̄, несколько -> \overline{...}
            if len(below) == 1:
                below[0]["t"] += "\u0304"
            else:
                txt = assemble(below)
                for c in below:
                    alive.remove(c)
                ref = max(below, key=lambda c: c["size"])
                alive.append({**ref, "t": "\\overline{" + txt + "}",
                              "x0": min(c["x0"] for c in below), "x1": max(c["x1"] for c in below)})
    return alive


def fix_line(t: str) -> str:
    t = re.sub(r"\u0338\s*=", "≠", t)
    t = re.sub(r"\u0338\s*∈", "∉", t)
    t = re.sub(r"\u0338\s*⊂", "⊄", t)
    t = t.replace("\u0338", "")
    # «cosz», «Rez» -> «cos z», «Re z» (в TeX между именем функции и аргументом нет пробела)
    return FUNC_RE.sub(lambda m: m.group(1) + " ", t)


def page_lines(page, body_size: float = 10.0) -> list[dict]:
    chars = [c for c in page_chars(page) if c["y1"] > HEADER_Y]
    for c in chars:
        c["small"] = c["size"] < 0.85 * body_size and not c["ext"] and c["t"] != "□"
    chars = apply_rules(chars, page_rules(page))
    # стопки кусочков больших скобок CMEX (|, (, [) в одной колонке -> один символ
    ext = sorted((c for c in chars if c["ext"] and c["t"] in "|()[]{}"), key=lambda c: (round(c["x0"]), c["y0"]))
    for a_, b_ in zip(ext, ext[1:]):
        if abs(a_["x0"] - b_["x0"]) < 1 and a_["t"] == b_["t"] and 0 < b_["y0"] - a_["y0"] <= 7.5:
            b_["y0"] = a_["y0"]
            b_["stack"] = True
            a_["dead"] = True
    chars = [c for c in chars if not c.get("dead")]
    # перечёркивание «̸» (≠, ∉): у глифа смещена базовая линия — сливаем с соседним знаком
    for neg in [c for c in chars if c["t"] == "\u0338"]:
        cand = [c for c in chars if c["t"] in "=∈⊂∃≡" and abs(c["base"] - neg["base"]) < 6
                and -2 < c["x0"] - neg["x0"] < 8]
        if cand:
            tgt = min(cand, key=lambda c: abs(c["x0"] - neg["x0"]))
            tgt["t"] = {"=": "≠", "∈": "∉", "⊂": "⊄", "∃": "∄", "≡": "≢"}[tgt["t"]]
        chars.remove(neg)
    # точка над буквой (Ȯ_r — проколотая окрестность): «˙» -> комбинируемая точка
    for dot in [c for c in chars if c["t"] == "˙"]:
        under = [c for c in chars if c is not dot and abs((c["x0"] + c["x1"]) / 2 - (dot["x0"] + dot["x1"]) / 2) < 3
                 and 1 < c["base"] - dot["base"] < 12]
        if under:
            min(under, key=lambda c: c["base"] - dot["base"])["t"] += "\u0307"
        chars.remove(dot)
    # строки: крупные символы по базовой линии
    lines: list[dict] = []
    for c in sorted((c for c in chars if not c["small"] and not c["ext"]), key=lambda c: c["base"]):
        if lines and abs(c["base"] - lines[-1]["base"]) <= 1.6:
            lines[-1]["chars"].append(c)
        else:
            lines.append({"base": c["base"], "chars": [c]})
    # знаки ∑ ∫ ∏ (CMEX) забирают свои пределы сверху и снизу
    for op in chars:
        if not (op.get("display") and op["t"] in "∑∏∫∮⋃") or not lines:
            continue
        key = (op["y0"] + op["y1"]) / 2 + 7
        L = min(lines, key=lambda L: abs(L["base"] - key))
        if abs(L["base"] - key) > 18.5:
            continue
        L["chars"].append(op)
        op["claimed"] = True
        for o in chars:
            if not o["small"] or o.get("claimed") or not (op["x0"] - 3 <= (o["x0"] + o["x1"]) / 2 <= op["x1"] + 7):
                continue
            d = o["base"] - L["base"]
            nearest = min(lines, key=lambda M: abs(M["base"] - o["base"]))
            if nearest is not L and abs(nearest["base"] - o["base"]) <= 5 and any(
                    not c["small"] and -1 <= o["x0"] - c["x1"] <= 3 for c in nearest["chars"]):
                continue  # обычный индекс соседней строки (вплотную к символу слева)
            if -21 <= d <= -5:
                o["force"] = "^"
            elif 5 <= d <= 21:
                o["force"] = "_"
            else:
                continue
            o["claimed"] = True
            L["chars"].append(o)
    # остальные мелкие символы (индексы) и знаки CMEX — к ближайшей строке
    orphans = []
    for c in chars:
        if not (c["small"] or c["ext"]) or c.get("claimed"):
            continue
        key = ((c["y0"] + c["y1"]) / 2 + (2 if c.get("stack") else 7)) if c["ext"] else c["base"]
        best = min(lines, key=lambda L: abs(L["base"] - key), default=None)
        if best is not None and abs(best["base"] - key) <= 18.5:
            best["chars"].append(c)
        else:
            orphans.append(c)
    for c in sorted(orphans, key=lambda c: c["base"]):
        for L in lines:
            if L.get("orphan") and abs(L["base"] - c["base"]) <= 1.6:
                L["chars"].append(c)
                break
        else:
            lines.append({"base": c["base"], "chars": [c], "orphan": True})
    lines.sort(key=lambda L: L["base"])
    out = []
    for L in lines:
        text = fix_line(assemble(L["chars"]).strip())
        if text:
            out.append({"x0": min(c["x0"] for c in L["chars"]), "base": L["base"], "text": text})
    return out


# --------------------------------------------------------------------------- #
# 3. Абзацы
# --------------------------------------------------------------------------- #
CYR_WORD = re.compile(r"[А-Яа-яЁё]{3,}")


def is_text_line(t: str) -> bool:
    return bool(CYR_WORD.search(t))


def _norm_head(t: str) -> str:
    return re.sub(r"[\s.\-–—§]", "", t).lower()


def paragraphs(lines: list[dict], heads: list[str] = ()) -> list[tuple[str, bool]]:
    """Абзацы страницы: (текст, начинается ли с красной строки/метки)."""
    text_x = [round(L["x0"]) for L in lines if is_text_line(L["text"])]
    margin = Counter(text_x).most_common(1)[0][0] if text_x else 44
    paras: list[list[dict]] = []
    for L in lines:
        t = L["text"]
        indented = margin + 6 <= L["x0"] <= margin + 25
        new = (is_text_line(t) and indented and re.match(r"[А-ЯЁ0-9„«(]", t)) \
            or SECTION_RE.match(t) or (LABEL_RE.match(t) and L["x0"] < margin + 25) \
            or any(_norm_head(t).startswith(h[:20]) for h in heads)
        if new or not paras:
            paras.append([L])
            L["new"] = bool(new)
        else:
            paras[-1].append(L)
    out = []
    for P in paras:
        s = ""
        prev_text = True
        for L in P:
            t = L["text"]
            cur_text = is_text_line(t)
            if not s:
                s = t
            elif s.endswith("-") and re.match(r"[а-яё]", t) and prev_text:
                s = s[:-1] + t
            elif cur_text and prev_text:
                s += " " + t
            else:
                s += "\n" + t
            prev_text = cur_text
        out.append((s.strip(), P[0].get("new", False)))
    return out


def split_long(text: str) -> list[str]:
    if len(text) <= MAX_CHARS:
        return [text]
    sents = re.split(r"(?<=[.!?])\s+(?=[А-ЯЁ])", text)
    out, cur = [], ""
    for s in sents:
        if cur and len(cur) + len(s) > MAX_CHARS:
            out.append(cur.strip())
            cur = ""
        cur += s + " "
    if cur.strip():
        out.append(cur.strip())
    # отдельные «предложения» длиннее предела (длинные выкладки) режем по строкам
    res = []
    for part in out:
        while len(part) > MAX_CHARS * 1.3:
            cut = part.rfind("\n", 0, MAX_CHARS)
            cut = cut if cut > MAX_CHARS // 3 else part.rfind(" ", 0, MAX_CHARS)
            res.append(part[:cut].strip())
            part = part[cut:].strip()
        res.append(part)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--report", default=None)
    a = ap.parse_args()

    doc = pymupdf.open(a.pdf)
    # разделы — из оглавления PDF: [уровень, «4.2 Теорема Коши …», страница]
    toc = [(lvl, title.strip(), pg) for lvl, title, pg in doc.get_toc() if re.match(r"\d", title)]
    section, chapter = "", ""
    unmatched = []
    items: list[dict] = []  # {page, section, text}
    for pno, page in enumerate(doc, start=1):
        heads = [(lvl, t) for lvl, t, pg in toc if pg == pno]
        hnorm = [_norm_head(t) for _, t in heads]
        found = set()
        pars = []
        for text, is_new in paragraphs(page_lines(page), hnorm):
            # «…постоянна. Доказательство. …», «□ Теорема 5.5 …» внутри абзаца -> отдельные абзацы
            parts = INNER_LABEL_RE.split(text)
            pars.append((parts[0], is_new))
            pars += [(x, True) for x in parts[1:] if x.strip()]
        for n_par, (text, is_new) in enumerate(pars):
            starts_new = bool(LABEL_RE.match(text))
            for k, (lvl, t) in enumerate(heads):
                if k not in found and _norm_head(text).startswith(hnorm[k][:20]):
                    found.add(k)
                    num, title = t.split(" ", 1)
                    if lvl == 1:
                        chapter = f"§ {num}. {title}"
                        section = chapter
                    else:
                        section = f"{chapter} / {num}. {title}"
                    starts_new = True
            # продолжение абзаца с предыдущей страницы
            if (n_par == 0 and not is_new and not starts_new and items and items[-1]["page"] == pno - 1
                    and len(items[-1]["text"]) + len(text) <= MAX_CHARS):
                items[-1]["text"] += ("\n" if not is_text_line(text.split("\n")[0]) else " ") + text
                continue
            # пункты (i), (ii) формулировки — в блок формулировки
            if (ENUM_RE.match(text) and items and (LABEL_RE.match(items[-1]["text"]) or items[-1].get("enum"))
                    and len(items[-1]["text"]) + len(text) <= MAX_CHARS):
                items[-1]["text"] += "\n" + text
                items[-1]["enum"] = True
                continue
            if (items and not starts_new and len(text) < MIN_CHARS
                    and items[-1]["page"] == pno and len(items[-1]["text"]) + len(text) <= MAX_CHARS):
                items[-1]["text"] += "\n" + text
                continue
            items.append({"page": pno, "section": section, "text": text,
                          "head": starts_new and not LABEL_RE.match(text)})
        unmatched += [heads[k][1] for k in range(len(heads)) if k not in found]
    if unmatched:
        print("WARNING: заголовки оглавления не найдены в тексте:", unmatched)

    # короткий заголовок раздела или «Теорема 5.4 (Морера).» склеиваем с продолжением
    merged: list[dict] = []
    for it in items:
        prev = merged[-1] if merged else None
        if prev and len(prev["text"]) < 90 and (LABEL_RE.match(prev["text"]) or prev.get("head")) \
                and not it.get("head") and not LABEL_RE.match(it["text"]) \
                and prev["page"] in (it["page"], it["page"] - 1):
            prev["section"] = it["section"]
            prev["text"] += ("\n" if prev.get("head") else " ") + it["text"]
            prev["head"] = False
        else:
            merged.append(dict(it))

    rows = []
    for it in merged:
        for part in split_long(it["text"]):
            rows.append({"block_id": f"b_{len(rows) + 1:04d}", "page": it["page"],
                         "section": it["section"], "text": part})
    with open(a.output, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    lens = sorted(len(r["text"]) for r in rows)
    labels = Counter(m.group(1).split()[0].strip(".") for r in rows for m in [LABEL_RE.match(r["text"])] if m)
    rep = [f"pages={len(doc)} blocks={len(rows)}",
           f"len: min={lens[0]} median={lens[len(lens) // 2]} max={lens[-1]}",
           f"sections={len({r['section'] for r in rows})}",
           f"blocks starting with label: {dict(labels)}"]
    print("\n".join(rep))
    if a.report:
        open(a.report, "w", encoding="utf-8").write("\n".join(rep))


if __name__ == "__main__":
    main()
