"""Нормализация текста и формул для поиска.

Одна и та же функция применяется к корпусу (build_index) и к вопросам (predict),
поэтому формула, записанная в учебнике и в варианте ответа по-разному
(LaTeX / Unicode из PDF / разные макросы), даёт одинаковые токены.

Три представления:
  * bm25_tokens(text)  — стеммированные слова + математические n-граммы (префикс m_)
                         + токены ссылок (ref_teorema_5_3, ref_eq_5_2);
  * dense_text(text)   — текст, где формулы дополнены русской вербализацией;
  * raw                — исходный текст, отдаётся LLM без изменений.
Всё детерминированно, без вызовов LLM.
"""
from __future__ import annotations

import re
import unicodedata

try:  # pure-python Snowball, есть в requirements.txt
    import snowballstemmer

    _STEMMER = snowballstemmer.stemmer("russian")

    def _stem(w: str) -> str:
        return _STEMMER.stemWord(w)
except ImportError:  # запасной вариант, только для локальной отладки
    _SUFFIXES = sorted(
        "ами ями ого его ому ему ыми ими ых их ая яя ое ее ой ей ую юю ом ем ах ях ам ям "
        "ия ие ий ья ье ов ев ы и а я о е у ю ь й".split(), key=len, reverse=True)

    def _stem(w: str) -> str:
        for s in _SUFFIXES:
            if len(w) - len(s) >= 3 and w.endswith(s):
                return w[: -len(s)]
        return w

# --------------------------------------------------------------------------- #
# 1. Выделение математических фрагментов
# --------------------------------------------------------------------------- #
_LATEX_SPAN = re.compile(
    r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\$(.+?)\$|\\\((.+?)\\\)", re.S)
# Символы, по которым «сырой» фрагмент из PDF считается формулой
_MATH_TRIGGER = re.compile(r"[=^_∂∫∮∑∏∞≤≥≠±−+/\\|<>!′'·×→∈∉⊂≡∇Δ]|z̄|\d")
_CYR = re.compile(r"[А-Яа-яЁё]")


def split_math(text: str) -> tuple[str, list[str]]:
    """Возвращает (текст без формул, список формул).

    1) LaTeX-фрагменты $..$, $$..$$, \\[..\\], \\(..\\);
    2) в оставшемся тексте — отрезки без кириллицы, содержащие
       математические символы (так выглядят формулы, извлечённые из PDF).
    """
    formulas: list[str] = []

    def _take(m: re.Match) -> str:
        formulas.append(next(g for g in m.groups() if g is not None))
        return " "

    rest = _LATEX_SPAN.sub(_take, text)
    # куски между кириллическими словами
    parts = re.split(r"([А-Яа-яЁё][А-Яа-яЁё\-]*)", rest)
    out = []
    for p in parts:
        if not p or _CYR.match(p):
            out.append(p)
            continue
        seg = p.strip(" ,.;:")
        if len(seg) >= 2 and _MATH_TRIGGER.search(seg) and re.search(r"[A-Za-zα-ωΑ-Ω∂∫∮∑∞]", seg):
            formulas.append(seg)
            out.append(" ")
        else:
            out.append(p)
    return "".join(out), formulas


# --------------------------------------------------------------------------- #
# 2. Канонизация формулы
# --------------------------------------------------------------------------- #
_GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "varepsilon": "ε", "epsilon": "ε",
    "zeta": "ζ", "eta": "η", "theta": "θ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ",
    "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "varphi": "φ", "phi": "φ", "psi": "ψ",
    "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Omega": "Ω",
}
_GREEK_NAME = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "eps", "ζ": "zeta",
    "η": "eta", "θ": "theta", "λ": "lambda", "μ": "mu", "ν": "nu", "ξ": "xi", "π": "pi",
    "ρ": "rho", "σ": "sigma", "τ": "tau", "φ": "phi", "ϕ": "phi", "ψ": "psi", "ω": "omega",
    "Γ": "Gamma", "Δ": "Delta", "Ω": "Omega", "ϱ": "rho", "κ": "kappa", "ϰ": "kappa",
    "ϑ": "theta", "χ": "chi",
}
# порядок важен
_RULES: list[tuple[str, str]] = [
    # после NFD «≠», «≢», «∉» распадаются на знак + U+0338: собираем отрицания обратно
    (r"=\u0338", " ne "), (r"≡\u0338", " nequiv "), (r"∈\u0338", " notin "), (r"⊂\u0338", " notsubset "),
    (r"\\not\s*\\equiv|\\not\s*≡", " nequiv "), (r"\\not\s*=", " ne "),
    # штрих перед индексом: u′_x (так в учебнике) == u_x (так в вопросах); v_x′ -> v_x
    (r"([A-Za-z])\s*[′']\s*_", r"\1_"),
    (r"(_\{?[a-z]\}?)\s*[′'](?![′'])", r"\1"),
    # лапласиан △ (U+25B3) / \Delta u; ∆ (U+2206) в учебнике — треугольник/приращение
    (r"△|\\triangle", " laplacian "), (r"∆", " Delta "),
    # Ȯ_r(a) — проколотая окрестность (точка над буквой, U+0307)
    (r"([A-Za-z])\u0307", r" \1dot "), (r"\\dot\s*\{?\s*([A-Za-z])\s*\}?", r" \1dot "),
    (r"𝔻", " DD "), (r"𝕋", " TT "),
    (r"\\(?:left|right|big|Big|bigg|Bigg)\b", " "),
    (r"\\(?:displaystyle|textstyle|limits|nolimits|quad|qquad)\b", " "),
    (r"\\[,;:! ]", " "),
    (r"\\(?:mathrm|operatorname|text|mathit)\s*\{\s*(\w+)\s*\}", r" \1 "),
    (r"\\mathbb\s*\{?\s*([CRNZ])\s*\}?", r" \1\1 "),
    (r"ℂ", " CC "), (r"ℝ", " RR "), (r"ℕ", " NN "), (r"ℤ", " ZZ "),
    # черта над переменной: \bar z, \bar{z}, \overline{z}, z̄ (комбинирующий макрон)
    (r"\\(?:bar|overline)\s*\{\s*([A-Za-z])\s*\}", r" \1bar "),
    (r"\\(?:bar|overline)\s*([A-Za-z])", r" \1bar "),
    (r"([A-Za-z])[\u0304\u0305]", r" \1bar "),
    (r"\\(?:bar|overline)\s*\{", " conj { "),
    (r"\\partial|∂", " partial "),
    (r"\\oint|∮", " oint "),
    (r"\\iint|∬", " iint "),
    (r"\\int|∫", " int "),
    (r"\\sum|∑", " sum "),
    (r"\\prod|∏", " prod "),
    (r"\\infty|∞", " inf "),
    (r"\\(?:leqslant|leq|le)\b|≤|⩽", " le "),
    (r"\\(?:geqslant|geq|ge)\b|≥|⩾", " ge "),
    (r"\\(?:neq|ne)\b|≠", " ne "),
    (r"\\equiv|≡", " equiv "),
    (r"\\(?:to|rightarrow)\b|→", " to "),
    (r"\\notin|∉", " notin "),
    (r"\\in\b|∈", " in "),
    (r"\\(?:subset|subseteq)\b|⊂|⊆", " subset "),
    (r"\\setminus|∖", " setminus "),
    (r"\\(?:cdot|times)\b|·|⋅|×", " "),
    (r"\\nabla|∇", " nabla "),
    (r"\\sqrt", " sqrt "),
    (r"\\lim\b", " lim "),
    (r"\\(exp|sin|cos|tan|sinh|cosh|log|ln|arg|Re|Im|Res|res|max|min|sup|inf)\b", r" \1 "),
    (r"[−–—]", "-"),
    (r"[′’`]", "'"),
    (r"\\prime", "'"),
]
_RULES_C = [(re.compile(p), r) for p, r in _RULES]

KEYWORDS = sorted({
    "partial", "oint", "iint", "int", "sum", "prod", "inf", "le", "ge", "ne", "equiv",
    "to", "notin", "in", "subset", "setminus", "nabla", "sqrt", "lim", "exp", "sin",
    "cos", "tan", "sinh", "cosh", "log", "ln", "arg", "Re", "Im", "Res", "res", "max",
    "min", "sup", "conj", "CC", "RR", "NN", "ZZ", "DD", "TT", "nequiv", "notsubset",
    "laplacian", "Odot",
    "zbar", "wbar", "fbar", "abar", "ubar", "vbar", "xbar", "ybar",
    *_GREEK_NAME.values(),
}, key=len, reverse=True)
_TOKEN_RE = re.compile(
    r"(?:" + "|".join(map(re.escape, KEYWORDS)) + r")(?![A-Za-z])"
    r"|[A-Za-z]|\d+(?:\.\d+)?|[+\-=!^_/|<>(),']")
_SPECIAL_UNIGRAMS = set(KEYWORDS)


def _expand_frac(s: str) -> str:
    """\\frac{a}{b}, \\tfrac12, \\dfrac a b -> (a)/(b) с учётом вложенных скобок."""
    def read_arg(i: int) -> tuple[str, int]:
        while i < len(s) and s[i] == " ":
            i += 1
        if i >= len(s):
            return "", i
        if s[i] == "{":
            depth, j = 0, i
            while j < len(s):
                if s[j] == "{":
                    depth += 1
                elif s[j] == "}":
                    depth -= 1
                    if depth == 0:
                        return s[i + 1:j], j + 1
                j += 1
            return s[i + 1:], len(s)
        if s[i] == "\\":
            m = re.match(r"\\[A-Za-z]+", s[i:])
            if m:
                return m.group(0), i + len(m.group(0))
        return s[i], i + 1

    for _ in range(20):  # вложенность
        m = re.search(r"\\[dt]?frac", s)
        if not m:
            break
        a, j = read_arg(m.end())
        b, k = read_arg(j)
        s = s[:m.start()] + f" ( {a} ) / ( {b} ) " + s[k:]
    return s


def canon_formula(f: str) -> str:
    s = unicodedata.normalize("NFC", f)
    # NFC может «склеить» z+U+0304 не во всех случаях; разложим обратно
    s = unicodedata.normalize("NFD", s)
    s = _expand_frac(s)
    for name, ch in _GREEK.items():
        s = re.sub(r"\\" + name + r"(?![A-Za-z])", f" {ch} ", s)
    for pat, rep in _RULES_C:
        s = pat.sub(rep, s)
    for ch, name in _GREEK_NAME.items():
        s = s.replace(ch, f" {name} ")
    s = s.replace("\\", " ")
    s = s.replace("{", " ").replace("}", " ")
    return re.sub(r"\s+", " ", s).strip()


def formula_tokens(f: str) -> list[str]:
    """Токены канонической формулы. Скобки отбрасываются: (∂f)/(∂z̄) и ∂f/∂z̄
    должны совпадать; знаки, индексы, степени и ! сохраняются."""
    return [t for t in _TOKEN_RE.findall(canon_formula(f)) if t not in "(),"]


# «Понятийные» токены: разные записи одного объекта -> один токен (и в корпусе, и в запросе)
_CONCEPTS: list[tuple[str, str]] = [
    ("dbar", r"partial \S* ?/ ?partial zbar|_ x \+ i \S+ _ y"
             r"|partial \S* ?/ ?partial x \+ i \S* ?partial \S* ?/ ?partial y"),
    ("dz", r"partial \S* ?/ ?partial z(?!bar)|_ x - i \S+ _ y"
           r"|partial \S* ?/ ?partial x - i \S* ?partial \S* ?/ ?partial y"),
    ("cauchy_riemann", r"u _ x = v _ y|u _ y = - v _ x|v _ y = u _ x|v _ x = - u _ y"
                       r"|partial u / partial x = partial v / partial y|partial u / partial y = - partial v / partial x"
                       r"|partial f / partial x = - i partial f / partial y"),
    ("laplace", r"_ x x \+ \S+ _ y y|_ xx|_ yy|Delta \S+ = 0|partial \^ 2|laplacian"),
    ("not_identically", r"nequiv"),
    ("punctured", r"[A-Z]dot"),
    ("cauchy_formula", r"! / 2 pi i|1 / 2 pi i"),
    ("taylor_coef", r"\^ n \S* / n !|f \^ n \S* / n !|c _ n = "),
    ("contour_int", r"oint|int _ gamma|int _ \| z"),
    ("residue", r"(?<![a-z])(?:Res|res)(?![a-z])"),
    ("unit_circle", r"\| z \| = 1|\| z \| < 1"),
]
_CONCEPTS_C = [(n, re.compile(p)) for n, p in _CONCEPTS]


def concept_tokens(f: str) -> list[str]:
    c = " ".join(formula_tokens(f))
    return [f"m_concept_{n}" for n, p in _CONCEPTS_C if p.search(c)]


def math_ngrams(f: str, nmax: int = 3) -> list[str]:
    """Униграммы только для «значимых» символов + все 2- и 3-граммы.

    Порядок и знаки сохраняются: u_x=v_y и u_y=-v_x дают разные n-граммы,
    \\partial f/\\partial\\bar z и \\partial f/\\partial z — тоже.
    """
    t = formula_tokens(f)
    out = [f"m_{x}" for x in t if x in _SPECIAL_UNIGRAMS or x == "!"] + concept_tokens(f)
    for n in range(2, nmax + 1):
        out += ["m_" + "_".join(t[i:i + n]) for i in range(len(t) - n + 1)]
    return out


# --------------------------------------------------------------------------- #
# 3. Вербализация (для dense-эмбеддингов). Только правила, без LLM.
# --------------------------------------------------------------------------- #
_VERBAL: list[tuple[str, str]] = [
    (r"partial \S* ?\)? ?/ ?\(? ?partial zbar|_ x \+ i \S+ _ y", "производная по сопряжённому z"),
    (r"partial \S* ?\)? ?/ ?\(? ?partial z(?!bar)", "производная по z"),
    (r"partial \S* ?\)? ?/ ?\(? ?partial [xy]", "частная производная"),
    (r"u _ x = v _ y|u _ y = - v _ x|partial u / partial x = partial v / partial y"
     r"|partial u / partial y = - partial v / partial x|v _ x = - u _ y|v _ y = u _ x", "условия Коши-Римана"),
    (r"partial \^ 2|_ xx|_ yy|nabla \^ 2|Delta u = 0|laplacian", "уравнение Лапласа гармоническая функция"),
    (r"nequiv", "не равна тождественно"),
    (r"(?<![a-z])ne(?![a-z])", "не равно"),
    (r"[A-Z]dot", "проколотая окрестность"),
    (r"zbar", "сопряжённое z"),
    (r"oint", "интеграл по замкнутому контуру"),
    (r"(?<![a-z])int(?![a-z])", "интеграл"),
    (r"sum", "ряд сумма"),
    (r"\^ [nkm] (?!\+)", "степень или производная порядка n"),
    (r"' '", "вторая производная"),
    (r"[A-Za-z0-9)] !", "факториал"),
    (r"(?<![a-z])(?:Res|res)(?![a-z])", "вычет"),
    (r"\| z \| < 1", "единичный круг"),
    (r"\| z \| = 1", "единичная окружность"),
    (r"\| z - [a-z0-9] \| [<=]", "круг окружность с центром"),
    (r"(?<![a-z])equiv 0", "тождественно равна нулю"),
    (r"(?<![a-z])equiv", "тождественно"),
    (r"(?<![a-z])lim(?![a-z])", "предел"),
    (r"(?<![a-z])inf(?![a-z])", "бесконечность"),
    (r"2 pi i", "два пи i"),
    (r"exp|e \^", "экспонента"),
    (r"(?<![a-z])sin(?![a-z])", "синус"),
    (r"(?<![a-z])cos(?![a-z])", "косинус"),
    (r"(?<![a-z])log|(?<![a-z])ln(?![a-z])", "логарифм"),
    (r"setminus", "без"),
    (r"CC", "комплексная плоскость"),
    (r"(?<![a-z])le(?![a-z])", "не больше"),
    (r"(?<![a-z])ge(?![a-z])", "не меньше"),
    (r"gamma", "кривая гамма"),
]
_VERBAL_C = [(re.compile(p), r) for p, r in _VERBAL]


def verbalize(f: str) -> str:
    c = " ".join(formula_tokens(f))
    seen, words = set(), []
    for pat, phrase in _VERBAL_C:
        if pat.search(c) and phrase not in seen:
            seen.add(phrase)
            words.append(phrase)
    return ", ".join(words)


# --------------------------------------------------------------------------- #
# 4. Слова и ссылки на нумерованные объекты
# --------------------------------------------------------------------------- #
_STOP = set("""и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по
только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или ни
быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей может они тут где есть
надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под будет ж тогда кто
этот того потому этого какой совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда
зачем всех никогда можно при наконец два об другой хоть после над больше тот через эти нас про
всего них какая много разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том
нельзя такой им более всегда конечно всю между это которые который которая которой""".split())

_KIND = {
    "теорем": "teorema", "лемм": "lemma", "следстви": "sledstvie", "определени": "opredelenie",
    "замечани": "zamechanie", "пример": "primer", "утверждени": "utverzhdenie",
    "предложени": "predlozhenie",
}
_REF_RE = re.compile(
    r"(теорем|лемм|следстви|определени|замечани|пример|утверждени|предложени)[а-яё]*"
    r"\s*(\d+\.\d+)", re.I)
_EQREF_RE = re.compile(r"(?:\(|\\tag\{|\\eqref\{|формул[а-яё]*\s*\()\s*(\d+\.\d+)\s*[)}]", re.I)
_WORD_RE = re.compile(r"[а-яёa-z]+", re.I)


def ref_tokens(text: str) -> list[str]:
    out = []
    for kind, num in _REF_RE.findall(text):
        out.append(f"ref_{_KIND[kind.lower()]}_{num.replace('.', '_')}")
    for num in _EQREF_RE.findall(text):
        out.append(f"ref_eq_{num.replace('.', '_')}")
    return out


def word_tokens(text: str) -> list[str]:
    out = []
    for w in _WORD_RE.findall(text.lower().replace("ё", "е")):
        if w in _STOP or len(w) < 2:
            continue
        out.append(_stem(w) if _CYR.match(w) else w)
    return out


# --------------------------------------------------------------------------- #
# 5. Публичные функции
# --------------------------------------------------------------------------- #
def bm25_tokens(text: str, math_norm: bool = True) -> list[str]:
    if not math_norm:  # абляция: обычная токенизация, формулы как есть
        return word_tokens(text) + [w.lower() for w in re.findall(r"[A-Za-z]+", text)]
    plain, formulas = split_math(text)
    toks = word_tokens(plain) + ref_tokens(text)
    for f in formulas:
        toks += math_ngrams(f)
    return toks


def dense_text(text: str, math_norm: bool = True) -> str:
    if not math_norm:
        return re.sub(r"\s+", " ", text).strip()
    def _repl(m: re.Match) -> str:
        f = next(g for g in m.groups() if g is not None)
        v = verbalize(f)
        compact = " ".join(formula_tokens(f))[:120]
        return f" [{v}; {compact}] " if v else f" [{compact}] "

    s = _LATEX_SPAN.sub(_repl, text)
    # формулы без $ (PDF): дописываем вербализацию в конец
    _, raw_f = split_math(_LATEX_SPAN.sub(" ", text))
    extra = [verbalize(f) for f in raw_f]
    extra = [e for e in extra if e]
    if extra:
        s += " [" + "; ".join(dict.fromkeys(extra)) + "]"
    return re.sub(r"\s+", " ", s).strip()


def definition_labels(text: str) -> list[str]:
    """Метки объектов, которые ОПРЕДЕЛЯЮТСЯ в блоке (блок начинается с «Теорема 5.3»)."""
    labels = []
    # «Теорема 5.3.» / «Определение 2.3 (…)» в начале блока или в начале предложения
    for k, num in re.findall(
            r"(?:^|[.!?:]\s+|\n\s*)(Теорем|Лемм|Следстви|Определени|Замечани|Пример|Утверждени|"
            r"Предложени)[а-яё]*\s*(\d+\.\d+)\s*(?=[.(:]|$)", text.lstrip()):
        labels.append(f"ref_{_KIND[k.lower()]}_{num.replace('.', '_')}")
    for num in re.findall(r"\\tag\{\s*(\d+\.\d+)\s*\}", text):
        labels.append(f"ref_eq_{num.replace('.', '_')}")
    # номер формулы в конце выключной формулы: ...$$ (5.2)  или  ... (5.2)\n
    for num in re.findall(r"(?:\$\$|\\\])\s*\((\d+\.\d+)\)", text):
        labels.append(f"ref_eq_{num.replace('.', '_')}")
    # корпус из PDF: строка выключной формулы (без русских слов), оканчивающаяся «(5.2)»
    for line in text.splitlines():
        m = re.search(r"\((\d+\.\d+)\)\s*$", line)
        if m and not re.search(r"[А-Яа-яЁё]{3,}", line[:m.start()]):
            labels.append(f"ref_eq_{m.group(1).replace('.', '_')}")
    return labels
