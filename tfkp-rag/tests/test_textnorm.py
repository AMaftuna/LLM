"""python tests/test_textnorm.py — проверки нормализации формул (без pytest)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import textnorm as t  # noqa: E402


def same(a, b):
    return t.formula_tokens(a) == t.formula_tokens(b)


def test_equivalent_notations():
    assert same(r"\frac{\partial f}{\partial \bar z}=0", "∂f/∂z̄ = 0")
    assert same(r"\partial f/\partial\overline{z}=0", r"\frac{\partial f}{\partial\bar{z}} = 0")
    assert same(r"z\in\mathbb C", "z ∈ ℂ")
    assert same(r"|z|\le 1", "|z| ≤ 1")
    assert same(r"\oint_\gamma f\,dz", "∮_γ f dz")


def test_distinctions_kept():
    assert not same(r"\partial f/\partial\bar z", r"\partial f/\partial z")   # черта над z
    assert not same(r"f_x+if_y", r"f_x-if_y")                                # знак
    assert not same(r"u_x=v_y", r"u_y=-v_x")
    assert not same(r"f^{(n)}(0)/n!", r"f^{(n)}(0)")                         # факториал


def test_concepts():
    for f in (r"\tfrac12(f_x+i f_y)=0", "∂f/∂z̄=0"):
        assert "m_concept_dbar" in t.concept_tokens(f)
    assert "m_concept_dz" in t.concept_tokens(r"\tfrac12(f_x-i f_y)=0")


def test_refs():
    assert "ref_teorema_5_3" in t.ref_tokens("по теореме 5.3")
    assert "ref_eq_5_2" in t.ref_tokens("из формулы (5.2)")
    assert t.definition_labels("Теорема 5.4 (Морера). Пусть f непрерывна") == ["ref_teorema_5_4"]
    assert "ref_eq_5_2" in t.definition_labels(r"$$f=g \tag{5.2}$$")


def test_pdf_corpus_notation():
    """Как формулы выглядят в corpus.jsonl после scripts/make_corpus.py."""
    # z̄ = z + U+0304 (черта восстановлена из векторной линии PDF)
    assert same("∂f/∂z̄ = 0", r"\frac{\partial f}{\partial\bar z}=0")
    assert not same("∂f/∂z̄", "∂f/∂z")
    # штрих перед индексом в учебнике: u′_x == u_x
    assert same("u′_x = v′_y", "u_x=v_y")
    assert "m_concept_cauchy_riemann" in t.concept_tokens("∂u/∂x = ∂v/∂y, ∂u/∂y = −∂v/∂x. (2.3)")
    assert "m_concept_cauchy_riemann" in t.concept_tokens("u′_x = v′_y")
    # отрицания не теряются при NFD
    assert "nequiv" in t.formula_tokens("f(z) ≢ 0") and "equiv" not in t.formula_tokens("f(z) ≢ 0")
    assert same("f(z) ≢ 0", r"f(z)\not\equiv 0")
    assert "ne" in t.formula_tokens("a ≠ 0") and "notin" in t.formula_tokens("z ∉ γ")
    assert not same("f ≡ 0", "f ≢ 0")
    # лапласиан △, проколотая окрестность Ȯ
    assert "m_concept_laplace" in t.concept_tokens("△u = ∂^2u/∂x^2 + ∂^2u/∂y^2 = 0")
    assert "m_concept_punctured" in t.concept_tokens("Ȯ_δ(a)")
    # интегральная формула Коши для производных и коэффициенты Тейлора
    assert "m_concept_cauchy_formula" in t.concept_tokens("f^{(n)}(z) = n!/2πi ∫_{γr} f(ζ)dζ/((ζ − z)^{n+1})")
    assert "m_concept_taylor_coef" in t.concept_tokens("c_n = f^{(n)}(z_0)/n!")
    assert same("c_n = f^{(n)}(z_0)/n!", r"c_n=\frac{f^{(n)}(z_0)}{n!}")
    assert not same("c_n = f^{(n)}(z_0)/n!", "c_n = f^{(n)}(z_0)")
    # знаки неравенств из AMS-шрифтов
    assert same("|f(z)| ⩽ M|z|^m", r"|f(z)|\le M|z|^m")


def test_pdf_equation_labels():
    txt = "Теорема 5.3. Голоморфная функция\nf^{(n)}(z) = n!/2πi ∫ dζ, n = 1,2..., (5.2)\nгде γ_r"
    assert t.definition_labels(txt) == ["ref_teorema_5_3", "ref_eq_5_2"]
    assert "ref_eq_2_3" not in t.definition_labels("Соотношения (2.3), которым удовлетворяют")
    assert t.definition_labels("Следствие 6.1 (Теорема Лиувилля). Целая") == ["ref_sledstvie_6_1"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
