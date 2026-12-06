"""
输入校验 `clean_sequence`
=========================

演示界面唯一的用户输入入口。它必须**拒绝**而不是静默修补：把 N 或 R 悄悄删掉、
或者把 5 bp 的序列补零送进模型，都会给出一个"有概率"的假答案，
而这恰恰是最容易被演示现场踩到的坑。
"""

import pytest

# app.py 顶层会 import gradio；CI 里若未装 gradio 则跳过这一组
pytest.importorskip("gradio")

from app import clean_sequence


def test_strips_whitespace_and_newlines():
    raw = "  ACGT\nACGT\tACGT ACGT ACGT ACGT  "      # 6 个 ACGT 块，中间夹换行/制表/空格
    assert clean_sequence(raw) == "ACGT" * 6


def test_uppercases_lowercase_input():
    assert clean_sequence("acgt" * 5) == "ACGT" * 5


def test_rejects_non_acgt_and_names_the_characters():
    """错误信息要指出具体哪些字符非法，否则用户不知道该删什么。"""
    with pytest.raises(ValueError) as e:
        clean_sequence("ACGTN" * 5)
    assert "N" in str(e.value)


def test_rejects_ambiguous_iupac_codes():
    for code in ("R", "Y", "S", "W", "K", "M", "B", "D", "H", "V", "N"):
        with pytest.raises(ValueError):
            clean_sequence(("ACGT" * 4) + code + ("ACGT" * 4))


def test_rejects_too_short():
    with pytest.raises(ValueError) as e:
        clean_sequence("ACGT" * 4)          # 16 bp < 20
    assert "短" in str(e.value)


def test_accepts_exact_lower_boundary():
    assert len(clean_sequence("ACGT" * 5)) == 20


def test_rejects_too_long():
    with pytest.raises(ValueError) as e:
        clean_sequence("ACGT" * 501)        # 2004 bp > 2000
    assert "长" in str(e.value)


def test_accepts_exact_upper_boundary():
    assert len(clean_sequence("ACGT" * 500)) == 2000


def test_none_and_empty_raise():
    with pytest.raises(ValueError):
        clean_sequence(None)
    with pytest.raises(ValueError):
        clean_sequence("   \n\t ")
