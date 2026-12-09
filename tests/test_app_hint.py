"""
示例预览的抬头与按钮指路
========================

`render_hint` 被「序列判读」和「突变扫描」两页复用，而两页的抬头词与按钮名都不同
（READOUT / 运行判读 vs SCAN / 运行扫描）。它们曾经都被写死成判读版，于是扫描页顶着
READOUT 抬头、还指导用户去点一个那一页根本不存在的按钮。这类错误字符串层面完全合法，
只能靠断言"哪个模式说哪套词"来守。

「真值类别」两页都保留：扫描页知道示例本身属于哪一类是有用的参照，不该被顺手删掉。
"""

import pytest

# app.py 顶层会 import gradio；CI 里若未装 gradio 则跳过这一组
pytest.importorskip("gradio")

from app import EXAMPLES, PAGE_UI, render_hint


def _render(mode: str) -> str:
    e = next(x for x in EXAMPLES if x["task"] == "splice_site")
    return render_hint(e["name"], e["sequence"], e["task"], e["note"], e["label"], mode=mode)


def test_cls_page_uses_readout_wording():
    h = _render("cls")
    assert "READOUT ／" in h
    assert "运行判读" in h
    assert "运行扫描" not in h, "判读页不该提到扫描按钮"


def test_ism_page_uses_scan_wording():
    h = _render("ism")
    assert "SCAN ／" in h, "扫描页的示例预览不该顶着 READOUT 抬头"
    assert "READOUT" not in h
    assert "运行扫描" in h
    assert "运行判读" not in h, "扫描页没有「运行判读」按钮，指过去用户会找不到"


def test_truth_label_kept_on_both_pages():
    for mode in ("cls", "ism"):
        assert "<dt>真值类别</dt>" in _render(mode), f"{mode} 页丢了真值类别"


def test_every_page_has_its_own_wording():
    """两页各一套抬头与提示，且不相同 —— 防止有人为了省事又合并回一套。"""
    assert set(PAGE_UI) == {"cls", "ism"}
    assert PAGE_UI["cls"]["head"] != PAGE_UI["ism"]["head"]
    assert PAGE_UI["cls"]["hint"] != PAGE_UI["ism"]["hint"]
