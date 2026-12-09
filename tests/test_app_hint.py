"""
示例预览的按钮指路
==================

`render_hint` 被「序列判读」和「突变扫描」两页复用，而两页的按钮名不同（运行判读 / 运行扫描）。
它曾经把按钮名写死成「运行判读」，于是扫描页点完示例会指导用户去点一个那一页根本不存在的按钮。
这类错误字符串层面完全合法，只能靠断言"哪个模式说哪个按钮"来守。
"""

import pytest

# app.py 顶层会 import gradio；CI 里若未装 gradio 则跳过这一组
pytest.importorskip("gradio")

from app import EXAMPLES, HINTS, render_hint


def _render(mode: str) -> str:
    e = next(x for x in EXAMPLES if x["task"] == "splice_site")
    return render_hint(e["name"], e["sequence"], e["task"], e["note"], e["label"], mode=mode)


def test_cls_hint_points_at_classify_button_only():
    h = _render("cls")
    assert "运行判读" in h
    assert "运行扫描" not in h, "判读页不该提到扫描按钮"


def test_ism_hint_points_at_scan_button_only():
    h = _render("ism")
    assert "运行扫描" in h
    assert "运行判读" not in h, "扫描页没有「运行判读」按钮，指过去用户会找不到"


def test_every_tab_has_its_own_hint():
    """两个 Tab 各有一条文案，且不是同一条 —— 防止有人为了省事又合并回一条。"""
    assert set(HINTS) == {"cls", "ism"}
    assert HINTS["cls"] != HINTS["ism"]
