"""Make a local video review page with per-motion chapter buttons."""
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/retarget_review_20261201"


def main():
    overview = json.loads((OUT / "all_40_motions_2s_each.json").read_text())
    examples = json.loads((OUT / "source_vs_irmv_examples.json").read_text())
    def buttons(items, player):
        return "\n".join(
            f'<button data-player="{player}" data-start="{row["video_start_s"]}">'
            f'<span>{row["index"]:02d}</span> {html.escape(row["source"])} '
            f'<small>源 {row["source_start_s"]:.2f}–{row["source_end_s"]:.2f} 秒</small></button>'
            for row in items)
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>IRMV 动作复核</title>
<style>body{font:16px system-ui,sans-serif;max-width:1280px;margin:32px auto;padding:0 20px;background:#f5f6f8;color:#1d2735}h1{font-size:26px}p{line-height:1.7}video{width:100%;background:#111;border-radius:10px}.card{background:white;border-radius:14px;padding:24px;margin:24px 0;box-shadow:0 2px 14px #00000008}.buttons{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:8px;margin-top:14px}button{text-align:left;border:1px solid #d9e1e8;border-radius:7px;padding:12px;background:#fff;color:inherit;cursor:pointer}button:hover{background:#edf4fa;border-color:#3679a8}button span{font-weight:bold;color:#3679a8}small{display:block;color:#657385;margin-top:5px}a{color:#236793}label{display:inline-flex;gap:8px;align-items:center;margin:10px 15px 0 0}</style>
<h1>IRMV 重定向动作复核</h1>
<p>左：G1 来源参考。右：IRMV 重定向结果。双肘标定 0°，根部高度直接来自 IK 输出；全部动作保留，未做筛除。视频为运动学播放，供你判断动作是否合适。</p>
<div class="card"><h2>40 条总览 · 每条 2 秒</h2><p>按名称排序，各取完整动作中间的连续 2 秒。点击动作名称可跳转；完整动作没有被截短。</p>
<video id="overview" controls preload="metadata" src="all_40_motions_2s_each.mp4"></video>
<label>播放速度 <select data-player="overview"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select></label>
<div class="buttons">OVERVIEW_BUTTONS</div></div>
<div class="card"><h2>此前讨论的区间 · G1 与 IRMV 对比</h2><p>保留源时间和地面高度，未添加模型高度修正。具体是来源动作还是重定向造成的问题，由你判读。</p>
<video id="examples" controls preload="metadata" src="source_vs_irmv_examples.mp4"></video>
<label>播放速度 <select data-player="examples"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select></label>
<div class="buttons">EXAMPLE_BUTTONS</div></div>
<p><a href="all_40_motions_2s_each.csv">总览源时间索引</a> · <a href="source_vs_irmv_examples.csv">例子源时间索引</a></p>
<script>document.querySelectorAll('button[data-start]').forEach(b=>b.onclick=()=>{const v=document.getElementById(b.dataset.player);v.currentTime=Number(b.dataset.start);v.play();v.scrollIntoView({behavior:'smooth',block:'center'});});document.querySelectorAll('select').forEach(s=>s.onchange=()=>{document.getElementById(s.dataset.player).playbackRate=Number(s.value);});</script></html>'''
    page = page.replace("OVERVIEW_BUTTONS", buttons(overview["sections"], "overview"))
    page = page.replace("EXAMPLE_BUTTONS", buttons(examples["sections"], "examples"))
    (OUT / "index.html").write_text(page)
    print(OUT / "index.html")


if __name__ == "__main__":
    main()
