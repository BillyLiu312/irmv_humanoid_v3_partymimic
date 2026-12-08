"""Make a local video review page with per-motion chapter buttons."""
import html
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/retarget_review_20261201"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--revision-report", type=Path,
                        help="Add source, hand, confirmed-limit and diagnostic evidence for a new embodiment")
    args = parser.parse_args()
    out = args.out.resolve()
    overview = json.loads((out / "all_40_motions_2s_each.json").read_text())
    examples = json.loads((out / "source_vs_irmv_examples.json").read_text())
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
    if args.revision_report:
        revision = args.revision_report.resolve()
        rel = Path(os.path.relpath(revision, out)).as_posix()
        limits = json.loads((revision / "latest_limit_overrides.json").read_text())
        audit = json.loads((out / "retarget_validation.json").read_text())
        previous = json.loads((out / "previous_contact_diagnostics.json").read_text())
        old = {r["motion"]: r for r in previous["per_motion"]}
        table = "".join(f'<tr><td>{html.escape(name)}</td><td>{r["lower"]:g}°</td><td>{r["upper"]:g}°</td></tr>'
                        for name, r in limits["joints"].items())
        issues = sorted(audit["per_motion"], key=lambda r: (
            r["self_penetration_over_3cm_fraction"]-old[r["motion"]]["self_penetration_over_3cm_fraction"]), reverse=True)[:6]
        contacts = "".join(f'<tr><td>{html.escape(r["motion"])}</td><td>{old[r["motion"]]["self_penetration_over_3cm_fraction"]:.1%}</td>'
                           f'<td>{r["self_penetration_over_3cm_fraction"]:.1%}</td>'
                           f'<td>{r["waist_within_half_degree_of_limit_fraction"]:.1%}</td></tr>' for r in issues)
        downloads = "".join(f'<li>{html.escape(r["motion"])}：<a href="motions/{html.escape(r["motion"])}.npz">完整 NPZ</a> · '
                            f'<a href="motions/{html.escape(r["motion"])}.csv">完整 CSV</a></li>' for r in audit["per_motion"])
        section = f'''<div class="card"><h2>2026-12-08 新本体 · 待你审批</h2>
<p><strong>尚未开始训练。</strong>本次审批对象为以下新模型和完整的 {audit['motion_count']} 条重定向动作，共 {audit['total_frames']:,} 帧、50 Hz。
审批后才会启动新训练，再进行新权重的 Pico 管线验证、两个仓库推送及 Release 发布。</p>
<p>保留 25 个主动关节，颈部零位固定。forearm_roll 更名为 forearm_pitch；前臂采用新结构，其他关节轴沿用旧训练版。
红色限位来自你提供的图片，右前臂范围由你明确确认。未改动的限位、PD 和 armature 继承旧版。</p>
<table><tr><th>关节</th><th>下限</th><th>上限</th></tr>{table}</table>
<p><a href="{rel}/joint_limit_source.png">原始限位图片</a> · <a href="{rel}/source_audit.json">本体差异与来源记录</a> ·
<a href="{rel}/asset_validation.json">CPU 资产验证</a> · <a href="approval_request.json">本次审批对象与哈希</a></p>
<h3>G1 固定橡胶手重新安装</h3><p>旧安装中心在新模型上偏离 46.67 mm。候选对左右 G1 手和支架整体绕 x 轴旋转 +90° / -90°，
同步变换碰撞体、质心和完整惯量；使用 G1 来源惯量，保持 25 自由度。</p>
<img src="{rel}/hand_mount_comparison.png" style="width:100%" alt="新 CAD、沿用旧安装和重新安装 G1 hand 的对比">
<p><a href="{rel}/hand_validation.json">安装和惯量验证</a>。新 URDF 中躯干质量由 11.987909 kg 变为 10.486306 kg，与新 Excel 一致；该变化也已纳入候选模型。</p>
<h3>限位与接触诊断</h3><p>全部帧通过关节顺序、有限值、四元数和限位检查，最大浮点限位偏差为 {audit['max_limit_excess_rad']:.2g} rad。
没有删帧、筛选动作或增加根部贴地平移。以下按相对旧版自穿透比例增量排序列出六条动作；全部结果在 CSV 中。
自穿透统计按 10 Hz 采样，是几何诊断，不是动态平衡或训练通过率。旧版参考同样存在自穿透。</p>
<table><tr><th>动作</th><th>旧版穿透 &gt;3 cm</th><th>新版穿透 &gt;3 cm</th><th>腰部贴近限位</th></tr>{contacts}</table>
<p><a href="per_motion_diagnostics.csv">全部逐动作诊断</a> · <a href="contact_comparison.csv">新旧接触比较</a> ·
<a href="retarget_validation.json">完整验证</a></p>
<img src="limit_proximity.png" style="max-width:850px;width:100%" alt="各动作靠近腰部和前臂限位的时间比例">
<details><summary>下载全部 40 条完整动作</summary><ul>{downloads}</ul></details></div>'''
        page = page.replace('<div class="card"><h2>40 条总览', section + '<div class="card"><h2>40 条总览', 1)
        page = page.replace('</style>', 'table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:8px;border-bottom:1px solid #d9e1e8}details{margin:20px 0}</style>')
    (out / "index.html").write_text(page)
    print(out / "index.html")


if __name__ == "__main__":
    main()
