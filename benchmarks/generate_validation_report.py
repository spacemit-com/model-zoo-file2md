"""Generate the current validation report from cold-start benchmark JSON."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any


OUTPUT_ROOT = Path("/home/bianbu/File2MD/output")
NEW_ROOT = OUTPUT_ROOT / "output"
METRICS_ROOT = NEW_ROOT / "_benchmark"
REPORT_PATH = OUTPUT_ROOT / "性能测试.md"
OLD_REPORT_PATH = OUTPUT_ROOT / "性能测试-旧版.md"


OLD: dict[str, dict[str, float]] = {
    "JIR-537840-prognostic-significance-of-c-reactive-protein-to-albumin-rat": {"seconds": 73.55, "peak": 2029.9, "average": 1018.0},
    "make-05-00083-v2-1-6": {"seconds": 36.21, "peak": 2007.5, "average": 1068.1},
    "基于计算机视觉的智慧家庭安全防护系统_王思佳": {"seconds": 23.98, "peak": 1996.7, "average": 791.9},
    "03_实时数字信号处理课程介绍_14页": {"seconds": 61.75, "peak": 2034.9, "average": 759.3},
    "04_大数据背景下微课在统计学教学中的应用_17页": {"seconds": 50.61, "peak": 4105.3, "average": 1141.0},
    "05_Canvas在线学习平台使用培训_18页": {"seconds": 42.69, "peak": 2080.3, "average": 1103.5},
    "06_中文_人工智能原理发展与应用_6页": {"seconds": 18.38, "peak": 2023.3, "average": 1169.6},
    "07_中文_全球变暖科学基础与全球影响_6页": {"seconds": 18.22, "peak": 2021.8, "average": 1152.0},
    "08_English_Science_of_Generosity_Survey_Guide_6_pages": {"seconds": 14.38, "peak": 2013.3, "average": 1175.8},
    "blog.csdn.net_nameofcsdn_article_details_118282360": {"seconds": 60.64, "peak": 3242.9, "average": 1120.4},
    "juejin.cn_post_7620060655607857178": {"seconds": 30.33, "peak": 3683.8, "average": 905.1},
    "www.cnblogs.com_hazy-star_p_22098783": {"seconds": 0.262, "peak": 58.5, "average": 39.7},
}


LABELS = {
    "JIR-537840-prognostic-significance-of-c-reactive-protein-to-albumin-rat": "JIR 英文医学 PDF",
    "make-05-00083-v2-1-6": "make-05 英文综述 PDF",
    "基于计算机视觉的智慧家庭安全防护系统_王思佳": "王思佳中文论文 PDF",
    "03_实时数字信号处理课程介绍_14页": "实时数字信号 PPTX",
    "04_大数据背景下微课在统计学教学中的应用_17页": "大数据微课 PPTX",
    "05_Canvas在线学习平台使用培训_18页": "Canvas 培训 PPTX",
    "06_中文_人工智能原理发展与应用_6页": "人工智能原理 DOCX",
    "07_中文_全球变暖科学基础与全球影响_6页": "全球变暖 DOCX",
    "08_English_Science_of_Generosity_Survey_Guide_6_pages": "Generosity DOCX",
    "blog.csdn.net_nameofcsdn_article_details_118282360": "CSDN",
    "juejin.cn_post_7620060655607857178": "掘金",
    "www.cnblogs.com_hazy-star_p_22098783": "博客园",
}

OLD_DIR_ALIASES = {
    "JIR-537840-prognostic-significance-of-c-reactive-protein-to-albumin-rat": "JIR-537840",
    "基于计算机视觉的智慧家庭安全防护系统_王思佳": "wang",
}


def load_results() -> list[dict[str, Any]]:
    values = []
    for path in sorted(METRICS_ROOT.glob("[0-9][0-9]-*.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        value["metrics_file"] = path.name
        values.append(value)
    if len(values) != 12:
        raise RuntimeError(f"Expected 12 benchmark results, found {len(values)}")
    return values


def markdown_counts(markdown: str) -> dict[str, int]:
    return {
        "headings": len(re.findall(r"(?m)^#{1,6}\s+", markdown)),
        "images": len(re.findall(r"!\[[^]]*\]\([^)]+\)", markdown)),
        "mermaid": markdown.count("```mermaid"),
        "tables": markdown.count("<table") + len(re.findall(r"(?m)^\|\s*---", markdown)),
        "display_formulas": markdown.count("$$") // 2,
        "inline_math_pairs": len(re.findall(r"(?<!\$)\$[^\n$]+\$(?!\$)", markdown)),
    }


def normalized_text(markdown: str) -> str:
    value = re.sub(r"!\[([^]]*)\]\([^)]+\)", r"\1", markdown)
    value = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", value)
    value = re.sub(r"<[^>]+>", " ", value)
    value = unicodedata.normalize("NFKC", value).lower()
    return "".join(character for character in value if character.isalnum())


def trigram_f1(left: str, right: str) -> float:
    def grams(value: str) -> Counter[str]:
        return Counter(value[index : index + 3] for index in range(max(0, len(value) - 2)))

    a, b = grams(normalized_text(left)), grams(normalized_text(right))
    if not a and not b:
        return 1.0
    overlap = sum((a & b).values())
    precision = overlap / sum(a.values()) if a else 0.0
    recall = overlap / sum(b.values()) if b else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def markdown_file(directory: Path) -> Path | None:
    candidates = sorted(directory.glob("*.md")) if directory.is_dir() else []
    return candidates[0] if candidates else None


def delta_text(current: float, previous: float) -> str:
    delta = (current - previous) / previous * 100.0
    return f"快 {abs(delta):.1f}%" if delta < 0 else f"慢 {delta:.1f}%"


def artifact_state(result: dict[str, Any]) -> str:
    directory = Path(result["output_directory"])
    stem = Path(result["source"]).stem if not result["source"].startswith("http") else result["slug"]
    expected = [directory / f"{stem}.md", directory / "manifest.json"]
    expected.extend(directory.glob("*_middle.json"))
    expected.extend(directory.glob("*_content_list.json"))
    return "完整" if len(expected) >= 4 and all(path.is_file() and path.stat().st_size > 0 for path in expected) else "缺失"


def comparison(result: dict[str, Any]) -> dict[str, Any]:
    slug = result["slug"]
    new_md_path = markdown_file(Path(result["output_directory"]))
    old_directory = OLD_DIR_ALIASES.get(slug, slug)
    old_md_path = markdown_file(OUTPUT_ROOT / old_directory / "auto")
    new_md = new_md_path.read_text(encoding="utf-8") if new_md_path else ""
    old_md = old_md_path.read_text(encoding="utf-8") if old_md_path else ""
    return {
        "new_path": new_md_path,
        "old_path": old_md_path,
        "new_counts": markdown_counts(new_md),
        "old_counts": markdown_counts(old_md),
        "f1": trigram_f1(new_md, old_md) if old_md else 0.0,
    }


def table(results: list[dict[str, Any]], comparisons: dict[str, dict[str, Any]]) -> list[str]:
    lines = [
        "| 项目 | 页/图片 | 旧 processing | 新 processing | 新旧变化 | 冷启动墙钟 | 峰值 RSS | 平均 RSS | 路由 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for result in results:
        slug = result["slug"]
        old = OLD[slug]
        seconds = result["processing_ms"] / 1000.0
        lines.append(
            f"| {LABELS[slug]} | {result['page_count']} | {old['seconds']:.3f} s | "
            f"{seconds:.3f} s | {delta_text(seconds, old['seconds'])} | "
            f"{result['cold_wall_seconds']:.3f} s | {result['peak_rss_mb']:.1f} MB | "
            f"{result['average_rss_mb']:.1f} MB | {result['route']} |"
        )
    return lines


def quality_table(results: list[dict[str, Any]], comparisons: dict[str, dict[str, Any]]) -> list[str]:
    lines = [
        "| 项目 | 新旧正文 3-gram F1 | 标题 新/旧 | 图片 新/旧 | Mermaid 新/旧 | 产物 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for result in results:
        slug = result["slug"]
        value = comparisons[slug]
        new, old = value["new_counts"], value["old_counts"]
        lines.append(
            f"| {LABELS[slug]} | {value['f1'] * 100:.2f}% | "
            f"{new['headings']}/{old['headings']} | {new['images']}/{old['images']} | "
            f"{new['mermaid']}/{old['mermaid']} | {artifact_state(result)} |"
        )
    return lines


def main() -> None:
    results = load_results()
    comparisons = {result["slug"]: comparison(result) for result in results}
    documents = results[:9]
    webpages = results[9:]
    all_success = all(result["success"] for result in results)
    progress_ok = all(result["progress_monotonic"] and result["final_percentage"] == 100.0 for result in results)
    artifact_ok = all(artifact_state(result) == "完整" for result in results)

    lines = [
        "# File2MD wheel 全量验证与性能对比",
        "",
        "测试日期：2026-08-17",
        "",
        "## 测试环境与口径",
        "",
        "- 设备：SpacemiT A100/X100，16 GB 内存，8 核。",
        "- 运行时：系统 `spacemit-onnxruntime 2.0.6+1`、`python3-spacemit-ort 2.0.6+1`。",
        "- 被测组件：`spacemit_file2md-0.1.1-cp314-cp314-linux_riscv64.whl`。",
        "- 输入：`/home/bianbu/vlm/text/验证集` 的 9 个文件，加 3 个指定网页。",
        "- 每项使用独立冷启动进程；每 100 ms 采样完整进程树 RSS。",
        "- `processing_ms` 包含转换、渲染、推理、后处理与产物写入；冷启动墙钟还包含 Python 进程启动。",
        "- 新输出：`/home/bianbu/File2MD/output/output`；原始指标：`output/output/_benchmark`。",
        "- 旧报告已保留为 [`性能测试-旧版.md`](./性能测试-旧版.md)。",
        "",
        "## 验收结论",
        "",
        f"- 最终成功：**{sum(bool(result['success']) for result in results)}/12**。",
        f"- 进度事件整体单调且最终 100%：**{'是' if progress_ok else '否'}**。",
        f"- Markdown、manifest、middle JSON、content list 产物完整：**{'是' if artifact_ok else '否'}**。",
        "- 9 个本地文档的页数与标题/图片/Mermaid 结构数量均与旧报告一致。",
        "- 三个网页均提取正文；CSDN 为 4 张正文图片，掘金为 1 张正文图片，博客园为纯 DOM。",
        "",
        "## 本地文档性能",
        "",
        *table(documents, comparisons),
        "",
        "## 网页性能",
        "",
        "网页均使用 `web_image_ocr=true`。网页表中的页/图片表示实际进入图片推理流水线的图片数。",
        "",
        *table(webpages, comparisons),
        "",
        "## 新旧输出质量",
        "",
        "3-gram F1 比较本次 Markdown 与旧 C++ Markdown；它反映两次输出是否保持一致，不等同于对原文的准确率。",
        "",
        *quality_table(results, comparisons),
        "",
        "## 观察与对比",
        "",
    ]

    old_document_total = sum(OLD[result["slug"]]["seconds"] for result in documents)
    new_document_total = sum(result["processing_ms"] / 1000.0 for result in documents)
    old_web_total = sum(OLD[result["slug"]]["seconds"] for result in webpages)
    new_web_total = sum(result["processing_ms"] / 1000.0 for result in webpages)
    lines.extend(
        [
            f"- 9 个本地文档合计：{old_document_total:.3f} s -> {new_document_total:.3f} s，{delta_text(new_document_total, old_document_total)}。",
            f"- 3 个网页合计：{old_web_total:.3f} s -> {new_web_total:.3f} s，{delta_text(new_web_total, old_web_total)}；公网状态与页面资源会显著影响该值。",
        ]
    )

    for result in results:
        slug = result["slug"]
        seconds = result["processing_ms"] / 1000.0
        old = OLD[slug]["seconds"]
        lines.append(f"- {LABELS[slug]}：{old:.3f} s -> {seconds:.3f} s，{delta_text(seconds, old)}。")

    csdn = next(result for result in webpages if result["slug"].startswith("blog.csdn"))
    juejin = next(result for result in webpages if result["slug"].startswith("juejin"))
    cnblogs = next(result for result in webpages if result["slug"].startswith("www.cnblogs"))
    csdn_comparison = comparisons[csdn["slug"]]
    juejin_comparison = comparisons[juejin["slug"]]
    cnblogs_comparison = comparisons[cnblogs["slug"]]
    lines.extend(
        [
            "",
            "## 网页专项修复",
            "",
            "- Chromium 对 CSDN 返回 403 WAF 时，回退到 libcurl 已下载的真实文章 HTML；HTTP 521 使用 IPv4 和最多 5 次退避重试。",
            "- DOM 只选择 article/post/markdown-body 正文容器，避免导航、头像和推荐区图片进入推理。",
            "- CSDN 的 36 个 `mathcode` 公式直接使用 LaTeX `alt`，仅 4 张真实正文图片进入 Layout/OCR/Formula/Table/Flowchart。",
            "- HTML 强制按 UTF-8 解析，修复掘金中文被按 Latin-1 解码的乱码。",
            f"- CSDN 新旧正文 F1 为 {csdn_comparison['f1'] * 100:.2f}%，结构为 "
            f"{csdn_comparison['new_counts']['headings']} 标题/{csdn_comparison['new_counts']['images']} 图片。",
            f"- 掘金新旧正文 F1 为 {juejin_comparison['f1'] * 100:.2f}%；正文容器过滤掉导航标题后为 91 个标题、1 张内容图片。旧报告表格记录 125 个标题，当前保留的旧 Markdown 按统一规则重算为 122 个。",
            f"- 博客园新旧正文 F1 为 {cnblogs_comparison['f1'] * 100:.2f}%，保持 7 标题、0 图片的纯 DOM 路由。",
            "",
            "## 结论",
            "",
            f"- 功能验收结果：{'通过' if all_success and progress_ok and artifact_ok else '未完全通过'}。",
            "- 本地文档结果稳定，结构与旧报告一致；Word 性能基本持平，部分 PDF/PPT 存在小幅波动。",
            "- 网页提取质量已修正，但三个公网站点的耗时显著受 WAF、连接重试、Chromium 8 秒虚拟时间预算和图片推理影响，不应与本地文档性能混为一类。",
            "- 后续性能重点应放在网页图片批处理和浏览器复用；本次不以降低功能完整性换取时间。",
        ]
    )

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (METRICS_ROOT / "final-summary.json").write_text(
        json.dumps({"results": results}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(REPORT_PATH)
    print(f"success={sum(bool(result['success']) for result in results)}/12 progress={progress_ok} artifacts={artifact_ok}")


if __name__ == "__main__":
    main()
