from __future__ import annotations

import html
import json
import os
import re
import subprocess
from collections import defaultdict, OrderedDict
from itertools import zip_longest
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from dataflow import get_logger
from dataflow.core import LLMServingABC, OperatorABC
from dataflow.prompts.telemath_translation import StructuredMathTranslationPrompt
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage


PHONE_REGEX = re.compile(r"(?<!\d)(?:\+?86[-\s]?)?1[3-9]\d{9}(?!\d)")
WATERMARK_PATTERNS = [
    r"QQ[:：]?\s*\d+",
    r"微信",
    r"公众号",
    r"抖音",
    r"小红书",
    r"复试咨询",
    r"内部资料",
    r"仅供",
    r"版权所有",
    r"copyright",
    r"watermark",
    r"confidential",
    r"白哥",
    r"水木",
]
WATERMARK_REGEX = re.compile("|".join(f"(?:{p})" for p in WATERMARK_PATTERNS), re.IGNORECASE)
QUESTION_PATTERNS = [
    re.compile(r"^\s*(第\s*[一二三四五六七八九十百零\d]+\s*题)"),
    re.compile(r"^\s*[(（]?(\d{1,3})[)）][\.、]?\s+"),
    re.compile(r"^\s*(\d{1,3}(?:\.\d{1,3}){1,2})\s+"),
    re.compile(r"^\s*(\d{1,3})[\.、）)]\s+"),
    re.compile(r"^\s*([IVXLCDM]{1,8})[\.、)]\s+", re.IGNORECASE),
]
QUESTION_HINTS = ("题", "problem", "exercise", "习题")
SOLUTION_HINTS = ("答案", "解析", "解答", "solution", "solutions")
QUESTION_SECTION_HINTS = ("题目", "试题", "problems", "exercise", "习题")


def _ensure_parent(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _write_json(path: str | Path, data: Any):
    p = _ensure_parent(path)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return str(p)


def _write_jsonl(path: str | Path, rows: list[dict[str, Any]]):
    p = _ensure_parent(path)
    with open(p, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return str(p)


def _read_json(path: str | Path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _run_command(cmd: list[str]) -> str:
    result = subprocess.run(cmd, capture_output=True, text=True, errors="ignore")
    if result.returncode != 0 and result.stdout == "":
        return ""
    return result.stdout


def _sanitize_doc_id(text: str) -> str:
    sanitized = re.sub(r"[^\w\-]+", "_", text, flags=re.UNICODE).strip("_")
    return sanitized or "document"


def _normalize_line(line: str) -> str:
    line = line.replace("\u3000", " ")
    line = re.sub(r"\s+", " ", line).strip()
    line = re.sub(r"第\s*\d+\s*页", "", line)
    return line.strip(" -|·.")


def _extract_lines_from_item(item: dict[str, Any]) -> list[str]:
    item_type = item.get("type")
    if item_type == "list":
        return [str(x).strip() for x in item.get("list_items", []) if str(x).strip()]
    if "text" in item and isinstance(item.get("text"), str):
        return [line.strip() for line in item["text"].splitlines() if line.strip()]
    return []


def _item_page(item: dict[str, Any]) -> int:
    try:
        return int(item.get("page_idx", 0))
    except Exception:
        return 0


def _is_watermark_line(line: str) -> bool:
    normalized = _normalize_line(line)
    if not normalized:
        return False
    if PHONE_REGEX.search(normalized):
        return True
    return WATERMARK_REGEX.search(normalized) is not None


def _derive_content_list_path(markdown_path: str) -> Path:
    md = Path(markdown_path)
    candidates = [
        md.with_name(f"{md.stem}_content_list.json"),
        md.with_name(f"{md.stem}_content_list_v2.json"),
        md.with_name(f"{md.stem}_content_list_converted.json"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]

def _build_fallback_content(markdown_path: str) -> list[dict[str, Any]]:
    text = Path(markdown_path).read_text(encoding="utf-8", errors="ignore")
    chunks = [chunk.strip() for chunk in re.split(r"\n{2,}", text) if chunk.strip()]
    return [
        {
            "type": "text",
            "text": chunk,
            "page_idx": 0,
        }
        for chunk in chunks
    ]


def _resolve_asset_path(content_path: Path, img_path: str) -> str:
    if not img_path:
        return ""
    candidate = (content_path.parent / img_path).resolve()
    if candidate.exists():
        return str(candidate)
    return str((content_path.parent / "images" / Path(img_path).name).resolve())


def _flatten_content_items(content_path: Path, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for item in items:
        page_idx = _item_page(item)
        item_type = item.get("type", "")
        if item_type == "list":
            for text in item.get("list_items", []):
                text = str(text).strip()
                if text:
                    blocks.append({"type": "text", "text": text, "page_idx": page_idx})
        elif item_type in {"text", "header", "title"}:
            text = str(item.get("text", "")).strip()
            if text:
                blocks.append({"type": "text", "text": text, "page_idx": page_idx})
        elif item_type == "equation":
            text = str(item.get("text", "")).strip()
            if text:
                blocks.append({"type": "equation", "text": text, "page_idx": page_idx})
        elif item_type == "image":
            blocks.append(
                {
                    "type": "image",
                    "asset_path": _resolve_asset_path(content_path, str(item.get("img_path", ""))),
                    "page_idx": page_idx,
                }
            )
    return blocks


def _extract_question_ref(text: str) -> str | None:
    for pattern in QUESTION_PATTERNS:
        match = pattern.match(text)
        if match:
            return _normalize_line(match.group(1))
    if any(hint in text.lower() for hint in QUESTION_HINTS) and re.match(r"^\s*\d+", text):
        token = re.split(r"\s+", text.strip(), maxsplit=1)[0]
        return _normalize_line(token)
    return None


def _section_from_text(text: str, current: str, filename: str) -> str:
    lowered = text.lower()
    if any(hint.lower() in lowered for hint in SOLUTION_HINTS):
        return "solution"
    if any(hint.lower() in lowered for hint in QUESTION_SECTION_HINTS):
        return "question"
    if any(hint.lower() in filename.lower() for hint in SOLUTION_HINTS):
        return "solution"
    return current


def _strip_model_wrappers(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("<think>"):
        cleaned = re.sub(r"^<think>.*?</think>\s*", "", cleaned, flags=re.DOTALL)
    if cleaned.startswith("<answer>") and cleaned.endswith("</answer>"):
        cleaned = cleaned[len("<answer>"):-len("</answer>")].strip()
    cleaned = cleaned.strip("`")
    return cleaned.strip()


def _paragraphs_from_text(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"\n{2,}", text) if part.strip()]


@OPERATOR_REGISTRY.register()
class PdfStructureProfiler(OperatorABC):
    def __init__(self, probe_pages: int = 10, non_empty_chars_threshold: int = 20):
        self.logger = get_logger()
        self.probe_pages = probe_pages
        self.non_empty_chars_threshold = non_empty_chars_threshold

    @staticmethod
    def get_desc(lang: str = "zh"):
        if lang == "zh":
            return "分析 PDF 的文本层、图片层和页面信息，输出 text_pdf/scan_pdf 等结构化标签。"
        return "Profile PDF text/image structure and classify documents as text_pdf or scan_pdf."

    def _profile_one_pdf(self, pdf_path: str) -> dict[str, Any]:
        info_text = _run_command(["pdfinfo", pdf_path])
        fonts_text = _run_command(["pdffonts", pdf_path])
        images_text = _run_command(["pdfimages", "-list", pdf_path])
        preview_text = _run_command(["pdftotext", "-f", "1", "-l", str(self.probe_pages), pdf_path, "-"])

        page_count = 0
        width = 0.0
        height = 0.0
        pages_match = re.search(r"Pages:\s+(\d+)", info_text)
        if pages_match:
            page_count = int(pages_match.group(1))
        size_match = re.search(r"Page size:\s+([\d.]+)\s+x\s+([\d.]+)\s+pts", info_text)
        if size_match:
            width = float(size_match.group(1))
            height = float(size_match.group(2))

        font_lines = []
        for line in fonts_text.splitlines():
            striped = line.strip()
            if not striped or striped.startswith("name ") or striped.startswith("---"):
                continue
            font_lines.append(line)
        has_fonts = len(font_lines) > 0

        image_lines = []
        for line in images_text.splitlines():
            striped = line.strip()
            if not striped or striped.startswith("page ") or striped.startswith("---"):
                continue
            image_lines.append(line)

        pages = [page for page in preview_text.split("\f") if page is not None]
        if pages and pages[-1].strip() == "":
            pages = pages[:-1]
        if not pages:
            pages = [preview_text]

        non_empty_pages = 0
        for page in pages[: self.probe_pages]:
            if len(re.sub(r"\s+", "", page)) >= self.non_empty_chars_threshold:
                non_empty_pages += 1
        probed_pages = max(1, min(self.probe_pages, len(pages)))
        empty_ratio = 1.0 - (non_empty_pages / probed_pages)
        total_preview_chars = len(re.sub(r"\s+", "", preview_text))

        if has_fonts and total_preview_chars >= self.non_empty_chars_threshold:
            pdf_type = "text_pdf"
        else:
            pdf_type = "scan_pdf"

        if has_fonts is False and image_lines:
            pdf_type = "scan_pdf"

        orientation = "landscape" if width > height else "portrait"
        return {
            "pdf_type": pdf_type,
            "page_count": page_count,
            "page_size": [width, height],
            "dominant_orientation": orientation,
            "empty_first_10_ratio": round(empty_ratio, 4),
            "has_fonts": has_fonts,
            "image_object_count": len(image_lines),
            "preview_char_count": total_preview_chars,
        }

    def run(
        self,
        storage: DataFlowStorage,
        input_pdf_key: str = "source_pdf",
        output_pdf_type_key: str = "pdf_type",
        output_page_count_key: str = "page_count",
        output_page_size_key: str = "page_size",
        output_orientation_key: str = "dominant_orientation",
        output_empty_ratio_key: str = "empty_first_10_ratio",
        output_has_fonts_key: str = "has_fonts",
    ):
        dataframe = storage.read("dataframe")
        pdf_types = []
        page_counts = []
        page_sizes = []
        orientations = []
        empty_ratios = []
        has_fonts_list = []

        for _, row in tqdm(dataframe.iterrows(), total=len(dataframe), desc="PdfStructureProfiler"):
            profile = self._profile_one_pdf(str(row[input_pdf_key]))
            pdf_types.append(profile["pdf_type"])
            page_counts.append(profile["page_count"])
            page_sizes.append(profile["page_size"])
            orientations.append(profile["dominant_orientation"])
            empty_ratios.append(profile["empty_first_10_ratio"])
            has_fonts_list.append(profile["has_fonts"])

        dataframe[output_pdf_type_key] = pdf_types
        dataframe[output_page_count_key] = page_counts
        dataframe[output_page_size_key] = page_sizes
        dataframe[output_orientation_key] = orientations
        dataframe[output_empty_ratio_key] = empty_ratios
        dataframe[output_has_fonts_key] = has_fonts_list
        storage.write(dataframe)
        return [
            output_pdf_type_key,
            output_page_count_key,
            output_page_size_key,
            output_orientation_key,
            output_empty_ratio_key,
            output_has_fonts_key,
        ]


@OPERATOR_REGISTRY.register()
class RepeatedTextWatermarkCleaner(OperatorABC):
    def __init__(self, repeat_ratio_threshold: float = 0.2):
        self.logger = get_logger()
        self.repeat_ratio_threshold = repeat_ratio_threshold

    @staticmethod
    def get_desc(lang: str = "zh"):
        if lang == "zh":
            return "清理 MinerU 结构化结果中的重复文字水印、页眉页脚和宣传文本。"
        return "Remove repeated textual watermarks, headers, and promotional lines from MinerU content."

    def _clean_items(self, content_path: Path, items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
        page_set: set[int] = set()
        line_to_pages: dict[str, set[int]] = defaultdict(set)
        original_map: dict[str, str] = {}

        for item in items:
            page_idx = _item_page(item)
            page_set.add(page_idx)
            for raw_line in _extract_lines_from_item(item):
                normalized = _normalize_line(raw_line)
                if not normalized:
                    continue
                line_to_pages[normalized].add(page_idx)
                original_map.setdefault(normalized, raw_line.strip())

        total_pages = max(1, len(page_set))
        repeated_watermarks: set[str] = set()
        for normalized, pages in line_to_pages.items():
            if (len(pages) / total_pages) >= self.repeat_ratio_threshold and _is_watermark_line(normalized):
                repeated_watermarks.add(normalized)

        removed_lines: list[str] = sorted(original_map[key] for key in repeated_watermarks)
        cleaned_items: list[dict[str, Any]] = []
        for item in items:
            item_type = item.get("type")
            if item_type == "page_number":
                continue
            new_item = dict(item)
            if item_type == "list":
                filtered_items = []
                for raw_line in item.get("list_items", []):
                    normalized = _normalize_line(str(raw_line))
                    if normalized and normalized in repeated_watermarks:
                        continue
                    if _is_watermark_line(str(raw_line)) and item_type == "header":
                        continue
                    if str(raw_line).strip():
                        filtered_items.append(raw_line)
                if not filtered_items:
                    continue
                new_item["list_items"] = filtered_items
            elif "text" in item and isinstance(item.get("text"), str):
                kept_lines = []
                for raw_line in item["text"].splitlines():
                    normalized = _normalize_line(raw_line)
                    if normalized and normalized in repeated_watermarks:
                        continue
                    if _is_watermark_line(raw_line) and item_type == "header":
                        continue
                    if raw_line.strip():
                        kept_lines.append(raw_line)
                if not kept_lines:
                    continue
                new_item["text"] = "\n".join(kept_lines)
            cleaned_items.append(new_item)
        return cleaned_items, removed_lines

    def run(
        self,
        storage: DataFlowStorage,
        input_markdown_key: str = "markdown_path",
        input_doc_id_key: str = "doc_id",
        input_output_dir_key: str = "output_dir",
        output_cleaned_content_key: str = "cleaned_content_path",
        output_removed_watermarks_key: str = "removed_watermarks",
    ):
        dataframe = storage.read("dataframe")
        cleaned_paths = []
        removed_summaries = []

        for _, row in tqdm(dataframe.iterrows(), total=len(dataframe), desc="RepeatedTextWatermarkCleaner"):
            markdown_path = str(row[input_markdown_key])
            doc_id = _sanitize_doc_id(str(row[input_doc_id_key]))
            output_dir = Path(str(row[input_output_dir_key]))
            content_path = _derive_content_list_path(markdown_path)
            items = _read_json(content_path, default=None)
            if items is None:
                items = _build_fallback_content(markdown_path)
            cleaned_items, removed_lines = self._clean_items(content_path, items)
            cleaned_path = output_dir / "structured" / f"{doc_id}_cleaned_content.json"
            cleaned_paths.append(_write_json(cleaned_path, cleaned_items))
            removed_summaries.append(removed_lines)

        dataframe[output_cleaned_content_key] = cleaned_paths
        dataframe[output_removed_watermarks_key] = removed_summaries
        storage.write(dataframe)
        return [output_cleaned_content_key, output_removed_watermarks_key]


@OPERATOR_REGISTRY.register()
class MathDocumentSegmenter(OperatorABC):
    def __init__(self, fallback_page_window: int = 1, fallback_min_chars: int = 40):
        self.logger = get_logger()
        self.fallback_page_window = fallback_page_window
        self.fallback_min_chars = fallback_min_chars

    @staticmethod
    def get_desc(lang: str = "zh"):
        if lang == "zh":
            return "将清洗后的 PDF 结构化内容按题号切分为逐题记录，并在低置信度扫描件上回退到按页切分。"
        return "Segment cleaned PDF content into per-question records with scan-PDF fallback to page-based grouping."

    def _append_text(self, segment: dict[str, Any], section: str, text: str):
        key = "question_zh" if section == "question" else "solution_zh"
        existing = segment.get(key, "")
        segment[key] = f"{existing}\n\n{text}".strip() if existing else text.strip()

    def _append_asset(self, segment: dict[str, Any], asset_path: str):
        if asset_path and asset_path not in segment["asset_paths"]:
            segment["asset_paths"].append(asset_path)

    def _build_fallback_segments(
        self,
        flattened_blocks: list[dict[str, Any]],
        doc_default_section: str,
    ) -> list[dict[str, Any]]:
        page_map: "OrderedDict[int, dict[str, Any]]" = OrderedDict()
        for block in flattened_blocks:
            page_idx = int(block.get("page_idx", 0))
            page_map.setdefault(page_idx, {"texts": [], "assets": []})
            if block["type"] == "image":
                if block["asset_path"]:
                    page_map[page_idx]["assets"].append(block["asset_path"])
            else:
                page_map[page_idx]["texts"].append(block["text"])

        page_indices = list(page_map.keys())
        fallback_segments = []
        i = 0
        while i < len(page_indices):
            start_page = page_indices[i]
            pages = [start_page]
            merged_text = "\n\n".join(page_map[start_page]["texts"]).strip()
            merged_assets = list(dict.fromkeys(page_map[start_page]["assets"]))
            if len(re.sub(r"\s+", "", merged_text)) < self.fallback_min_chars and i + 1 < len(page_indices):
                next_page = page_indices[i + 1]
                pages.append(next_page)
                next_text = "\n\n".join(page_map[next_page]["texts"]).strip()
                if next_text:
                    merged_text = "\n\n".join(part for part in [merged_text, next_text] if part)
                merged_assets.extend(page_map[next_page]["assets"])
                i += 1
            if merged_text:
                fallback_segments.append(
                    {
                        "source_ref": f"page_{pages[0] + 1}",
                        "page_span": [pages[0] + 1, pages[-1] + 1],
                        "question_zh": merged_text if doc_default_section == "question" else "",
                        "answer_zh": "",
                        "solution_zh": merged_text if doc_default_section == "solution" else "",
                        "asset_paths": list(dict.fromkeys(merged_assets)),
                        "segment_confidence": 0.35,
                    }
                )
            i += 1
        return fallback_segments

    def _merge_segments(
        self,
        raw_segments: list[dict[str, Any]],
        doc_id: str,
        source_pdf: str,
        pdf_type: str,
    ) -> list[dict[str, Any]]:
        merged_by_ref: OrderedDict[str, dict[str, Any]] = OrderedDict()
        unmatched_segments: list[dict[str, Any]] = []

        for segment in raw_segments:
            source_ref = segment.get("source_ref") or ""
            if source_ref:
                bucket = merged_by_ref.setdefault(
                    source_ref,
                    {
                        "doc_id": doc_id,
                        "source_pdf": source_pdf,
                        "pdf_type": pdf_type,
                        "source_ref": source_ref,
                        "page_span": segment["page_span"][:],
                        "question_zh": "",
                        "answer_zh": "",
                        "solution_zh": "",
                        "asset_paths": [],
                        "segment_confidence": segment.get("segment_confidence", 0.5),
                    },
                )
                bucket["page_span"][0] = min(bucket["page_span"][0], segment["page_span"][0])
                bucket["page_span"][1] = max(bucket["page_span"][1], segment["page_span"][1])
                bucket["segment_confidence"] = max(bucket["segment_confidence"], segment.get("segment_confidence", 0.5))
                for key in ("question_zh", "answer_zh", "solution_zh"):
                    if segment.get(key):
                        if bucket[key]:
                            bucket[key] = f"{bucket[key]}\n\n{segment[key]}".strip()
                        else:
                            bucket[key] = segment[key]
                for asset_path in segment.get("asset_paths", []):
                    if asset_path and asset_path not in bucket["asset_paths"]:
                        bucket["asset_paths"].append(asset_path)
            else:
                unmatched_segments.append(segment)

        merged_segments = list(merged_by_ref.values())
        for segment in unmatched_segments:
            merged_segments.append(
                {
                    "doc_id": doc_id,
                    "source_pdf": source_pdf,
                    "pdf_type": pdf_type,
                    "source_ref": "",
                    "page_span": segment["page_span"],
                    "question_zh": segment.get("question_zh", ""),
                    "answer_zh": segment.get("answer_zh", ""),
                    "solution_zh": segment.get("solution_zh", ""),
                    "asset_paths": segment.get("asset_paths", []),
                    "segment_confidence": segment.get("segment_confidence", 0.4),
                }
            )

        final_segments = []
        for idx, segment in enumerate(merged_segments, start=1):
            segment["question_id"] = f"Q{idx:04d}"
            final_segments.append(segment)
        return final_segments

    def _segment_one(
        self,
        content_path: str,
        doc_id: str,
        source_pdf: str,
        pdf_type: str,
        empty_first_10_ratio: float,
    ) -> tuple[list[dict[str, Any]], float]:
        content_file = Path(content_path)
        items = _read_json(content_file, default=[])
        flattened_blocks = _flatten_content_items(content_file, items)
        filename = Path(source_pdf).name
        doc_default_section = "solution" if any(hint.lower() in filename.lower() for hint in SOLUTION_HINTS) else "question"

        raw_segments: list[dict[str, Any]] = []
        current_section = doc_default_section
        current_segment: dict[str, Any] | None = None
        found_question_markers = 0

        for block in flattened_blocks:
            if block["type"] == "text":
                current_section = _section_from_text(block["text"], current_section, filename)
                question_ref = _extract_question_ref(block["text"])
                if question_ref:
                    found_question_markers += 1
                    if current_segment is not None:
                        raw_segments.append(current_segment)
                    current_segment = {
                        "source_ref": question_ref,
                        "page_span": [block["page_idx"] + 1, block["page_idx"] + 1],
                        "question_zh": "",
                        "answer_zh": "",
                        "solution_zh": "",
                        "asset_paths": [],
                        "segment_confidence": 0.9,
                    }
                    self._append_text(current_segment, current_section, block["text"])
                    continue
                if current_segment is not None:
                    current_segment["page_span"][1] = max(current_segment["page_span"][1], block["page_idx"] + 1)
                    self._append_text(current_segment, current_section, block["text"])
            elif block["type"] == "equation" and current_segment is not None:
                current_segment["page_span"][1] = max(current_segment["page_span"][1], block["page_idx"] + 1)
                self._append_text(current_segment, current_section, block["text"])
            elif block["type"] == "image" and current_segment is not None:
                current_segment["page_span"][1] = max(current_segment["page_span"][1], block["page_idx"] + 1)
                self._append_asset(current_segment, block["asset_path"])

        if current_segment is not None:
            raw_segments.append(current_segment)

        use_fallback = pdf_type == "scan_pdf" and (
            empty_first_10_ratio > 0.5 or found_question_markers == 0
        )
        if use_fallback or not raw_segments:
            raw_segments = self._build_fallback_segments(flattened_blocks, doc_default_section)
            confidence = 0.35 if raw_segments else 0.0
        else:
            confidence = min(1.0, 0.6 + 0.05 * found_question_markers)

        return self._merge_segments(raw_segments, doc_id, source_pdf, pdf_type), confidence

    def run(
        self,
        storage: DataFlowStorage,
        input_content_path_key: str = "cleaned_content_path",
        input_doc_id_key: str = "doc_id",
        input_source_pdf_key: str = "source_pdf",
        input_pdf_type_key: str = "pdf_type",
        input_empty_ratio_key: str = "empty_first_10_ratio",
        input_output_dir_key: str = "output_dir",
        output_segments_path_key: str = "segments_path",
        output_segment_count_key: str = "segment_count",
        output_segment_confidence_key: str = "segment_confidence",
    ):
        dataframe = storage.read("dataframe")
        segment_paths = []
        segment_counts = []
        confidences = []

        for _, row in tqdm(dataframe.iterrows(), total=len(dataframe), desc="MathDocumentSegmenter"):
            doc_id = _sanitize_doc_id(str(row[input_doc_id_key]))
            source_pdf = str(row[input_source_pdf_key])
            pdf_type = str(row[input_pdf_type_key])
            empty_ratio = float(row.get(input_empty_ratio_key, 1.0) or 1.0)
            output_dir = Path(str(row[input_output_dir_key]))
            segments, confidence = self._segment_one(
                content_path=str(row[input_content_path_key]),
                doc_id=doc_id,
                source_pdf=source_pdf,
                pdf_type=pdf_type,
                empty_first_10_ratio=empty_ratio,
            )
            segments_path = output_dir / "structured" / f"{doc_id}_segments.jsonl"
            segment_paths.append(_write_jsonl(segments_path, segments))
            segment_counts.append(len(segments))
            confidences.append(round(confidence, 4))

        dataframe[output_segments_path_key] = segment_paths
        dataframe[output_segment_count_key] = segment_counts
        dataframe[output_segment_confidence_key] = confidences
        storage.write(dataframe)
        return [output_segments_path_key, output_segment_count_key, output_segment_confidence_key]


@OPERATOR_REGISTRY.register()
class StructuredProblemTranslator(OperatorABC):
    def __init__(
        self,
        llm_serving: LLMServingABC,
        prompt_template: StructuredMathTranslationPrompt | None = None,
    ):
        self.logger = get_logger()
        self.llm_serving = llm_serving
        self.prompt_template = prompt_template or StructuredMathTranslationPrompt()
        self.system_prompt = self.prompt_template.build_prompt()
        self.json_schema = {
            "type": "object",
            "properties": {
                "question_en": {"type": "string"},
                "answer_en": {"type": "string"},
                "solution_en": {"type": "string"},
                "translation_note": {"type": "string"},
            },
            "required": ["question_en", "answer_en", "solution_en", "translation_note"],
            "additionalProperties": False,
        }

    @staticmethod
    def get_desc(lang: str = "zh"):
        if lang == "zh":
            return "逐题调用 LLM，把 question_zh/answer_zh/solution_zh 翻译为结构化英文字段。"
        return "Translate per-question Chinese fields into structured English fields with JSON schema output."

    def _build_user_input(self, segment: dict[str, Any]) -> str:
        payload = {
            "question_id": segment.get("question_id", ""),
            "question_zh": segment.get("question_zh", ""),
            "answer_zh": segment.get("answer_zh", ""),
            "solution_zh": segment.get("solution_zh", ""),
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def _parse_response(self, response_text: str) -> dict[str, str]:
        cleaned = _strip_model_wrappers(response_text)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            self.logger.warning("Failed to parse model JSON output, falling back to empty translation.")
            parsed = {}
        return {
            "question_en": str(parsed.get("question_en", "")),
            "answer_en": str(parsed.get("answer_en", "")),
            "solution_en": str(parsed.get("solution_en", "")),
            "translation_note": str(parsed.get("translation_note", "")),
        }

    def run(
        self,
        storage: DataFlowStorage,
        input_segments_path_key: str = "segments_path",
        input_doc_id_key: str = "doc_id",
        input_output_dir_key: str = "output_dir",
        output_translated_segments_path_key: str = "translated_segments_path",
    ):
        dataframe = storage.read("dataframe")
        translated_paths = []

        for _, row in tqdm(dataframe.iterrows(), total=len(dataframe), desc="StructuredProblemTranslator"):
            doc_id = _sanitize_doc_id(str(row[input_doc_id_key]))
            output_dir = Path(str(row[input_output_dir_key]))
            segments = _read_jsonl(str(row[input_segments_path_key]))
            if not segments:
                translated_path = output_dir / f"{doc_id}_qa_en.jsonl"
                translated_paths.append(_write_jsonl(translated_path, []))
                continue

            user_inputs = [self._build_user_input(segment) for segment in segments]
            responses = self.llm_serving.generate_from_input(
                user_inputs=user_inputs,
                system_prompt=self.system_prompt,
                json_schema=self.json_schema,
            )

            translated_segments = []
            for segment, response in zip_longest(segments, responses, fillvalue=None):
                if segment is None:
                    continue
                translated = self._parse_response(response or "")
                merged = dict(segment)
                merged.update(translated)
                translated_segments.append(merged)

            translated_path = output_dir / f"{doc_id}_qa_en.jsonl"
            translated_paths.append(_write_jsonl(translated_path, translated_segments))

        dataframe[output_translated_segments_path_key] = translated_paths
        storage.write(dataframe)
        return [output_translated_segments_path_key]


@OPERATOR_REGISTRY.register()
class EnglishPdfRenderer(OperatorABC):
    def __init__(self):
        self.logger = get_logger()

    @staticmethod
    def get_desc(lang: str = "zh"):
        if lang == "zh":
            return "把逐题英文结构化结果重排为英文 PDF，不复用原页背景。"
        return "Render translated per-question records into regenerated English PDF files without source-page backgrounds."

    def _safe_paragraph(self, text: str) -> str:
        escaped = html.escape(text).replace("\n", "<br/>")
        return escaped

    def _build_story(self, records: list[dict[str, Any]], orientation: str):
        try:
            from reportlab.lib.pagesizes import A4, landscape
            from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
            from reportlab.lib.units import mm
            from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer
        except ImportError as exc:
            raise ImportError(
                "reportlab is required for EnglishPdfRenderer. Install the DataFlow mineru extras or reportlab directly."
            ) from exc

        page_size = landscape(A4) if orientation == "landscape" else A4
        styles = getSampleStyleSheet()
        body_style = ParagraphStyle(
            "TeleMathBody",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            wordWrap="CJK",
            spaceAfter=6,
        )
        heading_style = ParagraphStyle(
            "TeleMathHeading",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=18,
            spaceBefore=10,
            spaceAfter=8,
        )
        subheading_style = ParagraphStyle(
            "TeleMathSubheading",
            parent=styles["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            spaceBefore=8,
            spaceAfter=4,
        )

        def add_text_block(story: list[Any], title: str, text: str):
            if not text.strip():
                return
            story.append(Paragraph(self._safe_paragraph(title), subheading_style))
            for para in _paragraphs_from_text(text):
                story.append(Paragraph(self._safe_paragraph(para), body_style))
            story.append(Spacer(1, 4))

        story = []
        max_image_width = (page_size[0] - 40 * mm)
        for index, record in enumerate(records):
            story.append(Paragraph(self._safe_paragraph(f"{record.get('question_id', f'Q{index + 1:04d}')}"), heading_style))
            add_text_block(story, "Question", str(record.get("question_en", "")))
            add_text_block(story, "Answer", str(record.get("answer_en", "")))
            add_text_block(story, "Solution", str(record.get("solution_en", "")))

            note = str(record.get("translation_note", "")).strip()
            if note:
                add_text_block(story, "Translation Note", note)

            for asset_path in record.get("asset_paths", []) or []:
                asset_file = Path(asset_path)
                if not asset_file.exists():
                    continue
                try:
                    image = Image(str(asset_file))
                    if image.drawWidth > max_image_width:
                        ratio = max_image_width / image.drawWidth
                        image.drawWidth *= ratio
                        image.drawHeight *= ratio
                    story.append(image)
                    story.append(Spacer(1, 6))
                except Exception:
                    self.logger.warning(f"Failed to render asset image: {asset_file}")

            if index != len(records) - 1:
                story.append(PageBreak())

        return page_size, story, SimpleDocTemplate

    def run(
        self,
        storage: DataFlowStorage,
        input_translated_segments_path_key: str = "translated_segments_path",
        input_doc_id_key: str = "doc_id",
        input_output_dir_key: str = "output_dir",
        input_orientation_key: str = "dominant_orientation",
        output_pdf_path_key: str = "english_pdf_path",
    ):
        dataframe = storage.read("dataframe")
        pdf_paths = []

        for _, row in tqdm(dataframe.iterrows(), total=len(dataframe), desc="EnglishPdfRenderer"):
            doc_id = _sanitize_doc_id(str(row[input_doc_id_key]))
            output_dir = Path(str(row[input_output_dir_key]))
            records = _read_jsonl(str(row[input_translated_segments_path_key]))
            output_pdf = output_dir / f"{doc_id}_en.pdf"

            page_size, story, doc_cls = self._build_story(records, str(row.get(input_orientation_key, "portrait")))
            _ensure_parent(output_pdf)
            doc = doc_cls(
                str(output_pdf),
                pagesize=page_size,
                leftMargin=18,
                rightMargin=18,
                topMargin=18,
                bottomMargin=18,
            )
            doc.build(story)
            pdf_paths.append(str(output_pdf))

        dataframe[output_pdf_path_key] = pdf_paths
        storage.write(dataframe)
        return [output_pdf_path_key]
