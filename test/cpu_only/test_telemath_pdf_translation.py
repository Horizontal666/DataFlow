import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataflow.core import LLMServingABC
from dataflow.operators.knowledge_cleaning import (
    MathDocumentSegmenter,
    RepeatedTextWatermarkCleaner,
    StructuredProblemTranslator,
)
from dataflow.utils.storage import FileStorage
from run_dataflow.api_pipelines.telemath_pdf_translate_pipeline import TeleMathPdfTranslatePipeline


class DummyLLMServing(LLMServingABC):
    def start_serving(self):
        return None

    def cleanup(self):
        return None

    def generate_from_input(self, user_inputs, system_prompt, json_schema=None):
        return [
            json.dumps(
                {
                    "question_en": "Translated question",
                    "answer_en": "",
                    "solution_en": "Translated solution",
                    "translation_note": "",
                },
                ensure_ascii=False,
            )
            for _ in user_inputs
        ]


def test_repeated_text_watermark_cleaner_removes_promotional_lines():
    cleaner = RepeatedTextWatermarkCleaner(repeat_ratio_threshold=0.2)
    items = [
        {"type": "text", "text": "QQ：1316624228\n第1题 求极限", "page_idx": 0},
        {"type": "text", "text": "QQ：1316624228\n第2题 求导数", "page_idx": 1},
        {"type": "text", "text": "QQ：1316624228\n第3题 求积分", "page_idx": 2},
    ]

    cleaned_items, removed_lines = cleaner._clean_items(Path("/tmp/fake_content.json"), items)

    assert "QQ：1316624228" in removed_lines
    assert all("QQ" not in item.get("text", "") for item in cleaned_items)
    assert any("第1题" in item.get("text", "") for item in cleaned_items)


def test_math_document_segmenter_splits_questions(tmp_path):
    content_path = tmp_path / "sample_cleaned_content.json"
    items = [
        {"type": "text", "text": "1. 求极限 lim_{x->0} sin x / x", "page_idx": 0},
        {"type": "text", "text": "已知函数 f(x) = x^2。", "page_idx": 0},
        {"type": "text", "text": "2. 求导数 f'(x)", "page_idx": 1},
        {"type": "equation", "text": "f'(x)=2x", "page_idx": 1},
    ]
    content_path.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")

    segmenter = MathDocumentSegmenter()
    segments, confidence = segmenter._segment_one(
        content_path=str(content_path),
        doc_id="sample_doc",
        source_pdf="/tmp/sample_questions.pdf",
        pdf_type="text_pdf",
        empty_first_10_ratio=0.0,
    )

    assert len(segments) == 2
    assert segments[0]["question_id"] == "Q0001"
    assert segments[0]["question_zh"].startswith("1. 求极限")
    assert segments[1]["question_zh"].startswith("2. 求导数")
    assert confidence >= 0.7


def test_structured_problem_translator_writes_top_level_jsonl(tmp_path):
    segments_path = tmp_path / "segments.jsonl"
    segments_path.write_text(
        json.dumps(
            {
                "doc_id": "doc1",
                "source_pdf": "/tmp/doc1.pdf",
                "pdf_type": "text_pdf",
                "question_id": "Q0001",
                "page_span": [1, 1],
                "question_zh": "第1题",
                "answer_zh": "",
                "solution_zh": "解析",
                "asset_paths": [],
                "segment_confidence": 0.9,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    manifest_path = tmp_path / "translator_manifest.jsonl"
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    manifest_path.write_text(
        json.dumps(
            {
                "segments_path": str(segments_path),
                "doc_id": "doc1",
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    storage = FileStorage(
        first_entry_file_name=str(manifest_path),
        cache_path=str(tmp_path / "cache"),
        file_name_prefix="translator_test",
        cache_type="jsonl",
    )
    translator = StructuredProblemTranslator(llm_serving=DummyLLMServing())
    translator.run(
        storage=storage.step(),
        input_segments_path_key="segments_path",
        input_doc_id_key="doc_id",
        input_output_dir_key="output_dir",
        output_translated_segments_path_key="translated_segments_path",
    )

    translated_path = output_dir / "doc1_qa_en.jsonl"
    assert translated_path.exists()
    rows = [json.loads(line) for line in translated_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows[0]["question_en"] == "Translated question"
    assert rows[0]["solution_en"] == "Translated solution"


def test_pipeline_can_autogenerate_manifest_and_compile(tmp_path, monkeypatch):
    input_dir = tmp_path / "pdfs"
    input_dir.mkdir()
    (input_dir / "960题目.pdf").write_bytes(b"%PDF-1.4\n")

    output_dir = tmp_path / "translated"
    monkeypatch.setenv("DF_API_KEY", "dummy-key")

    pipeline = TeleMathPdfTranslatePipeline(
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        serving_mode="api",
        api_url="http://127.0.0.1:9999/v1/chat/completions",
        max_workers=1,
    )

    manifest_path = Path(pipeline.manifest_path)
    assert manifest_path.exists()
    records = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert records[0]["source_pdf"].endswith("960题目.pdf")
    assert records[0]["doc_id"] == "960题目"

    pipeline.compile()
    assert "english_pdf_path" in pipeline.final_keys
