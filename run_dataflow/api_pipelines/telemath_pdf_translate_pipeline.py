import os
import json
from pathlib import Path

from dataflow.operators.knowledge_cleaning import (
    EnglishPdfRenderer,
    FileOrURLToMarkdownConverterBatch,
    MathDocumentSegmenter,
    PdfStructureProfiler,
    RepeatedTextWatermarkCleaner,
    StructuredProblemTranslator,
)
from dataflow.pipeline import PipelineABC
from dataflow.utils.storage import FileStorage


class TeleMathPdfTranslatePipeline(PipelineABC):
    def __init__(
        self,
        manifest_path: str | None = None,
        cache_path: str | None = None,
        input_dir: str | None = None,
        output_dir: str | None = None,
        mineru_backend: str = "vlm-vllm-engine",
        serving_mode: str = "auto",
        gptoss_model_path_or_name: str = "/data2/wbh/202509_InferenceModel/model/gpt-oss-120b",
        api_url: str | None = None,
        max_workers: int = 4,
    ):
        super().__init__()
        resolved_output_dir = output_dir or (
            str(Path(manifest_path).resolve().parent) if manifest_path else None
        )
        if manifest_path is None:
            if not input_dir or not resolved_output_dir:
                raise ValueError("Provide either manifest_path, or both input_dir and output_dir.")
            manifest_path = self._build_manifest_from_input_dir(input_dir, resolved_output_dir)
        if cache_path is None:
            cache_root = resolved_output_dir or str(Path(manifest_path).resolve().parent)
            cache_path = str(Path(cache_root) / "cache")

        self.manifest_path = str(Path(manifest_path))
        self.cache_path = str(Path(cache_path))
        self.input_dir = str(Path(input_dir)) if input_dir else None
        self.output_dir = str(Path(resolved_output_dir)) if resolved_output_dir else str(Path(self.manifest_path).resolve().parent)
        self.mineru_backend = mineru_backend
        self.serving_mode = serving_mode
        self.gptoss_model_path_or_name = gptoss_model_path_or_name
        self.api_url = api_url or os.environ.get("GPTOSS_API_URL")
        self.max_workers = max_workers

        self.storage = FileStorage(
            first_entry_file_name=self.manifest_path,
            cache_path=self.cache_path,
            file_name_prefix="telemath_pdf_translate",
            cache_type="jsonl",
        )

        self.profiler = PdfStructureProfiler()
        self.markdown_converter = FileOrURLToMarkdownConverterBatch(
            intermediate_dir=self.cache_path,
            mineru_backend=self.mineru_backend,
        )
        self.watermark_cleaner = RepeatedTextWatermarkCleaner()
        self.segmenter = MathDocumentSegmenter()
        self.llm_serving = self._build_llm_serving()
        self.translator = StructuredProblemTranslator(llm_serving=self.llm_serving)
        self.renderer = EnglishPdfRenderer()

    @staticmethod
    def _sanitize_doc_id(filename: str) -> str:
        stem = Path(filename).stem
        sanitized = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in stem)
        sanitized = sanitized.strip("_")
        return sanitized or "document"

    @classmethod
    def _build_manifest_from_input_dir(cls, input_dir: str, output_dir: str) -> str:
        input_root = Path(input_dir)
        if not input_root.exists():
            raise FileNotFoundError(f"Input directory does not exist: {input_root}")

        output_root = Path(output_dir)
        output_root.mkdir(parents=True, exist_ok=True)
        manifest_path = output_root / "manifest.jsonl"

        pdf_paths = sorted(path for path in input_root.rglob("*.pdf") if path.is_file())
        with open(manifest_path, "w", encoding="utf-8") as f:
            for pdf_path in pdf_paths:
                doc_id = cls._sanitize_doc_id(pdf_path.name)
                doc_output_dir = output_root / doc_id
                doc_output_dir.mkdir(parents=True, exist_ok=True)
                record = {
                    "source_pdf": str(pdf_path.resolve()),
                    "doc_id": doc_id,
                    "output_dir": str(doc_output_dir.resolve()),
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        return str(manifest_path.resolve())

    def _build_llm_serving(self):
        resolved_mode = self.serving_mode
        if resolved_mode == "auto":
            resolved_mode = "api" if self.api_url else "local"

        if resolved_mode == "api":
            if not self.api_url:
                raise ValueError("serving_mode='api' requires api_url or GPTOSS_API_URL.")
            from dataflow.serving import APILLMServing_request

            key_name = "GPTOSS_API_KEY" if os.environ.get("GPTOSS_API_KEY") else "DF_API_KEY"
            if not os.environ.get(key_name):
                os.environ[key_name] = os.environ.get("DF_API_KEY", "EMPTY")
            return APILLMServing_request(
                api_url=self.api_url,
                key_name_of_api_key=key_name,
                model_name=os.environ.get("GPTOSS_API_MODEL", "gpt-oss-120b"),
                temperature=0.0,
                max_workers=self.max_workers,
            )

        from dataflow.serving import LocalModelLLMServing_vllm

        visible_gpus = [
            gpu for gpu in os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",") if gpu.strip()
        ]
        tensor_parallel_size = int(
            os.environ.get("TELEMATH_VLLM_TP", str(max(1, len(visible_gpus))))
        )
        gpu_memory_utilization = float(
            os.environ.get("TELEMATH_VLLM_GPU_MEMORY_UTILIZATION", "0.9")
        )
        vllm_max_model_len = int(
            os.environ.get("TELEMATH_VLLM_MAX_MODEL_LEN", "4096")
        )
        return LocalModelLLMServing_vllm(
            hf_model_name_or_path=self.gptoss_model_path_or_name,
            vllm_tensor_parallel_size=max(1, tensor_parallel_size),
            vllm_gpu_memory_utilization=gpu_memory_utilization,
            vllm_temperature=0.0,
            vllm_top_p=1.0,
            vllm_max_tokens=1024,
            vllm_max_model_len=vllm_max_model_len,
        )

    def forward(self):
        self.profiler.run(
            storage=self.storage.step(),
            input_pdf_key="source_pdf",
            output_pdf_type_key="pdf_type",
            output_page_count_key="page_count",
            output_page_size_key="page_size",
            output_orientation_key="dominant_orientation",
            output_empty_ratio_key="empty_first_10_ratio",
            output_has_fonts_key="has_fonts",
        )

        self.markdown_converter.run(
            storage=self.storage.step(),
            input_key="source_pdf",
            output_key="markdown_path",
        )

        self.watermark_cleaner.run(
            storage=self.storage.step(),
            input_markdown_key="markdown_path",
            input_doc_id_key="doc_id",
            input_output_dir_key="output_dir",
            output_cleaned_content_key="cleaned_content_path",
            output_removed_watermarks_key="removed_watermarks",
        )

        self.segmenter.run(
            storage=self.storage.step(),
            input_content_path_key="cleaned_content_path",
            input_doc_id_key="doc_id",
            input_source_pdf_key="source_pdf",
            input_pdf_type_key="pdf_type",
            input_empty_ratio_key="empty_first_10_ratio",
            input_output_dir_key="output_dir",
            output_segments_path_key="segments_path",
            output_segment_count_key="segment_count",
            output_segment_confidence_key="segment_confidence",
        )

        self.translator.run(
            storage=self.storage.step(),
            input_segments_path_key="segments_path",
            input_doc_id_key="doc_id",
            input_output_dir_key="output_dir",
            output_translated_segments_path_key="translated_segments_path",
        )

        self.renderer.run(
            storage=self.storage.step(),
            input_translated_segments_path_key="translated_segments_path",
            input_doc_id_key="doc_id",
            input_output_dir_key="output_dir",
            input_orientation_key="dominant_orientation",
            output_pdf_path_key="english_pdf_path",
        )


if __name__ == "__main__":
    input_dir = os.environ.get("TELEMATH_PDF_INPUT_DIR")
    output_dir = os.environ.get("TELEMATH_PDF_OUTPUT_DIR")
    manifest_path = os.environ.get(
        "TELEMATH_PDF_MANIFEST",
        "/data2/wbh/202509_InferenceModel/data/datasets/telemath_self_generated/translated_pdfs/manifest.jsonl",
    )
    cache_path = os.environ.get(
        "TELEMATH_PDF_CACHE",
        "/data2/wbh/202509_InferenceModel/data/datasets/telemath_self_generated/translated_pdfs/cache",
    )
    pipeline = TeleMathPdfTranslatePipeline(
        manifest_path=manifest_path if Path(manifest_path).exists() else None,
        cache_path=cache_path,
        input_dir=input_dir,
        output_dir=output_dir,
    )
    pipeline.compile()
    pipeline.forward()
