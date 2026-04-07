import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from tqdm import tqdm

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage

from .file_or_url_to_markdown_converter_batch import (
    _parse_file_with_mineru,
    _parse_xml_to_md,
    download_pdf,
    is_pdf_url,
    is_url,
)


def _split_visible_devices(value: Optional[str]) -> list[str]:
    if not value:
        return []
    return [device.strip() for device in value.split(",") if device.strip()]


def _allocate_gpu_groups(
    visible_devices: Optional[str],
    replicas: Optional[int],
    num_gpus_per_replica: int,
) -> list[str]:
    devices = _split_visible_devices(visible_devices)
    if not devices:
        return []

    if num_gpus_per_replica <= 0:
        raise ValueError("num_gpus_per_replica must be >= 1")

    max_groups = len(devices) // num_gpus_per_replica
    if max_groups <= 0:
        raise ValueError(
            f"Not enough visible GPUs ({len(devices)}) for num_gpus_per_replica={num_gpus_per_replica}"
        )

    if replicas is None or replicas <= 0:
        replicas = max_groups

    replicas = min(replicas, max_groups)
    groups = []
    for idx in range(replicas):
        start = idx * num_gpus_per_replica
        end = start + num_gpus_per_replica
        groups.append(",".join(devices[start:end]))
    return groups


def _parse_binary_with_gpu(
    row_index: int,
    content: str,
    intermediate_dir: str,
    mineru_backend: str,
    mineru_source: Optional[str],
    mineru_hf_home: Optional[str],
    mineru_tools_config_json: Optional[str],
    mineru_server_url: Optional[str],
    mineru_model_path: Optional[str],
    gpu_group: Optional[str],
) -> tuple[int, str]:
    env_overrides = {}
    if gpu_group:
        env_overrides["CUDA_VISIBLE_DEVICES"] = gpu_group
    output_file = _parse_file_with_mineru(
        raw_file=content,
        output_file=intermediate_dir,
        mineru_backend=mineru_backend,
        mineru_source=mineru_source,
        mineru_hf_home=mineru_hf_home,
        mineru_tools_config_json=mineru_tools_config_json,
        mineru_server_url=mineru_server_url,
        mineru_model_path=mineru_model_path,
        env_overrides=env_overrides,
    )
    return row_index, output_file


@OPERATOR_REGISTRY.register()
class FileOrURLToMarkdownConverterFlash(OperatorABC):
    """
    Flash-style multi-GPU MinerU dispatcher.

    This operator keeps the same output contract as FileOrURLToMarkdownConverterBatch,
    but dispatches PDF/image parsing jobs across multiple GPU groups in parallel.
    """

    def __init__(
        self,
        intermediate_dir: str = "intermediate",
        mineru_backend: str = "vlm-auto-engine",
        mineru_source: Optional[str] = None,
        mineru_hf_home: Optional[str] = None,
        mineru_tools_config_json: Optional[str] = None,
        mineru_server_url: Optional[str] = None,
        mineru_model_path: Optional[str] = None,
        batch_size: int = 4,
        replicas: Optional[int] = None,
        num_gpus_per_replica: int = 1,
        engine_gpu_util_rate_to_ray_cap: float = 0.9,
        mineru_visible_devices: Optional[str] = None,
    ):
        self.logger = get_logger()
        self.intermediate_dir = intermediate_dir
        os.makedirs(self.intermediate_dir, exist_ok=True)
        self.mineru_backend = mineru_backend
        self.mineru_source = mineru_source
        self.mineru_hf_home = mineru_hf_home
        self.mineru_tools_config_json = mineru_tools_config_json
        self.mineru_server_url = mineru_server_url
        self.mineru_model_path = mineru_model_path
        self.batch_size = max(1, int(batch_size))
        self.replicas = replicas
        self.num_gpus_per_replica = max(1, int(num_gpus_per_replica))
        self.engine_gpu_util_rate_to_ray_cap = float(engine_gpu_util_rate_to_ray_cap)
        self.mineru_visible_devices = (
            mineru_visible_devices
            if mineru_visible_devices is not None
            else os.environ.get("CUDA_VISIBLE_DEVICES")
        )

    @staticmethod
    def get_desc(lang: str = "zh"):
        if lang == "zh":
            return (
                "Flash 风格 MinerU 多 GPU 并行解析算子。\n"
                "适合在本地多卡环境中并发解析多个 PDF/图片文件，"
                "输出与 FileOrURLToMarkdownConverterBatch 保持一致。"
            )
        return (
            "Flash-style multi-GPU MinerU parser.\n"
            "Dispatches PDF/image parsing jobs across multiple GPU groups while keeping "
            "the same output schema as FileOrURLToMarkdownConverterBatch."
        )

    def run(self, storage: DataFlowStorage, input_key: str = "source", output_key: str = "text_path"):
        self.logger.info("Starting flash-style MinerU content extraction...")
        dataframe = storage.read("dataframe")
        self.logger.info(f"Loaded dataframe with {len(dataframe)} entries.")

        output_file_all = [""] * len(dataframe)
        parse_tasks: list[tuple[int, str]] = []

        for row_pos, (_, row) in tqdm(
            enumerate(dataframe.iterrows()),
            total=len(dataframe),
            desc="FileOrURLToMarkdownConverterFlash collecting files",
            ncols=100,
        ):
            content = row.get(input_key, "")

            if is_url(content):
                if is_pdf_url(content):
                    pdf_save_path = os.path.join(
                        os.path.dirname(storage.first_entry_file_name),
                        f"raw/crawled/crawled_{row_pos}.pdf"
                    )
                    self.logger.info(f"Downloading PDF from {content} to {pdf_save_path}")
                    download_pdf(content, pdf_save_path)
                    content = pdf_save_path
                else:
                    output_file = os.path.join(
                        os.path.dirname(storage.first_entry_file_name),
                        f"raw/crawled/crawled_{row_pos}.md"
                    )
                    os.makedirs(os.path.dirname(output_file), exist_ok=True)
                    output_file = _parse_xml_to_md(url=content, output_file=output_file)
                    output_file_all[row_pos] = output_file
                    continue

            if not os.path.exists(content):
                self.logger.error(f"File not found: Path {content} does not exist.")
                continue

            _, ext = os.path.splitext(content)
            ext = ext.lower()
            if ext in [".pdf", ".png", ".jpg", ".jpeg", ".webp", ".gif"]:
                parse_tasks.append((row_pos, content))
            elif ext in [".html", ".xml"]:
                raw_file_name = os.path.splitext(os.path.basename(content))[0]
                raw_file_suffix_no_dot = ext.lstrip(".")
                output_file = os.path.join(
                    self.intermediate_dir,
                    f"{raw_file_name}_{raw_file_suffix_no_dot}.md"
                )
                output_file_all[row_pos] = _parse_xml_to_md(raw_file=content, output_file=output_file)
            elif ext in [".txt", ".md"]:
                output_file_all[row_pos] = content
            else:
                self.logger.error(f"Unsupported file type: {ext} for file {content}")

        if parse_tasks:
            gpu_groups = _allocate_gpu_groups(
                visible_devices=self.mineru_visible_devices,
                replicas=self.replicas,
                num_gpus_per_replica=self.num_gpus_per_replica,
            )
            if not gpu_groups:
                gpu_groups = [None]

            max_workers = min(len(parse_tasks), max(1, len(gpu_groups)))
            self.logger.info(
                "Flash MinerU dispatch enabled: "
                f"workers={max_workers}, gpu_groups={gpu_groups}, "
                f"batch_size={self.batch_size}, engine_gpu_util_rate_to_ray_cap={self.engine_gpu_util_rate_to_ray_cap}"
            )

            for start in range(0, len(parse_tasks), self.batch_size * max_workers):
                task_chunk = parse_tasks[start:start + self.batch_size * max_workers]
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = []
                    for offset, (row_index, content) in enumerate(task_chunk):
                        gpu_group = gpu_groups[(start + offset) % len(gpu_groups)]
                        futures.append(
                            executor.submit(
                                _parse_binary_with_gpu,
                                row_index,
                                content,
                                self.intermediate_dir,
                                self.mineru_backend,
                                self.mineru_source,
                                self.mineru_hf_home,
                                self.mineru_tools_config_json,
                                self.mineru_server_url,
                                self.mineru_model_path,
                                gpu_group,
                            )
                        )

                    for future in tqdm(
                        as_completed(futures),
                        total=len(futures),
                        desc="FileOrURLToMarkdownConverterFlash parsing files",
                        ncols=100,
                    ):
                        row_index, output_file = future.result()
                        output_file_all[row_index] = output_file

        dataframe[output_key] = output_file_all
        output_file_path = storage.write(dataframe)
        self.logger.info(f"Final extraction results saved to: {output_file_path}")
        return output_file_path
