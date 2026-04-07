import json
import os
from pathlib import Path

from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow import get_logger
from dataflow.utils.storage import DataFlowStorage
from dataflow.core import OperatorABC
from dataflow.core import LLMServingABC

from dataflow.prompts.reasoning.math import MathAnswerGeneratorPrompt
from dataflow.prompts.reasoning.general import GeneralAnswerGeneratorPrompt
from dataflow.prompts.reasoning.diy import DiyAnswerGeneratorPrompt
from dataflow.core.prompt import prompt_restrict, DIYPromptABC

import pandas as pd
from typing import Optional, Union

@prompt_restrict(
    MathAnswerGeneratorPrompt,
    GeneralAnswerGeneratorPrompt,
    DiyAnswerGeneratorPrompt
)
@OPERATOR_REGISTRY.register()
class ReasoningAnswerGenerator(OperatorABC):
    '''
    Answer Generator is a class that generates answers for given questions.
    '''
    def __init__(self,
                llm_serving: LLMServingABC,
                prompt_template: Union[MathAnswerGeneratorPrompt, GeneralAnswerGeneratorPrompt, DiyAnswerGeneratorPrompt, DIYPromptABC] = MathAnswerGeneratorPrompt,
                batch_size: Optional[int] = None,
                enable_chunk_checkpoint: bool = False,
                ):
        
        self.logger = get_logger()
        
        if prompt_template is None:
            prompt_template = MathAnswerGeneratorPrompt()
        self.prompts = prompt_template
        self.llm_serving = llm_serving
        self.batch_size = batch_size if batch_size and batch_size > 0 else None
        self.enable_chunk_checkpoint = enable_chunk_checkpoint
        
    @staticmethod
    def get_desc(lang: str = "zh"):
        if lang == "zh":
            return (
                "该算子用于为给定问题生成答案，调用大语言模型进行推理。\n"
                "输入参数：\n"
                "- llm_serving：LLM服务实例，用于生成答案\n"
                "- prompt_template：提示模板对象，用于构建生成提示词\n"
                "输出参数：\n"
                "- output_key：生成的答案字段，默认'generated_cot'"
            )
        elif lang == "en":
            return (
                "This operator generates answers for given questions using LLMs for reasoning. \n"
                "Input Parameters:\n"
                "- llm_serving: LLM serving instance for answer generation\n"
                "- prompt_template: Prompt template object for constructing generation prompts\n"
                "Output Parameters:\n"
                "- output_key: Generated answer field, default 'generated_cot'"
            )
        else:
            return "AnswerGenerator produces answers for questions using large language models."

    def _validate_dataframe(self, dataframe: pd.DataFrame):
        required_keys = [self.input_key]
        forbidden_keys = [self.output_key]

        missing = [k for k in required_keys if k not in dataframe.columns]
        conflict = [k for k in forbidden_keys if k in dataframe.columns]

        if missing:
            raise ValueError(f"Missing required column(s): {missing}")
        if conflict:
            raise ValueError(f"The following column(s) already exist and would be overwritten: {conflict}")

    def _reformat_prompt(self, dataframe):
        """
        Reformat the prompts in the dataframe to generate questions.
        """
        questions = dataframe[self.input_key].tolist()
        inputs = [self.prompts.build_prompt(question) for question in questions]

        return inputs

    def _infer_output_file(self, storage: DataFlowStorage) -> Optional[str]:
        if hasattr(storage, "_get_cache_file_path"):
            return storage._get_cache_file_path(storage.operator_step + 1)
        cache_path = getattr(storage, "cache_path", None)
        file_name_prefix = getattr(storage, "file_name_prefix", None)
        cache_type = getattr(storage, "cache_type", None)
        if cache_path and file_name_prefix and cache_type:
            return os.path.join(
                cache_path,
                f"{file_name_prefix}_step{storage.operator_step + 1}.{cache_type}",
            )
        return None

    def _checkpoint_file(self, storage: DataFlowStorage) -> Optional[str]:
        output_file = self._infer_output_file(storage)
        if output_file is None:
            return None
        base, ext = os.path.splitext(output_file)
        return f"{base}_{self.output_key}_checkpoint{ext or '.jsonl'}"

    def _append_jsonl(self, dataframe: pd.DataFrame, output_file: str) -> None:
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "a", encoding="utf-8") as outfile:
            for record in dataframe.to_dict(orient="records"):
                json.dump(record, outfile, ensure_ascii=False)
                outfile.write("\n")

    def _load_checkpoint(self, checkpoint_file: str) -> pd.DataFrame:
        if not checkpoint_file or not os.path.exists(checkpoint_file):
            return pd.DataFrame()
        return pd.read_json(checkpoint_file, lines=True)

    def _validate_checkpoint_alignment(self, checkpoint_df: pd.DataFrame, dataframe: pd.DataFrame) -> None:
        if checkpoint_df.empty:
            return
        if len(checkpoint_df) > len(dataframe):
            raise ValueError(
                f"Checkpoint rows {len(checkpoint_df)} exceed input rows {len(dataframe)}."
            )
        if self.input_key in checkpoint_df.columns and self.input_key in dataframe.columns:
            lhs = checkpoint_df[self.input_key].astype(str).reset_index(drop=True)
            rhs = dataframe.iloc[: len(checkpoint_df)][self.input_key].astype(str).reset_index(drop=True)
            if not lhs.equals(rhs):
                raise ValueError(
                    "Checkpoint content does not match current input rows. "
                    "Please remove the checkpoint file and rerun."
                )

    def run(
        self, 
        storage: DataFlowStorage, 
        input_key:str = "instruction", 
        output_key:str = "generated_cot"
        ):
        '''
        Runs the answer generation process, reading from the input file and saving results to output.
        '''
        self.input_key, self.output_key = input_key, output_key
        dataframe = storage.read("dataframe")
        self._validate_dataframe(dataframe)
        if not self.enable_chunk_checkpoint or self.batch_size is None or len(dataframe) <= self.batch_size:
            formatted_prompts = self._reformat_prompt(dataframe)
            answers = self.llm_serving.generate_from_input(formatted_prompts)
            dataframe[self.output_key] = answers
            output_file = storage.write(dataframe)
            self.logger.info(f"Results saved to {output_file}")
            return [output_key]

        checkpoint_file = self._checkpoint_file(storage)
        if checkpoint_file is None:
            raise ValueError("Chunk checkpointing requires a file-backed storage with a resolvable output path.")

        checkpoint_df = self._load_checkpoint(checkpoint_file)
        self._validate_checkpoint_alignment(checkpoint_df, dataframe)
        completed_rows = len(checkpoint_df)
        total_rows = len(dataframe)

        if completed_rows > 0:
            self.logger.info(
                f"Found answer-generation checkpoint {checkpoint_file}; "
                f"resuming from row {completed_rows}/{total_rows}."
            )
        else:
            self.logger.info(
                f"Starting chunked answer generation with batch_size={self.batch_size}; "
                f"checkpoint -> {checkpoint_file}"
            )

        try:
            for start in range(completed_rows, total_rows, self.batch_size):
                end = min(start + self.batch_size, total_rows)
                batch_df = dataframe.iloc[start:end].copy()
                formatted_prompts = self._reformat_prompt(batch_df)
                answers = self.llm_serving.generate_from_input(formatted_prompts)
                batch_df[self.output_key] = answers
                self._append_jsonl(batch_df, checkpoint_file)
                self.logger.info(
                    f"Saved answer-generation checkpoint rows {start}:{end} "
                    f"({end}/{total_rows}) -> {checkpoint_file}"
                )
        except KeyboardInterrupt:
            self.logger.warning(
                "Answer generation interrupted. "
                f"Completed chunks remain in {checkpoint_file}. "
                "Rerun the same command to resume from the last saved chunk."
            )
            raise

        final_df = self._load_checkpoint(checkpoint_file)
        if len(final_df) != total_rows:
            raise ValueError(
                f"Checkpoint row count mismatch after generation: {len(final_df)} != {total_rows}"
            )

        output_file = storage.write(final_df)
        self.logger.info(f"Results saved to {output_file}")
        try:
            os.remove(checkpoint_file)
        except OSError:
            self.logger.warning(f"Failed to remove checkpoint file after success: {checkpoint_file}")

        return [output_key]
