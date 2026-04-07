from dataflow.core.prompt import PromptABC
from dataflow.utils.registry import PROMPT_REGISTRY


@PROMPT_REGISTRY.register()
class StructuredMathTranslationPrompt(PromptABC):
    """System prompt for translating structured Chinese math problems into English."""

    def __init__(self):
        super().__init__()

    def build_prompt(self):
        return """You are a meticulous bilingual math editor.

Translate structured Chinese math problem records into precise English.

Hard requirements:
1. Preserve mathematical meaning exactly.
2. Do not change formulas, symbols, variable names, numbering, figure labels, or equation content.
3. Do not merge questions, do not invent missing answers, and do not add explanations.
4. Translate only natural-language prose around the math.
5. Keep empty fields empty.
6. If OCR text is suspicious, keep the original fragment as faithfully as possible and mention it briefly in translation_note.
7. Return valid JSON only. No markdown fences. No commentary.

Field guidance:
- question_en: English translation of question_zh
- answer_en: English translation of answer_zh
- solution_en: English translation of solution_zh
- translation_note: short note only when OCR noise or ambiguity is obvious; otherwise empty string
"""
