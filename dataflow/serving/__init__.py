from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .api_google_vertexai_serving import APIGoogleVertexAIServing
    from .api_llm_serving_request import APILLMServing_request
    from .api_vlm_serving_openai import APIVLMServing_openai
    from .google_api_serving import PerspectiveAPIServing
    from .lite_llm_serving import LiteLLMServing
    from .localhost_llm_api_serving import LocalHostLLMAPIServing_vllm
    from .LocalSentenceLLMServing import LocalEmbeddingServing
    from .light_rag_serving import LightRAGServing
    from .local_model_llm_serving import LocalModelLLMServing_sglang
    from .local_model_llm_serving import LocalModelLLMServing_vllm
    from .local_model_vlm_serving import LocalVLMServing_vllm
    from .localmodel_lalm_serving import LocalModelLALMServing_vllm
else:
    import sys

    from dataflow.utils.registry import LazyLoader, generate_import_structure_from_type_checking

    cur_path = "dataflow/serving/"

    _import_structure = generate_import_structure_from_type_checking(__file__, cur_path)
    sys.modules[__name__] = LazyLoader(__name__, "dataflow/serving/", _import_structure)
