import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from modules.observability.tracing import build_trace_config, flush_traces
from modules.rag.service import build_workflow


def main():
    graph = build_workflow()
    query = "Tri\u1ec7u ch\u1ee9ng v\u00e0 c\u00e1ch \u0111i\u1ec1u tr\u1ecb b\u1ec7nh Tr\u00fang th\u1eed?"
    print(f"\nQuestion: {query}")
    trace_config = build_trace_config(trace_name="tmed_qa_cli", tags=["tmed-qa", "cli"])
    result = graph.invoke(
        {"question": query, "documents": [], "generation": ""},
        config=trace_config,
    )
    print(f"\nAnswer:\n{result['generation']}")
    flush_traces(trace_config)


if __name__ == "__main__":
    main()