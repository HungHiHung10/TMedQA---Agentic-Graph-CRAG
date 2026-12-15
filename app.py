import os

# TMed-QA uses PyTorch; disable TensorFlow backend in transformers to avoid Keras 3 conflicts.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import uvicorn


def main():
    port = int(os.getenv("PORT", "7860"))
    host = os.getenv("HOST", "127.0.0.1")

    print("\n" + "=" * 62)
    print("  TMed-QA - Medical AI Agentic CRAG Web Application")
    print(f"  Access UI at: http://{host}:{port}")
    print("=" * 62 + "\n")

    uvicorn.run("modules.ui.web_server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
