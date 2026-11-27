# Learn vLLM in Google Colab (T4 GPU Course)

A hands-on, 8-lesson progression for mastering **vLLM** from first inference to production benchmarking—tailored to run smoothly on Google Colab's free **NVIDIA T4 GPU (16 GB VRAM)**.

## Prerequisites (Every Lesson)
1. Upload a notebook to [Google Colab](https://colab.research.google.com/) (**File → Upload notebook**).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run cells top-to-bottom. *(Pip dependency conflict warnings for unrelated preinstalled Colab packages like `gradio` or `cudf` are normal and safe to ignore.)*

## Lessons

| # | Notebook | Model Used | What You'll Learn |
|---|---|---|---|
| 1 | `01_vllm_quickstart.ipynb` | `Qwen/Qwen2.5-1.5B-Instruct` | T4 setup (`dtype="half"`), `LLM.generate()`, `LLM.chat()`, `SamplingParams`, throughput basics |
| 2 | `02_vllm_openai_server.ipynb` | `Qwen/Qwen2.5-1.5B-Instruct` | Background `vllm serve`, `/health`, OpenAI Python SDK, streaming (TTFT), concurrent `AsyncOpenAI` batching |
| 3 | `03_vllm_memory_and_quantization.ipynb` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | 4-bit AWQ quantization (7B on T4!), KV cache VRAM math, Automatic Prefix Caching (APC), batch-size scaling |
| 4 | `04_vllm_structured_outputs_and_lora.ipynb` | `Qwen/Qwen2.5-1.5B-Instruct` | `StructuredOutputsParams` (`choice`, `regex`, Pydantic `json`, EBNF `grammar`) & dynamic Multi-LoRA (`LoRARequest`) |
| 5 | `05_vllm_tool_calling_agent.ipynb` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | `--enable-auto-tool-choice`, `--tool-call-parser hermes`, and a full multi-step tool-calling agent loop |
| 6 | `06_vllm_multimodal_vision.ipynb` | `Qwen/Qwen2.5-VL-3B-Instruct` | Vision-Language Models (VLMs), base64 images, Vision + Pydantic JSON extraction, multi-image comparison |
| 7 | `07_vllm_speculative_decoding.ipynb` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | N-gram speculative decoding (`method="ngram"`), baseline vs. speculative speedup benchmark, draft-model tradeoffs |
| 8 | `08_vllm_benchmarking_and_production.ipynb` | `Qwen/Qwen2.5-1.5B-Instruct` | Streaming load testing (TTFT, TPOT, P95 latency, tok/s), scraping Prometheus `/metrics`, production checklist |

## Key T4 Gotchas Handled Across All Lessons
- **`dtype="half"`**: T4 (compute capability `7.5`) does not support native `bfloat16`; FP16 (`half`) is used everywhere.
- **`nvidia-cutlass-dsl`**: Installed alongside `vllm` to satisfy startup kernel warmup imports cleanly.
- **`max_model_len` & `gpu_memory_utilization=0.85`**: Caps KV cache allocation so models fit comfortably inside 15–16 GB VRAM.
- **`!nvidia-smi` instead of `torch.cuda.is_available()`**: Avoids initializing a CUDA context in the main notebook process before vLLM starts its engine.
