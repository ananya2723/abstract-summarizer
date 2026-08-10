# AI Systems Engineer Assignment

Production-oriented Python client for cleaning legacy PubMed-style JSON records
and sending clinical abstracts to a locally hosted Llama 3.3 70B model through
an OpenAI-compatible vLLM endpoint.

## Architecture

Legacy JSON
    |
    v
Validation + normalization
    |
    +---- invalid records --> logged/skipped
    |
    v
Clean records
    |
    v
OpenAI-compatible chat completion
    |
    v
Llama 3.3 70B via vLLM
    |
    v
results.json

## Features

- Handles inconsistent field names and casing
- Handles null/missing titles and authors
- Handles missing abstracts
- Skips corrupted error-sentinel records
- Normalizes author lists
- Uses connection and read timeouts separately
- Handles connection drops
- Handles HTTP 502/503/504 responses
- Does not retry read timeouts automatically
- Continues processing when one record fails
- Writes successful summaries and errors to results.json

## Installation

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

## Run

python summarize_abstracts.py input.json --out results.json

## Example

The supplied test data contains three records.

Two are usable and one is skipped because it contains an error sentinel ID
and no abstract.

## Timeout behavior

The client uses:

Connect timeout: 5 seconds
Read timeout: 90 seconds

If the Llama server takes 45 seconds to generate a response, the request
remains active and succeeds because 45 seconds is below the 90-second read
timeout.

If the server does not respond within 90 seconds, requests raises a
ReadTimeout. The error is recorded for that record and processing continues.

Read timeouts are deliberately not retried automatically because the original
generation may still be executing on the inference server. Blindly retrying
could duplicate expensive inference work.

## vLLM

The model is served using an AWQ/Marlin quantized Llama 3.3 70B model.

Example:

docker run -d \
  --name llama33-70b \
  --gpus all \
  --ipc=host \
  -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:latest \
  --model neuralmagic/Llama-3.3-70B-Instruct-quantized.w4a16 \
  --quantization awq_marlin \
  --gpu-memory-utilization 0.70 \
  --max-model-len 8192 \
  --max-num-seqs 1 \
  --tensor-parallel-size 1 \
  --enforce-eager