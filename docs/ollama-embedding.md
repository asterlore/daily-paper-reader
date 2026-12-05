# Optional Ollama Embedding for DPR

DPR defaults to the existing remote BGE-small (384-dimensional) embedding service. You can opt into **local Ollama BGE-M3 (1024-dimensional)** without changing the default GitHub Actions workflow.

## Verify Ollama (Windows PowerShell)

~~~powershell
ollama list
ollama ps
Invoke-RestMethod -Uri http://localhost:11434/api/tags
~~~

The local test confirmed bge-m3:latest produces 1024-dimensional vectors and uses 100% GPU. Run a real-abstract benchmark rather than extrapolating synthetic texts.

## Real-paper benchmark

After cloning DPR on your PC, install the standalone benchmark dependencies:

~~~powershell
py -m pip install numpy requests
py scripts/benchmark_ollama_embedding.py --input .\papers.json --limit 500 --batch-sizes 8,16,32 --output ollama-benchmark.json
~~~

Input is a JSON list of real paper records with title and abstract, e.g. a locally saved DPR raw arXiv file. GitHub Actions normally deletes raw files after successful runs, so provide your own retained raw JSON. No external benchmark data is fabricated.

Optional: add --compare-remote to evaluate the Top-20 index overlap with the original BGE-small remote embedding model. This incurs remote API requests; the overlap measures agreement, not absolute scientific relevance.

## Run DPR with Ollama

Install normal DPR requirements, configure DPR sources and required Reranker/DeepSeek credentials as usual. From the repository root:

~~~powershell
py -m pip install -r requirements.txt
py src/main.py --fetch-days 10 --fetch-ignore-seen --profile-tag en-de --embedding-provider ollama --ollama-url http://localhost:11434 --embedding-batch-size 16
~~~

Alternatively choose the backend with environment variables:

~~~powershell
$env:DPR_EMBED_PROVIDER = "ollama"
$env:DPR_EMBED_MODEL = "ollama/bge-m3:latest"
$env:DPR_OLLAMA_URL = "http://localhost:11434"
py src/main.py --fetch-days 10 --fetch-ignore-seen --profile-tag en-de --embedding-batch-size 16
~~~

To combine with the 10-day sharding option:

~~~powershell
py src/main.py --start-date 2026-09-01 --end-date 2026-09-30 --time-shard-retrieval --profile-tag en-de --embedding-provider ollama --embedding-batch-size 16
~~~

## Important compatibility constraints

- This backend explicitly uses POST /api/embed with model, input array, truncate, keep_alive. Outputs are L2-normalized.
- Ollama BGE-M3 uses native text without DPR's historical E5 query:/passage: prefixes.
- The previous 384-dimensional query cache is not reused or overwritten. Ollama queries are encoded in memory. Existing precomputed paper embeddings are ignored.
- Supabase vector RPC is disabled: its index uses the previous model. Ollama mode requires a locally available raw-paper pool.
- Ollama settings are **opt-in**. Default scheduled GitHub Actions still uses remote BGE-small.
- A GitHub-hosted Actions runner cannot access your Windows localhost. Use local Python or configure a self-hosted runner separately.
- Keep Ollama bound to local interfaces; do not expose port 11434 publicly without suitable access control.
- For WSL + Windows Ollama, verify connectivity to Windows Ollama from WSL before running; localhost reachability depends on WSL networking configuration.

## GitHub-hosted Actions with your Windows Ollama

You can also keep `ubuntu-latest` and enable the private `ollama_tailscale` workflow-dispatch checkbox to route only Embedding through your PC. See [Tailscale + Windows Ollama setup](tailscale-ollama-actions.md). This is opt-in and needs Tailscale OAuth credentials and a Serve HTTPS origin.
