# GitHub Actions + Tailscale + Windows Ollama (optional)

This extends the opt-in Ollama embedding backend documented in [ollama-embedding.md](ollama-embedding.md). You can still launch DPR in GitHub's web UI and produce the normal report; only the paper/query Embedding requests go through your private tailnet to the GPU on your Windows PC.

**Default stays unchanged:** workflows without the `ollama_tailscale` checkbox use the remote BGE-small backend. Scheduled runs are unchanged. The option only applies to manual 1–30 day runs (including optional 10-day retrieval shards). The GitHub-hosted runner is still `ubuntu-latest`, not your laptop.

## 1. Windows: expose Ollama to your private tailnet only

Install/sign in to [Tailscale](https://tailscale.com/download/windows) on the Windows PC running Ollama. Check Ollama locally:

~~~powershell
ollama ps
Invoke-RestMethod -Uri http://localhost:11434/api/tags
~~~

Run Tailscale Serve in PowerShell (Windows Administrator Terminal if requested):

~~~powershell
tailscale status
tailscale serve --bg 11434
tailscale serve status
~~~

The status should show an HTTPS URL similar to `https://your-pc.your-tailnet.ts.net`, forwarding to `http://127.0.0.1:11434`. **Use Serve, NOT Funnel**, which would make the service publicly available.

The PC must stay awake, connected to Tailscale, and running Ollama. Keep Ollama listening on loopback; do not open/forward port 11434 to the Internet.

## 2. Tailscale admin: access policy and OAuth

In Tailscale admin, create a dedicated OAuth client with **Auth Keys / Write (`auth_keys`)** scope scoped to the single tag **`tag:dpr-ci`**. The GitHub Action uses this OAuth client to create an ephemeral Tailscale runner node. Make sure the tag exists/ownership is authorized by your tailnet policy.

Limit this runner's network access to **only your PC's Tailscale address on TCP 443**. Example `grants` entry (merge with existing policy; replace sample address with your Windows device's actual Tailscale IP):

~~~json
{
  "src": ["tag:dpr-ci"],
  "dst": ["100.101.102.103/32"],
  "ip": ["tcp:443"]
}
~~~

If your existing policy grants all-to-all access, this additional grant alone **does not restrict** the existing broad grant: revise those broad rules or create a separate isolated tailnet. Tailscale combines all matching grants.

## 3. GitHub repository Settings

At **Settings → Secrets and variables → Actions**, set:

| Type | Name | Value |
| --- | --- | --- |
| Secret | `TS_OAUTH_CLIENT_ID` | OAuth client ID |
| Secret | `TS_OAUTH_SECRET` | OAuth client secret |
| Variable | `DPR_OLLAMA_TAILSCALE_URL` | Your Serve HTTPS origin, e.g. `https://your-pc.your-tailnet.ts.net` |

Do **not** put OAuth secrets in the workflow inputs, repository files, or the variable field. The URL must be a bare `https://…ts.net` origin (no path, query, or `localhost`).

## 4. Run from GitHub

In **Actions → daily-paper-reader → Run workflow**, set:

- `ollama_tailscale`: checked
- `fetch_days`: 10 or 30
- `profile_tag`: `en-de` (already the manual-run default)
- `time_shard_retrieval`: optional (e.g. on for a 30-day search)

The workflow:

1. Validates the requested date window and private URL.
2. Connects an ephemeral `tag:dpr-ci` Tailscale node.
3. POSTs one `bge-m3:latest` query to your private `/api/embed` endpoint and checks that the result has 1024 dimensions.
4. **Selects the embedding provider before fetching/ranking any papers**:
   - If preflight succeeds: use `ollama/bge-m3:latest`, batch 16, 1024 dimensions, no reuse of the BGE-small query cache.
   - If config, connection, or probe fails: log a warning and run the **entire retrieval** with the original remote BGE-small, batch 8, 384 dimensions. This avoids accidentally mixing spaces.
5. Continues the existing BM25, RRF, Reranker, DeepSeek, recommendation, report, and commit steps.

If Ollama becomes unavailable **after** preflight, the Ollama run fails; it cannot safely switch models midway. Rerun with Ollama off, or restore your PC connection.

### Important limitations

- GitHub cannot configure Windows Tailscale, your account's OAuth client, or GitHub Actions secrets automatically; these three one-time setup steps must be done by you.
- Ollama's HTTP API is accessible to any device allowed by the Tailscale network policy to reach this Serve endpoint. Narrowing the tailnet grants is important; Tailscale encryption does not add API-level authentication.
- A private network can add latency or bandwidth constraints. Your previous 104+ papers/sec result was entirely local on synthetic texts; real abstracts and GitHub→Tailscale→Ollama network speed must be measured in an actual workflow.
- The original remote service and normal scheduled workflow remain the default, so your auto-recommendations do not depend on the PC being online.

References: [Tailscale GitHub Action](https://tailscale.com/docs/integrations/github/github-action), [Tailscale Serve](https://tailscale.com/docs/features/tailscale-serve), [Tailscale OAuth clients](https://tailscale.com/docs/features/oauth-clients), [Tailscale grants](https://tailscale.com/docs/features/access-control/grants/grants-explained).
