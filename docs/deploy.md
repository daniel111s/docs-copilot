# Deploy

The API runs as one container on Cloud Run; the database is Postgres with pgvector on Neon's free
plan. This repository builds the image (`Dockerfile`) and deploys new revisions
(`.github/workflows/deploy.yml`). The cloud resources are created in `ai-platform-infra`.
Why Neon and not Cloud SQL: docs/decisions.md (DC-24).

```
GitHub Actions (push to main)
  -> Workload Identity Federation -> deploy service account
  -> image to Artifact Registry -> new Cloud Run revision -> GET /health
Cloud Run (runtime service account)
  -> Secret Manager: DATABASE_URL, OPENROUTER_API_KEY, VOYAGE_API_KEY, LANGFUSE_* keys
  -> Neon Postgres (TLS, verify-full), Voyage, OpenRouter, Langfuse
```

## 1. Database on Neon

1. Create a project on neon.com (free plan), region **AWS Europe Central 1 (Frankfurt)**,
   Postgres 16 or newer, database `docs_copilot`.
2. The owner role (created with the project) is used only for ingestion, from a laptop.
3. A read-only role for the service. The API only reads the `chunks` table, so a leaked service
   URL cannot change or delete data. After the first ingestion (step 4), in Neon's SQL editor:

   ```sql
   CREATE ROLE docs_copilot_app WITH LOGIN PASSWORD '<generated password>';
   GRANT CONNECT ON DATABASE docs_copilot TO docs_copilot_app;
   GRANT USAGE ON SCHEMA public TO docs_copilot_app;
   GRANT SELECT ON chunks TO docs_copilot_app;
   ```

4. Use the **direct** host, not the `-pooler` one: the service keeps its own pool of at most 4
   connections, and psycopg's prepared statements do not need a pooler in between.

Connection strings (always `verify-full`: the certificate and the host name are checked):

```
postgresql://<role>:<password>@<endpoint>.eu-central-1.aws.neon.tech/docs_copilot?sslmode=verify-full&sslrootcert=system
```

## 2. Cloud resources (ai-platform-infra)

Region: `europe-west3` (Frankfurt), next to the database.

The first set (project `docs-copilot-517117`, 2026-12-08) was created by hand in the Google Cloud
console with exactly these settings; moving it to Terraform in `ai-platform-infra` (with
`terraform import`) is still to do. The Cloud Run service was created with Google's sample image
`us-docker.pkg.dev/cloudrun/container/hello`, which the first run of `deploy.yml` replaces.

- **Artifact Registry**: a Docker repository, with a cleanup policy that keeps the last 3 images
  (the free tier is 0.5 GB of storage).
- **Secret Manager**: one secret each, names fixed by `deploy.yml`:
  `docs-copilot-database-url` (the read-only role's URL), `docs-copilot-openrouter-api-key`,
  `docs-copilot-voyage-api-key`, `docs-copilot-langfuse-public-key`,
  `docs-copilot-langfuse-secret-key`. Five secrets fit the free tier of 6 active versions:
  disable or destroy old versions when a key is rotated.
- **Runtime service account** for Cloud Run, with `roles/secretmanager.secretAccessor` on those
  five secrets only. No other roles.
- **Cloud Run service** `docs-copilot`:
  - runs as the runtime service account;
  - public: `roles/run.invoker` for `allUsers` (SCOPE: a public URL, no authentication);
  - `max_instance_count = 1`, `min_instance_count = 0` (scales to zero when idle);
  - 1 vCPU, 512 MiB memory, concurrency 20, request timeout 60 s;
  - in Terraform, ignore changes to the container image, which `deploy.yml` sets.
- **Workload Identity Federation** for GitHub Actions:
  - a pool and an OIDC provider for `https://token.actions.githubusercontent.com`, with the
    attribute condition `assertion.repository == 'daniel111s/docs-copilot' && assertion.ref ==
    'refs/heads/main'`, so only main of this repository can deploy;
  - a deploy service account with `roles/artifactregistry.writer` on the repository,
    `roles/run.developer` on the service, and `roles/iam.serviceAccountUser` on the runtime
    service account; the pool's principal for this repository gets
    `roles/iam.workloadIdentityUser` on the deploy service account.

## 3. GitHub repository variables

Settings -> Secrets and variables -> Actions -> Variables (variables, not secrets: none of them
gives access by itself):

| Variable | Example |
|---|---|
| `GCP_PROJECT_ID` | `my-project-123` |
| `GCP_REGION` | `europe-west3` |
| `GCP_ARTIFACT_REPOSITORY` | `docs-copilot` |
| `CLOUD_RUN_SERVICE` | `docs-copilot` |
| `GCP_WORKLOAD_IDENTITY_PROVIDER` | `projects/123456/locations/global/workloadIdentityPools/github/providers/github` |
| `GCP_DEPLOY_SERVICE_ACCOUNT` | `docs-copilot-deploy@my-project-123.iam.gserviceaccount.com` |

## 4. First ingestion into Neon

From a laptop, with the **owner** role's URL (writes the schema and the chunks; the embedding
cache is empty on Neon, so all 518 chunks are embedded by Voyage, about a cent):

```bash
cd ~/dev/docs-copilot && read -rs "NEON_URL?Neon owner URL: " && echo && SSL_CERT_FILE=/etc/ssl/cert.pem DATABASE_URL="$NEON_URL" uv run python -m docs_copilot.ingest --source data/raw; unset NEON_URL
```

`read -rs` (zsh) asks for the URL without echoing it, so the password stays out of the shell
history. `SSL_CERT_FILE` is needed on macOS: psycopg's bundled libpq has its own OpenSSL, which
does not see the macOS keychain, so `sslrootcert=system` fails with "certificate verify failed"
without it. `/etc/ssl/cert.pem` is macOS's CA bundle; the container sets its own (`Dockerfile`).
The first run on 2026-12-07 wrote 518 chunks from 83 pages and cost $0.004 in embeddings.

Then create the read-only role (step 1.3) and put its URL into `docs-copilot-database-url`.

## 5. Deploy and check

Merge to main, or run the Deploy workflow by hand (Actions -> Deploy -> Run workflow). The job
ends with `GET /health`. One question costs about $0.002:

```bash
curl -s -X POST "<service URL>/ask" -H 'content-type: application/json' -d '{"question": "How do I change the server port?"}'
```

## Cost limits

The URL is public and has no authentication (out of scope), so anyone can spend the LLM budget.
What limits it: at most one instance, questions of at most `MAX_QUESTION_CHARS` characters, and a
credit limit on the OpenRouter key. The service shares one key with the evals in CI, which has a
$20 limit; the accepted worst case is that abuse spends what is left of it and the eval gate stops
until the limit is raised. A separate key with its own small limit would isolate the two.
