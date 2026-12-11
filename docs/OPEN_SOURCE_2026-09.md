# Licence choice for Setwall, 2026-09

> **Status.** The repository is public under the licences chosen here:
> AGPL-3.0-only for the server, MIT for the ComfyUI node pack. This document
> is the research record behind that choice, read on 2026-09-08.

The question: which licence suits a solo-built server that is published in
full, is meant to be self-hosted by others, and should stay usable by them
without becoming someone else's closed product. All commits are the
author's own, so the choice needed no outside consent.

## 1. License comparison

| License | OSI | Others may host commercially | Blocks clones | Perception | Notable 2025–26 |
|---|---|---|---|---|---|
| MIT / Apache-2.0 | yes | yes, freely | no | best-known default | LibreChat (MIT; acquired by ClickHouse 2025-11), Umami, InvokeAI |
| AGPL-3.0 | yes | yes, but must publish their modified source to network users | deters proprietary SaaS clones | fully recognized; the commercial-open-source norm | Redis 8 (2025-05), Elasticsearch (2024-09), Immich, Plausible, Cal.com, Documenso, Formbricks |
| BSL 1.1 | no | no production use without a grant until the change date | yes | contested since HashiCorp's switch | HashiCorp/IBM; CockroachDB left even BSL (2024-11) |
| FSL 1.1 (Fair Source) | no | only non-competing use; converts to Apache/MIT after 2 years | yes | honest and documented; "source-available" to purists | Sentry, GitButler, PowerSync |
| Elastic License 2.0 | no | no managed-service offering | yes | neutral to negative; Elastic itself added AGPL back | Airbyte; n8n uses its own Sustainable Use License |
| PolyForm Noncommercial / Shield | no | no / not to compete | yes | rarely seen outside small projects | scattered MCP servers |
| SSPL | no (OSI rejected) | must open the whole service stack | yes | negative | MongoDB only |
| Open core (OSI core + `ee/`) | core yes | core yes | only the paid directory | standard pattern | Cal.com, Documenso, Formbricks |

**Recommendation: AGPL-3.0 for the server, MIT for `integrations/comfyui/`
and any client SDK.** AGPL is the only OSI license that answers "someone
will host my code as a paid product": they can, but only in the open, the
Immich/Plausible/Cal.com posture. FSL is the honest alternative if blocking
hosted clones matters more than the OSI label. BSL, ELv2 and PolyForm are
wrong for a solo project. The ComfyUI node pack stays permissive because
ComfyUI is GPL-3 and node ecosystems expect MIT. **Decided on 2026-09-08 and
applied**: `LICENSE` is AGPL-3.0-only, `integrations/comfyui/LICENSE` is MIT,
and each `pyproject.toml` declares its own.

## 2. Verified vs unverified

Verified: licence texts and OSI status; Elastic and Redis relicensing dates;
FSL adopters; the licences of the projects named in the table.

## Related files

`LICENSE`, `integrations/comfyui/LICENSE`, `NOTICE` (non-affiliation and
operator responsibility), `CONTRIBUTING.md` (Developer Certificate of
Origin), `SECURITY.md`.
