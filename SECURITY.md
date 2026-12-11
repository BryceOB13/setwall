# Security policy

## Reporting a vulnerability

Please do not open a public issue for a security problem.

Use GitHub's private vulnerability reporting: on this repository, open the
**Security** tab and choose **Report a vulnerability**. That opens a private
advisory visible only to the maintainer and to you.

A useful report names:

- the affected tool, REST route or module;
- the transport (stdio, or an HTTP deployment) and the revision you tested;
- the steps to reproduce, and what an attacker gains.

Do not include real credentials, tokens or other people's data in a report.
A placeholder is enough to show where a value leaks.

## Scope

- The code on the default branch of this repository, including the ComfyUI
  node pack under `integrations/comfyui/`.
- A deployment someone else operates is out of scope here: report to its
  operator, and do not test against accounts or data that are not yours.

Areas of particular interest: account creation and its rate limit, the
operator route and its token, account isolation on HTTP deployments,
handling of stored provider keys, credential redaction in logs and tool
responses, outbound fetch restrictions (`netsafety.py`), and the metering
functions and privileges under `supabase/migrations/`.

Problems in third-party providers (fal, Runway, Higgsfield, Cohere, Supabase,
Stripe) belong with those providers.

## What to expect

This is a small project with one maintainer. Reports are read and
acknowledged through the advisory thread, fixes land on the default branch,
and the advisory is published once a fix is available. There is no bug
bounty.

## Supported versions

Only the default branch is supported.
