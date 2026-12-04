# Xapien's build of the Envoy AI Gateway external processor

The `xapien/v<minor>` branches carry the changes Xapien runs on top of an
upstream release. `xapien/v1.3` is upstream `v1.3.0` plus the change below.
Only the external processor (`extproc`) image is built from here; the
controller, the CRDs and the Helm chart are upstream's, unchanged.

## What is different from upstream

### Encrypted reasoning that survives a change of provider or region

A Responses API client that sets `store: false` and
`include: ["reasoning.encrypted_content"]` sends each reasoning item back on
the next turn. That content only decrypts where it was produced: at OpenAI, or
at Azure OpenAI in the Azure region of the resource that returned it. Upstream
passes it through, so a route that mixes OpenAI and Azure OpenAI, or two Azure
regions, fails with `400 invalid_encrypted_content` as soon as a conversation
moves, and a 400 is not retried on a fallback.

This build:

- marks the encrypted reasoning Azure OpenAI returns, as
  `aigw-azure:<region>:<blob>`, with the region taken from the `x-ms-region`
  header of that response;
- on each request, per attempt, keeps only the reasoning items the upstream of
  that attempt can decrypt and drops the rest. An Azure upstream keeps items
  marked with its own region. Any other upstream keeps unmarked items;
- sets the request header `x-ai-eg-reasoning-origin: 1` on `/v1/responses` and
  `/v1/responses/input_tokens` before the route is chosen. A route that sends
  Responses traffic to more than one provider or region must match on it, so
  that upstream's build, which does none of the above, never takes that route.
  The gateway must also remove that header from incoming requests before
  routing (Envoy Gateway `ClientTrafficPolicy`, `headers.earlyRequestHeaders`),
  or a caller could send it to a build that does not set it. This build sets
  it after that removal.

Dropping a reasoning item loses that turn's hidden reasoning as context and
nothing else. An Azure upstream's region is learned from its responses, so the
first request to each Azure upstream after the processor starts goes without
reasoning. The code and the reasons are in
`internal/translator/responses_reasoning_origin.go`.

Clients that hold marked content must keep going through a gateway with this
change: no provider accepts `aigw-azure:...` content as it is.

### Rolling this build out, and back

The header says what one proxy pod does, not which pod serves a conversation's
next turn. While pods of this build and pods of another build serve the same
Gateway, which is what an image rollout or rollback is, a conversation can be
given Azure reasoning by a pod of this build and send it next to a pod of the
other, which forwards it to OpenAI as it is: `400 invalid_encrypted_content`,
not retried. So a route that matches on the header may exist only while every
proxy pod of the Gateway runs this build:

- roll this image out to every proxy pod before the route is deployed;
- before moving to an image without this change, remove the route and let the
  conversations that are running finish.

Doing those in the right order by hand is not enough. Where the route is
deployed, make the route depend on the image of the proxy pods and the pods'
image on the route (for example admission policies on both, and a check of
the pods before the route is applied).

## Releasing

Tag a commit on the `xapien/v<minor>` branch as `xapien/v<upstream>-<n>`:

    git tag xapien/v1.3.0-1 && git push origin xapien/v1.3.0-1

The `Xapien extproc` workflow tests it and pushes
`ghcr.io/digital-insight-technologies-ltd/envoy-ai-gateway-extproc:v1.3.0-xapien.1`
for amd64 and arm64. Point `extProc.image` of the `ai-gateway-helm` chart at it.

## Moving to a new upstream release

Create `xapien/v<new minor>` from the new upstream tag, cherry-pick the commits
that are on the old branch and not upstream, and release `xapien/v<new>-1`. The
image and the chart version must be the same upstream release.
