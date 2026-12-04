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

- marks the encrypted reasoning an Azure OpenAI backend returns, as
  `aigw-azure:<region>:<blob>`, with the region taken from the `x-ms-region`
  header of that response. Only a backend that is configured to mark does
  this (below); by default none is;
- on each request, per attempt, keeps only the reasoning items the upstream of
  that attempt can decrypt and drops the rest. An Azure upstream keeps items
  marked with its own region and drops those marked with another. Any other
  upstream drops marked items. Unmarked items are dropped by an Azure backend
  that marks, since they are not its own, and pass unchanged everywhere else;
- sets the request header `x-ai-eg-reasoning-origin: 1` on `/v1/responses` and
  `/v1/responses/input_tokens` before the route is chosen. A route that sends
  Responses traffic to more than one provider or region must match on it, so
  that upstream's build, which does none of the above, never takes that route.
  The gateway must also remove that header from incoming requests before
  routing (Envoy Gateway `ClientTrafficPolicy`, `headers.earlyRequestHeaders`),
  or a caller could send it to a build that does not set it. This build sets
  it after that removal.

A backend marks when the header mutation of its `AIGatewayRoute` backend
reference (or of its `AIServiceBackend`) sets `x-ai-eg-reasoning-origin` to
`mark`:

    backendRefs:
      - name: azure-eastus
        headerMutation:
          set:
            - name: x-ai-eg-reasoning-origin
              value: mark

That is read by this build only. Headers named `x-ai-eg-*` in a header
mutation are never sent to the provider, by this build or by upstream's, so
upstream's build ignores the setting. Set it on the backend references of
routes that match on the header, and nowhere else: marked content is only
safe where every gateway that can serve the conversation filters it.

Dropping a reasoning item loses that turn's hidden reasoning as context and
nothing else. The function call of that turn stays in the request: OpenAI and
Azure OpenAI both accept a `function_call`, replayed with or without its item
`id`, without the reasoning item that came with it (measured with gpt-6-luna
and `store: false`). An Azure upstream's region is learned from its responses, so the
first request to each Azure upstream after the processor starts goes without
reasoning. The code and the reasons are in
`internal/translator/responses_reasoning_origin.go`.

Clients that hold marked content must keep going through a gateway with this
change: no provider accepts `aigw-azure:...` content as it is.

### Rolling this build out, and back

The image on its own changes nothing. Until a backend is configured to mark,
no marked content exists, and without marked content this build sends and
returns what upstream's does. So the image can replace upstream's, or be
replaced by it, pod by pod, whatever routes exist, Azure Responses routes
included. (Run against OpenAI and two Azure regions with no backend marking,
this build gave the same result as v1.3.0 on each of 16 requests.)

What needs care is the route that marks. The header says what one proxy pod
does, not which pod serves a conversation's next turn. If pods of this build
and pods of another serve the same Gateway while such a route exists, a
conversation can be given marked reasoning by a pod of this build and send it
next to a pod of the other, which forwards it as it is, mark included: `400
invalid_encrypted_content`, not retried. So a route whose backends mark may
exist only while every proxy pod of the Gateway runs this build:

- roll this image out to every proxy pod before the route is deployed;
- before moving to an image without this change, remove the marking route and
  let the conversations that are running finish: they hold marked content
  until then. They need somewhere to finish, so the model must still have a
  route that does not mark (for example its OpenAI-only route), served by this
  build, which drops the marked items on the way through. If the marking route
  is the model's only route, add the other one before removing it.

Doing those in the right order by hand is not enough. Where the route is
deployed, make the route depend on the image of the proxy pods and the pods'
image on the route (for example admission policies on both, and a check of
the pods before the route is applied).

## Releasing

Tag a commit on the `xapien/v<minor>` branch as `xapien/v<upstream>-<n>`:

    git tag xapien/v1.3.0-2 && git push origin xapien/v1.3.0-2

The `Xapien extproc` workflow tests it and pushes
`ghcr.io/digital-insight-technologies-ltd/envoy-ai-gateway-extproc:v1.3.0-xapien.2`
for amd64 and arm64. Point `extProc.image` of the `ai-gateway-helm` chart at it.

The image reports its version as the upstream release (`v1.3.0`), not as the
Xapien tag. It has to: the controller stays upstream's image, it writes its own
version into the filter config, and the external processor refuses a config
with any other version (`config version mismatch`), which crash-loops it in
every proxy pod. The workflow sets the version, and fails before pushing if the
binary reports anything else or if the tag's upstream release is not an
ancestor of the commit.

`v1.3.0-xapien.1` was built before that and reports `xapien/v1.3.0-1`. It does
not start under the controller. Do not use it.

Before pointing an environment at a new image, run it under the upstream
controller of the same release: on a test cluster, Envoy Gateway and the
`ai-gateway-helm` chart with `extProc.image` set to the new image, then
`examples/basic/basic.yaml`; the proxy pod must become Ready and answer a
request. `aigw run` does not show this, because there one binary is both the
controller and the external processor.

## Moving to a new upstream release

Create `xapien/v<new minor>` from the new upstream tag, cherry-pick the commits
that are on the old branch and not upstream, and release `xapien/v<new>-1`. The
image and the chart version must be the same upstream release.
