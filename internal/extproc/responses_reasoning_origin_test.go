// Copyright Envoy AI Gateway Authors
// SPDX-License-Identifier: Apache-2.0
// The full text of the Apache license is available in the LICENSE file at
// the root of the repo.

package extproc

import (
	"log/slog"
	"testing"

	corev3 "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extprocv3 "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"

	"github.com/envoyproxy/ai-gateway/internal/apischema/openai"
	"github.com/envoyproxy/ai-gateway/internal/endpointspec"
	"github.com/envoyproxy/ai-gateway/internal/filterapi"
	"github.com/envoyproxy/ai-gateway/internal/internalapi"
	"github.com/envoyproxy/ai-gateway/internal/tracing/tracingapi"
)

type (
	responsesRouterFilter   = routerProcessor[openai.ResponseRequest, openai.Response, openai.ResponseStreamEventUnion, endpointspec.ResponsesEndpointSpec]
	responsesUpstreamFilter = upstreamProcessor[openai.ResponseRequest, openai.Response, openai.ResponseStreamEventUnion, endpointspec.ResponsesEndpointSpec]
)

// The Azure region an upstream's encrypted reasoning belongs to is remembered
// per AIServiceBackend, so SetBackend has to tell the translator which one it
// is: a translator that is not told keeps no reasoning at all.
func TestResponsesUpstreamFilter_SetBackend_namesTheAzureUpstream(t *testing.T) {
	const marked = `{"model":"m","input":[{"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"aigw-azure:eastus:blob"}]}`
	req := &openai.ResponseRequest{Model: "m"}

	// One upstream filter per request attempt, as in the gateway. Both attempts
	// reach the same AIServiceBackend through different routes.
	setBackend := func(t *testing.T, routeBackend string) *responsesUpstreamFilter {
		t.Helper()
		u := &responsesUpstreamFilter{requestHeaders: map[string]string{":path": "/v1/responses"}, metrics: &mockMetrics{}, logger: slog.Default()}
		err := u.SetBackend(t.Context(), &filterapi.RuntimeBackend{Backend: &filterapi.Backend{
			Name:                 routeBackend,
			AIServiceBackendName: "ns/" + t.Name(),
			Schema:               filterapi.VersionedAPISchema{Name: filterapi.APISchemaAzureOpenAI, Version: "2025-04-01-preview"},
		}}, "route", &responsesRouterFilter{})
		require.NoError(t, err)
		return u
	}

	first := setBackend(t, "ns/azure/route/a/rule/0/ref/0")
	_, body, err := first.translator.RequestBody([]byte(marked), req, false)
	require.NoError(t, err)
	require.Empty(t, gjson.GetBytes(body, "input").Array(), "the region is not known before the first response")

	_, err = first.translator.ResponseHeaders(map[string]string{":status": "200", "x-ms-region": "East US"})
	require.NoError(t, err)

	second := setBackend(t, "ns/azure/route/b/rule/3/ref/1")
	_, body, err = second.translator.RequestBody([]byte(marked), req, false)
	require.NoError(t, err)
	require.Equal(t, "blob", gjson.GetBytes(body, "input.0.encrypted_content").Str)
}

// A route that sends Responses traffic to more than one provider requires the
// header, so the gateway must set it on those requests, replace whatever a
// client sent, and set it before the route is chosen.
func TestResponsesRouterFilter_ProcessRequestBody_setsReasoningOriginHeader(t *testing.T) {
	reasoningOrigin := func(t *testing.T, resp *extprocv3.ProcessingResponse) []*corev3.HeaderValueOption {
		t.Helper()
		body, ok := resp.Response.(*extprocv3.ProcessingResponse_RequestBody)
		require.True(t, ok)
		require.True(t, body.RequestBody.GetResponse().GetClearRouteCache(), "the route must be chosen again with the new headers")
		var found []*corev3.HeaderValueOption
		for _, h := range body.RequestBody.GetResponse().GetHeaderMutation().GetSetHeaders() {
			if h.Header.Key == internalapi.ReasoningOriginHeaderKey {
				found = append(found, h)
			}
		}
		return found
	}

	t.Run("responses", func(t *testing.T) {
		headers := map[string]string{":path": "/v1/responses", internalapi.ReasoningOriginHeaderKey: "spoofed"}
		r := &responsesRouterFilter{
			config: &filterapi.RuntimeConfig{}, requestHeaders: headers, logger: slog.Default(),
			tracer: tracingapi.NoopTracer[openai.ResponseRequest, openai.Response, openai.ResponseStreamEventUnion]{},
		}
		resp, err := r.ProcessRequestBody(t.Context(), &extprocv3.HttpBody{Body: []byte(`{"model":"m","input":"hi"}`)})
		require.NoError(t, err)
		set := reasoningOrigin(t, resp)
		require.Len(t, set, 1)
		require.Equal(t, internalapi.ReasoningOriginHeaderValue, string(set[0].Header.RawValue))
		require.Equal(t, corev3.HeaderValueOption_OVERWRITE_IF_EXISTS_OR_ADD, set[0].AppendAction)
		require.Equal(t, internalapi.ReasoningOriginHeaderValue, headers[internalapi.ReasoningOriginHeaderKey])
	})

	t.Run("not on an endpoint without encrypted reasoning", func(t *testing.T) {
		r := &chatCompletionProcessorRouterFilter{
			config: &filterapi.RuntimeConfig{}, requestHeaders: map[string]string{":path": "/v1/chat/completions"}, logger: slog.Default(),
			tracer: tracingapi.NoopTracer[openai.ChatCompletionRequest, openai.ChatCompletionResponse, openai.ChatCompletionResponseChunk]{},
		}
		resp, err := r.ProcessRequestBody(t.Context(), &extprocv3.HttpBody{Body: bodyFromModel(t, "m", false, nil)})
		require.NoError(t, err)
		require.Empty(t, reasoningOrigin(t, resp))
	})
}
