// Copyright Envoy AI Gateway Authors
// SPDX-License-Identifier: Apache-2.0
// The full text of the Apache license is available in the LICENSE file at
// the root of the repo.

package translator

import (
	"bytes"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"

	"github.com/envoyproxy/ai-gateway/internal/apischema/openai"
)

const (
	// What each provider returns: opaque, and not distinguishable from each other.
	azureBlob  = "gAAAAABrEgTM-azure"
	openAIBlob = "gAAAAABrEgTP-openai"
	eastBlob   = azureReasoningOriginPrefix + "eastus:" + azureBlob
	westBlob   = azureReasoningOriginPrefix + "westus:" + azureBlob
	// Marked by a response that named no region.
	nowhereBlob = azureReasoningOriginPrefix + ":" + azureBlob
)

var (
	eastHeaders = map[string]string{":status": "200", azureRegionHeader: "East US"}
	westHeaders = map[string]string{":status": "200", azureRegionHeader: "West US"}
)

// escapedReasoningItem is reasoningItem with the type and encrypted_content
// field names spelled with JSON escapes, which a JSON parser reads as the same
// names.
func escapedReasoningItem(id, encrypted string) string {
	return `{"ty\u0070e":"reasoning","id":"` + id + `","summary":[],"encrypted\u005fcontent":"` + encrypted + `"}`
}

// escapedMark is azureReasoningOriginPrefix with its hyphen written as a JSON
// escape.
const escapedMark = `aigw\u002dazure:`

func reasoningItem(id, encrypted string) string {
	return `{"type":"reasoning","id":"` + id + `","summary":[],"encrypted_content":"` + encrypted + `"}`
}

const (
	userItem   = `{"type":"message","role":"user","content":"What is 17*23?"}`
	callItem   = `{"type":"function_call","call_id":"call_1","name":"calc","arguments":"{\"a\":17}"}`
	callOutput = `{"type":"function_call_output","call_id":"call_1","output":"391"}`
	// providerCallItem is a function call as a provider returns it, replayed as it is.
	providerCallItem = `{"id":"fc_0a1b","type":"function_call","status":"completed","call_id":"call_1","name":"calc","arguments":"{\"a\":17}"}`
	plainReason      = `{"type":"reasoning","id":"rs_plain","summary":[{"type":"summary_text","text":"thought"}]}`
	storedReason     = `{"type":"item_reference","id":"rs_stored"}`
)

// requestBody has a tool whose schema uses the names "input" and
// "encrypted_content", which must not be mistaken for the request's own.
func requestBody(items ...string) []byte {
	return []byte(`{"model":"gpt-6-luna","store":false,"include":["reasoning.encrypted_content"],"input":[` +
		strings.Join(items, ",") + `],"tools":[{"type":"function","name":"calc","parameters":{"type":"object","properties":{"input":{"type":"string"},"encrypted_content":{"type":"string"}}}}]}`)
}

// bareBody is a request with nothing in it but the items, so that the name
// encrypted_content appears in it only where an item spells it.
func bareBody(items ...string) []byte {
	return []byte(`{"model":"gpt-6-luna","input":[` + strings.Join(items, ",") + `]}`)
}

func TestAzureRegionFromHeaders(t *testing.T) {
	for header, want := range map[string]string{
		"East US":        "eastus",
		"West US":        "westus",
		"Sweden Central": "swedencentral",
		"eastus2":        "eastus2",
		"":               "",
		"East:US":        "", // would break the mark's framing.
		"East-US":        "",
		"Ünited":         "",
	} {
		require.Equal(t, want, azureRegionFromHeaders(map[string]string{azureRegionHeader: header}), header)
	}
	require.Empty(t, azureRegionFromHeaders(nil))
}

func TestCutAzureReasoningMark(t *testing.T) {
	for _, tc := range []struct {
		in, region, blob string
		marked           bool
	}{
		{in: openAIBlob, blob: openAIBlob},
		{in: eastBlob, region: "eastus", blob: azureBlob, marked: true},
		{in: nowhereBlob, blob: azureBlob, marked: true},
		{in: azureReasoningOriginPrefix + "eastus:a:b", region: "eastus", blob: "a:b", marked: true},
		{in: azureReasoningOriginPrefix + "noseparator", region: "noseparator", marked: true},
	} {
		region, blob, marked := cutAzureReasoningMark(tc.in)
		require.Equal(t, tc.region, region, tc.in)
		require.Equal(t, tc.blob, blob, tc.in)
		require.Equal(t, tc.marked, marked, tc.in)
	}
}

func TestRewriteResponsesReasoningInput(t *testing.T) {
	for _, tc := range []struct {
		name   string
		body   []byte
		azure  bool
		marks  bool // the Azure upstream marks.
		region string
		want   []byte // nil means unchanged.
	}{
		{
			name:  "azure upstream unmarks reasoning from its own region",
			body:  requestBody(userItem, reasoningItem("rs_a", eastBlob), callItem, callOutput),
			azure: true, marks: true, region: "eastus",
			want: requestBody(userItem, reasoningItem("rs_a", azureBlob), callItem, callOutput),
		},
		{
			name:  "azure upstream drops another region's reasoning",
			body:  requestBody(userItem, reasoningItem("rs_a", westBlob), callItem, callOutput),
			azure: true, marks: true, region: "eastus",
			want: requestBody(userItem, callItem, callOutput),
		},
		{
			name:  "azure upstream drops reasoning it did not produce",
			body:  requestBody(userItem, reasoningItem("rs_o", openAIBlob), callItem, callOutput),
			azure: true, marks: true, region: "eastus",
			want: requestBody(userItem, callItem, callOutput),
		},
		{
			name:  "azure upstream of unknown region drops everything encrypted",
			body:  requestBody(userItem, reasoningItem("rs_a", eastBlob), reasoningItem("rs_o", openAIBlob), reasoningItem("rs_n", nowhereBlob), callItem),
			azure: true, marks: true,
			want: requestBody(userItem, callItem),
		},
		{
			name:  "reasoning marked without a region never matches",
			body:  requestBody(userItem, reasoningItem("rs_n", nowhereBlob), callItem),
			azure: true, marks: true, region: "eastus",
			want: requestBody(userItem, callItem),
		},
		{
			name: "azure upstream with a conversation that moved between providers and regions",
			body: requestBody(userItem, reasoningItem("rs_a", eastBlob), callItem, callOutput,
				reasoningItem("rs_o", openAIBlob), callItem, callOutput, reasoningItem("rs_w", westBlob), reasoningItem("rs_a2", eastBlob)),
			azure: true, marks: true, region: "eastus",
			want: requestBody(userItem, reasoningItem("rs_a", azureBlob), callItem, callOutput,
				callItem, callOutput, reasoningItem("rs_a2", azureBlob)),
		},
		{
			name: "other upstream drops azure reasoning and keeps its own",
			body: requestBody(userItem, reasoningItem("rs_a", eastBlob), callItem, callOutput,
				reasoningItem("rs_o", openAIBlob), callItem, callOutput, reasoningItem("rs_n", nowhereBlob)),
			want: requestBody(userItem, callItem, callOutput, reasoningItem("rs_o", openAIBlob), callItem, callOutput),
		},
		{
			name:   "other upstream ignores the region argument",
			body:   requestBody(userItem, reasoningItem("rs_a", eastBlob)),
			region: "eastus",
			want:   requestBody(userItem),
		},
		{
			name: "other upstream drops a leading and a trailing azure item",
			body: requestBody(reasoningItem("rs_a", eastBlob), userItem, reasoningItem("rs_a2", westBlob)),
			want: requestBody(userItem),
		},
		{
			name: "every item dropped leaves an empty input",
			body: requestBody(reasoningItem("rs_a", eastBlob)),
			want: requestBody(),
		},
		{
			name: "other upstream leaves its own reasoning untouched",
			body: requestBody(userItem, reasoningItem("rs_o", openAIBlob), callItem, callOutput),
		},
		{
			name:  "reasoning without encrypted content is never touched (azure)",
			body:  requestBody(userItem, plainReason, storedReason, callItem),
			azure: true, marks: true, region: "eastus",
		},
		{
			name:  "reasoning without encrypted content is never touched (azure, unknown region)",
			body:  requestBody(userItem, plainReason, storedReason, callItem),
			azure: true, marks: true,
		},
		{
			name: "reasoning without encrypted content is never touched (other)",
			body: requestBody(userItem, plainReason, storedReason, callItem),
		},
		{
			name:  "empty encrypted content is not treated as foreign",
			body:  requestBody(userItem, reasoningItem("rs_e", "")),
			azure: true, marks: true,
		},
		{
			name:  "an encrypted_content field on another item type is ignored",
			body:  requestBody(`{"type":"message","role":"user","content":"x","encrypted_content":"` + eastBlob + `"}`),
			azure: true, marks: true,
		},
		{
			name:  "string input",
			body:  []byte(`{"model":"m","input":"say \"encrypted_content\""}`),
			azure: true, marks: true,
		},
		{
			name: "no input",
			body: []byte(`{"model":"m","note":"encrypted_content"}`),
		},
		{
			// Measured with gpt-6-luna and store false: OpenAI and Azure OpenAI both
			// accept a function_call, with its item id, without the reasoning item
			// that came with it.
			name: "a function call stays, id and all, when its reasoning is dropped",
			body: requestBody(userItem, reasoningItem("rs_a", eastBlob), providerCallItem, callOutput),
			want: requestBody(userItem, providerCallItem, callOutput),
		},
		{
			name:  "azure upstream that does not mark passes reasoning it did not mark",
			body:  requestBody(userItem, reasoningItem("rs_x", openAIBlob), callItem, callOutput),
			azure: true, region: "eastus",
		},
		{
			name:  "azure upstream that does not mark passes unmarked reasoning before its region is known",
			body:  requestBody(userItem, reasoningItem("rs_x", openAIBlob), callItem, callOutput),
			azure: true,
		},
		{
			name:  "azure upstream that does not mark still unmarks its own region and drops the others",
			body:  requestBody(userItem, reasoningItem("rs_a", eastBlob), reasoningItem("rs_x", openAIBlob), reasoningItem("rs_w", westBlob), reasoningItem("rs_n", nowhereBlob), callItem),
			azure: true, region: "eastus",
			want: requestBody(userItem, reasoningItem("rs_a", azureBlob), reasoningItem("rs_x", openAIBlob), callItem),
		},
		{
			name:  "azure upstream that does not mark, of unknown region, drops every marked item",
			body:  requestBody(userItem, reasoningItem("rs_a", eastBlob), reasoningItem("rs_x", openAIBlob), callItem),
			azure: true,
			want:  requestBody(userItem, reasoningItem("rs_x", openAIBlob), callItem),
		},
		{
			name: "a field name written with escapes is still found (other upstream)",
			body: bareBody(userItem, escapedReasoningItem("rs_a", eastBlob), callItem),
			want: bareBody(userItem, callItem),
		},
		{
			name:  "a field name written with escapes is still found (azure upstream, own region)",
			body:  bareBody(userItem, escapedReasoningItem("rs_a", eastBlob), callItem),
			azure: true, marks: true, region: "eastus",
			want: bareBody(userItem, escapedReasoningItem("rs_a", azureBlob), callItem),
		},
		{
			name:  "a field name written with escapes is still found (azure upstream, not its own)",
			body:  bareBody(userItem, escapedReasoningItem("rs_x", openAIBlob), callItem),
			azure: true, marks: true, region: "eastus",
			want: bareBody(userItem, callItem),
		},
		{
			name:  "a mark written with escapes is still a mark",
			body:  requestBody(userItem, reasoningItem("rs_a", escapedMark+"eastus:"+azureBlob), callItem),
			azure: true, marks: true, region: "westus",
			want: requestBody(userItem, callItem),
		},
		{
			name: "escapes elsewhere in the body change nothing",
			body: []byte(`{"model":"m","input":[{"type":"message","role":"user","content":"caf\u00e9 \u003cb\u003e"}]}`),
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			original := bytes.Clone(tc.body)
			got, changed := rewriteResponsesReasoningInput(tc.body, tc.azure, tc.region, tc.marks)
			require.Equal(t, original, tc.body, "the original body must not be modified")
			if tc.want == nil {
				require.False(t, changed)
				require.Equal(t, original, got)
				return
			}
			require.True(t, changed)
			// Byte equality, not JSON equality: nothing but the reasoning items may
			// move, or the provider's prompt cache stops matching.
			require.Equal(t, string(tc.want), string(got))
		})
	}
}

func encryptedContents(doc []byte, path string) []string {
	out := []string{}
	gjson.GetBytes(doc, path).ForEach(func(_, item gjson.Result) bool {
		if enc := item.Get("encrypted_content"); enc.Exists() {
			out = append(out, enc.Str)
		}
		return true
	})
	return out
}

// azureTranslator returns a Responses translator for the named Azure upstream.
func azureTranslator(t *testing.T, name string) *openAIToAzureOpenAITranslatorV1Responses {
	t.Helper()
	tr := NewResponsesOpenAIToAzureOpenAITranslator("2025-04-01-preview", "").(*openAIToAzureOpenAITranslatorV1Responses)
	tr.SetUpstreamName(name)
	tr.SetMarksReasoningOrigin(true)
	return tr
}

// plainAzureTranslator returns a Responses translator for the named Azure
// upstream that does not mark, which is what every Azure upstream is unless it
// is configured otherwise.
func plainAzureTranslator(t *testing.T, name string) *openAIToAzureOpenAITranslatorV1Responses {
	t.Helper()
	tr := NewResponsesOpenAIToAzureOpenAITranslator("2025-04-01-preview", "").(*openAIToAzureOpenAITranslatorV1Responses)
	tr.SetUpstreamName(name)
	return tr
}

// upstreamName returns a name no other test has taught a region to.
func upstreamName(t *testing.T) string {
	t.Helper()
	name := "ns/" + t.Name()
	t.Cleanup(func() { azureUpstreamRegions.Delete(name) })
	return name
}

// A request is translated once per attempt from the same original body. The
// first attempt may go to Azure and the retry to OpenAI, so each must rewrite
// it for itself, and neither may see what the other did.
func TestResponsesReasoning_RequestBodyPerUpstream(t *testing.T) {
	body := requestBody(userItem, reasoningItem("rs_a", eastBlob), callItem, callOutput,
		reasoningItem("rs_o", openAIBlob), callItem, callOutput, reasoningItem("rs_w", westBlob))
	original := bytes.Clone(body)
	req := &openai.ResponseRequest{Model: "gpt-6-luna"}
	east, west := upstreamName(t)+"/east", upstreamName(t)+"/west"
	t.Cleanup(func() { azureUpstreamRegions.Delete(east); azureUpstreamRegions.Delete(west) })

	t.Run("an azure upstream that has not answered yet gets no reasoning", func(t *testing.T) {
		_, got, err := azureTranslator(t, east).RequestBody(body, req, false)
		require.NoError(t, err)
		require.Empty(t, encryptedContents(got, "input"))
		require.Equal(t, string(requestBody(userItem, callItem, callOutput, callItem, callOutput)), string(got))
	})

	// Any response teaches the region, a rate-limit error as much as a success.
	_, err := azureTranslator(t, east).ResponseHeaders(map[string]string{":status": "429", azureRegionHeader: "East US"})
	require.NoError(t, err)
	_, err = azureTranslator(t, west).ResponseHeaders(westHeaders)
	require.NoError(t, err)

	t.Run("azure keeps its own region only", func(t *testing.T) {
		tr := NewResponsesOpenAIToAzureOpenAITranslator("2025-04-01-preview", "gpt-6-luna-dz").(*openAIToAzureOpenAITranslatorV1Responses)
		tr.SetUpstreamName(east)
		tr.SetMarksReasoningOrigin(true)
		headers, got, err := tr.RequestBody(body, req, false)
		require.NoError(t, err)
		require.Equal(t, "/openai/responses?api-version=2025-04-01-preview", headers[0].Value())
		require.Equal(t, contentLengthHeaderName, headers[1].Key())
		require.Equal(t, strconv.Itoa(len(got)), headers[1].Value())
		require.Equal(t, "gpt-6-luna-dz", gjson.GetBytes(got, "model").Str)
		require.Equal(t, []string{azureBlob}, encryptedContents(got, "input"))
		require.Equal(t, "rs_a", gjson.GetBytes(got, "input.1.id").Str)

		_, got, err = azureTranslator(t, west).RequestBody(body, req, false)
		require.NoError(t, err)
		require.Equal(t, []string{azureBlob}, encryptedContents(got, "input"))
		require.Equal(t, "rs_w", gjson.GetBytes(got, "input.5.id").Str)
	})

	t.Run("the retry on an openai fallback drops every azure item", func(t *testing.T) {
		headers, got, err := NewResponsesOpenAIToOpenAITranslator("v1", "").RequestBody(body, req, true)
		require.NoError(t, err)
		require.Equal(t, "/v1/responses", headers[0].Value())
		require.Equal(t, strconv.Itoa(len(got)), headers[1].Value())
		require.Equal(t, []string{openAIBlob}, encryptedContents(got, "input"))
	})

	t.Run("an unnamed azure upstream never learns a region", func(t *testing.T) {
		tr := azureTranslator(t, "")
		_, err := tr.ResponseHeaders(eastHeaders)
		require.NoError(t, err)
		_, got, err := tr.RequestBody(body, req, false)
		require.NoError(t, err)
		require.Empty(t, encryptedContents(got, "input"))
		_, stored := azureUpstreamRegions.Load("")
		require.False(t, stored)
	})

	t.Run("a response without the region header does not forget the region", func(t *testing.T) {
		_, err := azureTranslator(t, east).ResponseHeaders(map[string]string{":status": "502"})
		require.NoError(t, err)
		_, got, err := azureTranslator(t, east).RequestBody(body, req, false)
		require.NoError(t, err)
		require.Equal(t, []string{azureBlob}, encryptedContents(got, "input"))
	})

	t.Run("an azure upstream that does not mark keeps unmarked reasoning", func(t *testing.T) {
		_, got, err := plainAzureTranslator(t, east).RequestBody(body, req, false)
		require.NoError(t, err)
		require.Equal(t, []string{azureBlob, openAIBlob}, encryptedContents(got, "input"))

		unmarked := requestBody(userItem, reasoningItem("rs_x", openAIBlob), callItem)
		headers, got, err := plainAzureTranslator(t, east).RequestBody(unmarked, req, false)
		require.NoError(t, err)
		require.Nil(t, got, "a body without marks is not rewritten")
		require.Len(t, headers, 1, "only the path is set")
	})

	t.Run("nothing to rewrite leaves the body alone", func(t *testing.T) {
		plain := requestBody(userItem, reasoningItem("rs_o", openAIBlob))
		_, got, err := NewResponsesOpenAIToOpenAITranslator("v1", "").RequestBody(plain, req, false)
		require.NoError(t, err)
		require.Nil(t, got)
	})

	t.Run("input_tokens", func(t *testing.T) {
		tr := NewResponsesInputTokensOpenAIToAzureOpenAITranslator("v", "").(*openAIToAzureOpenAITranslatorV1ResponsesInputTokens)
		tr.SetUpstreamName(east)
		tr.SetMarksReasoningOrigin(true)
		_, got, err := tr.RequestBody(body, req, false)
		require.NoError(t, err)
		require.Equal(t, []string{azureBlob}, encryptedContents(got, "input"))
		plain := NewResponsesInputTokensOpenAIToAzureOpenAITranslator("v", "").(*openAIToAzureOpenAITranslatorV1ResponsesInputTokens)
		plain.SetUpstreamName(east)
		_, got, err = plain.RequestBody(body, req, false)
		require.NoError(t, err)
		require.Equal(t, []string{azureBlob, openAIBlob}, encryptedContents(got, "input"), "an upstream that does not mark keeps unmarked reasoning")
		_, got, err = NewResponsesInputTokensOpenAIToOpenAITranslator("v1", "dep").RequestBody(body, req, false)
		require.NoError(t, err)
		require.Equal(t, []string{openAIBlob}, encryptedContents(got, "input"))
		require.Equal(t, "dep", gjson.GetBytes(got, "model").Str)
	})

	require.Equal(t, original, body, "the original body must not be modified by any attempt")
}

const azureResponse = `{"id":"resp_1","object":"response","status":"completed","model":"gpt-6-luna","output":[` +
	`{"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"` + azureBlob + `"},` +
	`{"type":"reasoning","id":"rs_2","summary":[],"encrypted_content":"` + azureBlob + `2"},` +
	`{"type":"function_call","id":"fc_1","call_id":"call_1","name":"calc","arguments":"{}"}],` +
	`"usage":{"input_tokens":10,"input_tokens_details":{"cached_tokens":2},"output_tokens":5,"output_tokens_details":{"reasoning_tokens":3},"total_tokens":15}}`

func TestResponsesReasoning_AzureResponseIsMarked(t *testing.T) {
	name := upstreamName(t)
	req := &openai.ResponseRequest{Model: "gpt-6-luna"}
	azure := azureTranslator(t, name)
	_, _, err := azure.RequestBody(requestBody(userItem), req, false)
	require.NoError(t, err)
	_, err = azure.ResponseHeaders(eastHeaders)
	require.NoError(t, err)

	headers, body, usage, model, err := azure.ResponseBody(eastHeaders, strings.NewReader(azureResponse), true, nil)
	require.NoError(t, err)
	require.Equal(t, "gpt-6-luna", model)
	in, ok := usage.InputTokens()
	require.True(t, ok)
	require.Equal(t, uint32(10), in)
	require.Len(t, headers, 1)
	require.Equal(t, contentLengthHeaderName, headers[0].Key())
	require.Equal(t, strconv.Itoa(len(body)), headers[0].Value())
	require.Equal(t, []string{eastBlob, eastBlob + "2"}, encryptedContents(body, "output"))
	// Apart from the two marks the body is byte for byte what Azure sent.
	require.Equal(t, azureResponse, strings.ReplaceAll(string(body), azureReasoningOriginPrefix+"eastus:", ""))

	// The client replays the output items as input, as it received them.
	replay := requestBody(userItem, gjson.GetBytes(body, "output.0").Raw, gjson.GetBytes(body, "output.1").Raw, callItem, callOutput)

	t.Run("round trip to the same region restores what azure sent", func(t *testing.T) {
		_, got, err := azureTranslator(t, name).RequestBody(replay, req, false)
		require.NoError(t, err)
		require.Equal(t, gjson.Get(azureResponse, "output.0").Raw, gjson.GetBytes(got, "input.1").Raw)
		require.Equal(t, gjson.Get(azureResponse, "output.1").Raw, gjson.GetBytes(got, "input.2").Raw)
	})

	t.Run("round trip to another region drops it", func(t *testing.T) {
		west := azureTranslator(t, name+"/west")
		t.Cleanup(func() { azureUpstreamRegions.Delete(name + "/west") })
		_, err := west.ResponseHeaders(westHeaders)
		require.NoError(t, err)
		_, got, err := west.RequestBody(replay, req, false)
		require.NoError(t, err)
		require.Equal(t, string(requestBody(userItem, callItem, callOutput)), string(got))
	})

	t.Run("round trip to openai drops it", func(t *testing.T) {
		_, got, err := NewResponsesOpenAIToOpenAITranslator("v1", "").RequestBody(replay, req, false)
		require.NoError(t, err)
		require.Equal(t, string(requestBody(userItem, callItem, callOutput)), string(got))
	})

	t.Run("the mark follows the response's own header, not the remembered region", func(t *testing.T) {
		tr := azureTranslator(t, name) // remembered as eastus.
		_, _, err := tr.RequestBody(requestBody(userItem), req, false)
		require.NoError(t, err)
		_, body, _, _, err := tr.ResponseBody(westHeaders, strings.NewReader(azureResponse), true, nil)
		require.NoError(t, err)
		require.Equal(t, []string{westBlob, westBlob + "2"}, encryptedContents(body, "output"))
	})

	t.Run("a response that names no region is marked as decryptable nowhere", func(t *testing.T) {
		tr := azureTranslator(t, name)
		_, _, err := tr.RequestBody(requestBody(userItem), req, false)
		require.NoError(t, err)
		_, body, _, _, err := tr.ResponseBody(map[string]string{":status": "200"}, strings.NewReader(azureResponse), true, nil)
		require.NoError(t, err)
		require.Equal(t, []string{nowhereBlob, nowhereBlob + "2"}, encryptedContents(body, "output"))
		for _, upstream := range []OpenAIResponsesTranslator{azureTranslator(t, name), NewResponsesOpenAIToOpenAITranslator("v1", "")} {
			_, got, err := upstream.RequestBody(requestBody(userItem, gjson.GetBytes(body, "output.0").Raw), req, false)
			require.NoError(t, err)
			require.Equal(t, string(requestBody(userItem)), string(got))
		}
	})

	t.Run("an upstream that does not mark returns what azure sent", func(t *testing.T) {
		plain := plainAzureTranslator(t, name)
		_, _, err := plain.RequestBody(requestBody(userItem), req, false)
		require.NoError(t, err)
		headers, body, usage, model, err := plain.ResponseBody(eastHeaders, strings.NewReader(azureResponse), true, nil)
		require.NoError(t, err)
		require.Nil(t, body, "the body is not replaced")
		require.Empty(t, headers)
		require.Equal(t, "gpt-6-luna", model)
		in, ok := usage.InputTokens()
		require.True(t, ok)
		require.Equal(t, uint32(10), in)
	})

	t.Run("a field name written with escapes is still marked", func(t *testing.T) {
		tr := azureTranslator(t, name)
		_, _, err := tr.RequestBody(requestBody(userItem), req, false)
		require.NoError(t, err)
		_, body, _, _, err := tr.ResponseBody(eastHeaders, strings.NewReader(`{"model":"m","output":[`+escapedReasoningItem("rs_1", azureBlob)+`]}`), true, nil)
		require.NoError(t, err)
		require.Equal(t, []string{eastBlob}, encryptedContents(body, "output"))
	})

	t.Run("a response without encrypted reasoning is passed through", func(t *testing.T) {
		tr := azureTranslator(t, name)
		_, _, err := tr.RequestBody(requestBody(userItem), req, false)
		require.NoError(t, err)
		headers, body, _, _, err := tr.ResponseBody(eastHeaders, strings.NewReader(`{"model":"m","output":[{"type":"message","content":[]}]}`), true, nil)
		require.NoError(t, err)
		require.Nil(t, body)
		require.Empty(t, headers)
	})

	t.Run("openai responses are not marked", func(t *testing.T) {
		other := NewResponsesOpenAIToOpenAITranslator("v1", "")
		_, _, err := other.RequestBody(requestBody(userItem), req, false)
		require.NoError(t, err)
		headers, body, _, _, err := other.ResponseBody(eastHeaders, strings.NewReader(azureResponse), true, nil)
		require.NoError(t, err)
		require.Nil(t, body)
		require.Empty(t, headers)
	})
}

func azureStream(eol string) string {
	item := `{"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"` + azureBlob + `"}`
	events := []string{
		`event: response.created` + eol + `data: {"type":"response.created","response":{"id":"resp_1","model":"gpt-6-luna","output":[]}}`,
		`event: response.output_item.added` + eol + `data: {"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":""}}`,
		`event: response.output_item.done` + eol + `data:{"type":"response.output_item.done","output_index":0,"item":` + item + `}`,
		`event: response.output_text.delta` + eol + `data: {"type":"response.output_text.delta","delta":"the \"encrypted_content\" is opaque"}`,
		`event: response.completed` + eol + `data: {"type":"response.completed","response":{"id":"resp_1","model":"gpt-6-luna","output":[` + item + `,{"type":"message","content":[]}],"usage":{"input_tokens":10,"input_tokens_details":{"cached_tokens":2},"output_tokens":5,"output_tokens_details":{"reasoning_tokens":3},"total_tokens":15}}}`,
		`data: [DONE]`,
	}
	return strings.Join(events, eol+eol) + eol + eol
}

func TestResponsesReasoning_AzureStreamIsMarked(t *testing.T) {
	req := &openai.ResponseRequest{Model: "gpt-6-luna", Stream: true}
	for _, eol := range []string{"\n", "\r\n", "\r"} {
		stream := azureStream(eol)
		// The canonical "data: " form is what the gateway writes for a line it changed.
		want := strings.ReplaceAll(strings.ReplaceAll(stream, `data:{"type":"response.output_item.done"`, `data: {"type":"response.output_item.done"`),
			`"encrypted_content":"`+azureBlob, `"encrypted_content":"`+eastBlob)
		require.Equal(t, 2, strings.Count(want, eastBlob))

		// Every chunk size, so that an event, a line and the blob itself are each split.
		for size := 1; size <= len(stream); size++ {
			azure := azureTranslator(t, "")
			_, _, err := azure.RequestBody(requestBody(userItem), req, false)
			require.NoError(t, err)

			var got []byte
			var inputTokens uint32
			for start := 0; start < len(stream); start += size {
				end := min(start+size, len(stream))
				_, body, usage, model, err := azure.ResponseBody(eastHeaders, strings.NewReader(stream[start:end]), end == len(stream), nil)
				require.NoError(t, err)
				require.NotNil(t, body, "every chunk must be replaced, or a partial event leaks unmarked")
				require.Equal(t, "gpt-6-luna", model)
				if in, ok := usage.InputTokens(); ok {
					inputTokens = in
				}
				got = append(got, body...)
				// Nothing is released mid-event: the output so far ends on an event boundary.
				if end < len(stream) && len(got) > 0 {
					require.True(t, bytes.HasSuffix(got, []byte(eol+eol)), "size=%d", size)
				}
			}
			require.Equal(t, want, string(got), "eol=%q size=%d", eol, size)
			// The token count is read by the translator this one wraps, which is
			// upstream's and does not read lines that end in a carriage return alone.
			if eol != "\r" {
				require.Equal(t, uint32(10), inputTokens, "size=%d", size)
			}
		}
	}

	t.Run("an upstream that does not mark passes the stream through", func(t *testing.T) {
		stream := azureStream("\n")
		plain := plainAzureTranslator(t, "")
		_, _, err := plain.RequestBody(requestBody(userItem), req, false)
		require.NoError(t, err)
		var inputTokens uint32
		for start := 0; start < len(stream); start += 7 {
			end := min(start+7, len(stream))
			headers, body, usage, _, err := plain.ResponseBody(eastHeaders, strings.NewReader(stream[start:end]), end == len(stream), nil)
			require.NoError(t, err)
			require.Nil(t, body, "no chunk is replaced")
			require.Empty(t, headers)
			if in, ok := usage.InputTokens(); ok {
				inputTokens = in
			}
		}
		require.Equal(t, uint32(10), inputTokens)
	})

	// An event far larger than a chunk must not cost its whole length in
	// output buffer on every chunk that completes nothing.
	t.Run("an event split over many chunks allocates no output until it is complete", func(t *testing.T) {
		azure := azureTranslator(t, "")
		_, _, err := azure.RequestBody(requestBody(userItem), req, false)
		require.NoError(t, err)
		event := `data: {"type":"response.output_text.delta","delta":"` + strings.Repeat("x", 64<<10) + `"}` + "\n\n"
		for start := 0; start < len(event); start += 1 << 10 {
			end := min(start+1<<10, len(event))
			_, body, _, _, err := azure.ResponseBody(eastHeaders, strings.NewReader(event[start:end]), false, nil)
			require.NoError(t, err)
			require.NotNil(t, body)
			if end < len(event) {
				require.Empty(t, body)
				require.Zero(t, cap(body), "start=%d", start)
				// Nor is it searched again from its start: the search for its
				// end has reached the last byte that is in.
				require.Equal(t, len(azure.unmarked), azure.unmarkedScan.seen, "start=%d", start)
			} else {
				require.Equal(t, event, string(body))
			}
		}
	})

	// One stream may end its lines in different ways: a blank line can be "\n"
	// after a line that ended "\r\n", and the other way round.
	t.Run("line endings mixed within one stream", func(t *testing.T) {
		for _, sep := range []string{"\n\r\n", "\r\n\n", "\r\r\n", "\n\r"} {
			stream := strings.ReplaceAll(azureStream("\n"), "\n\n", sep) + "event: last\ndata: {}\n\n"
			want := strings.ReplaceAll(strings.ReplaceAll(stream, `data:{"type":"response.output_item.done"`, `data: {"type":"response.output_item.done"`),
				`"encrypted_content":"`+azureBlob, `"encrypted_content":"`+eastBlob)
			require.Equal(t, 2, strings.Count(want, eastBlob))
			for size := 1; size <= len(stream); size++ {
				azure := azureTranslator(t, "")
				_, _, err := azure.RequestBody(requestBody(userItem), req, false)
				require.NoError(t, err)
				var got []byte
				for start := 0; start < len(stream); start += size {
					end := min(start+size, len(stream))
					_, body, _, _, err := azure.ResponseBody(eastHeaders, strings.NewReader(stream[start:end]), end == len(stream), nil)
					require.NoError(t, err)
					got = append(got, body...)
					// The reasoning never leaves without its mark, whatever has been released so far.
					require.NotContains(t, string(got), `"encrypted_content":"`+azureBlob, "sep=%q size=%d", sep, size)
				}
				require.Equal(t, want, string(got), "sep=%q size=%d", sep, size)
			}
		}
	})

	// The payload of an event is its data lines joined by a line feed, so one
	// JSON document may be spread over several of them.
	t.Run("an event whose JSON is spread over several data lines", func(t *testing.T) {
		for _, eol := range []string{"\n", "\r\n"} {
			event := "event: response.output_item.done" + eol +
				`data: {"type":"response.output_item.done",` + eol +
				`: a comment between the data lines` + eol +
				`data:"item":{"type":"reasoning","id":"rs_1",` + eol +
				`data: "encrypted_content":"` + azureBlob + `"}}` + eol + eol
			want := "event: response.output_item.done" + eol +
				`data: {"type":"response.output_item.done",` + eol +
				`: a comment between the data lines` + eol +
				`data: "item":{"type":"reasoning","id":"rs_1",` + eol +
				`data: "encrypted_content":"` + eastBlob + `"}}` + eol + eol
			for size := 1; size <= len(event); size++ {
				azure := azureTranslator(t, "")
				_, _, err := azure.RequestBody(requestBody(userItem), req, false)
				require.NoError(t, err)
				var got []byte
				for start := 0; start < len(event); start += size {
					end := min(start+size, len(event))
					_, body, _, _, err := azure.ResponseBody(eastHeaders, strings.NewReader(event[start:end]), end == len(event), nil)
					require.NoError(t, err)
					got = append(got, body...)
				}
				require.Equal(t, want, string(got), "eol=%q size=%d", eol, size)
			}
		}
	})

	t.Run("a last event without its blank line is still marked", func(t *testing.T) {
		azure := azureTranslator(t, "")
		_, _, err := azure.RequestBody(requestBody(userItem), req, false)
		require.NoError(t, err)
		last := `data: {"type":"response.output_item.done","item":{"type":"reasoning","encrypted_content":"` + azureBlob + `"}}`
		for _, tail := range []string{"", "\n", "\r"} {
			_, body, _, _, err := azure.ResponseBody(eastHeaders, strings.NewReader("data: {}\n\n"+last+tail), true, nil)
			require.NoError(t, err)
			require.Equal(t, "data: {}\n\n"+strings.Replace(last, azureBlob, eastBlob, 1)+tail, string(body), "tail=%q", tail)
		}
	})

	t.Run("a last event cut short inside its reasoning is passed on as it is", func(t *testing.T) {
		azure := azureTranslator(t, "")
		_, _, err := azure.RequestBody(requestBody(userItem), req, false)
		require.NoError(t, err)
		cut := "data: {}\n\n" + `data: {"type":"response.output_item.done","item":{"type":"reasoning","encrypted_content":"gAAAA`
		_, body, _, _, err := azure.ResponseBody(eastHeaders, strings.NewReader(cut), true, nil)
		require.NoError(t, err)
		require.Equal(t, cut, string(body))
	})

	t.Run("a truncated stream is passed on, not swallowed", func(t *testing.T) {
		azure := azureTranslator(t, "")
		_, _, err := azure.RequestBody(requestBody(userItem), req, false)
		require.NoError(t, err)
		_, body, _, _, err := azure.ResponseBody(eastHeaders, strings.NewReader("data: {\"type\":\"response.created\"}\n\ndata: {\"trunc"), true, nil)
		require.NoError(t, err)
		require.Equal(t, "data: {\"type\":\"response.created\"}\n\ndata: {\"trunc", string(body))
	})
}
