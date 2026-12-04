// Copyright Envoy AI Gateway Authors
// SPDX-License-Identifier: Apache-2.0
// The full text of the Apache license is available in the LICENSE file at
// the root of the repo.

package translator

import (
	"bytes"
	"fmt"
	"io"
	"strconv"
	"strings"

	"github.com/envoyproxy/ai-gateway/internal/apischema/openai"
	"github.com/envoyproxy/ai-gateway/internal/internalapi"
	"github.com/envoyproxy/ai-gateway/internal/metrics"
	"github.com/envoyproxy/ai-gateway/internal/tracing/tracingapi"
)

// NewChatCompletionOpenAIToAzureOpenAITranslator implements [Factory] for OpenAI to Azure OpenAI translations.
// Except RequestBody method requires modification to satisfy Microsoft Azure OpenAI spec
// https://learn.microsoft.com/en-us/azure/ai-services/openai/reference#chat-completions, other interface methods
// are identical to NewChatCompletionOpenAIToOpenAITranslator's interface implementations.
func NewChatCompletionOpenAIToAzureOpenAITranslator(apiVersion string, modelNameOverride internalapi.ModelNameOverride) OpenAIChatCompletionTranslator {
	return &openAIToAzureOpenAITranslatorV1ChatCompletion{
		apiVersion: apiVersion,
		openAIToOpenAITranslatorV1ChatCompletion: openAIToOpenAITranslatorV1ChatCompletion{
			modelNameOverride: modelNameOverride,
		},
	}
}

// NewResponsesOpenAIToAzureOpenAITranslator implements [Factory] for OpenAI to Azure OpenAI translation
// for responses.
func NewResponsesOpenAIToAzureOpenAITranslator(apiVersion string, modelNameOverride internalapi.ModelNameOverride) OpenAIResponsesTranslator {
	return &openAIToAzureOpenAITranslatorV1Responses{
		apiVersion: apiVersion,
		openAIToOpenAITranslatorV1Responses: openAIToOpenAITranslatorV1Responses{
			modelNameOverride: modelNameOverride,
			azureUpstream:     true,
		},
	}
}

// openAIToAzureOpenAITranslatorV1ChatCompletion adapts OpenAI requests for Azure OpenAI Service.
// Azure ignores the model field in the request body, using deployment name from the URI path instead:
// https://learn.microsoft.com/en-us/azure/ai-foundry/openai/reference#chat-completions
type openAIToAzureOpenAITranslatorV1ChatCompletion struct {
	apiVersion string
	openAIToOpenAITranslatorV1ChatCompletion
}

func (o *openAIToAzureOpenAITranslatorV1ChatCompletion) RequestBody(raw []byte, req *openai.ChatCompletionRequest, forceBodyMutation bool) (
	newHeaders []internalapi.Header, newBody []byte, err error,
) {
	modelName := req.Model
	if o.modelNameOverride != "" {
		// If modelName is set we override the model to be used for the request.
		modelName = o.modelNameOverride
	}
	// Ensure the response includes a model. This is set to accommodate test or
	// misimplemented backends.
	o.requestModel = modelName

	// Azure OpenAI uses a {deployment-id} that may match the deployed model's name.
	// We use the routed model as the deployment, stored in the path.
	pathTemplate := "/openai/deployments/%s/chat/completions?api-version=%s"
	newHeaders = []internalapi.Header{{pathHeaderName, fmt.Sprintf(pathTemplate, modelName, o.apiVersion)}}
	if req.Stream {
		o.stream = true
	}

	// On retry, the path might have changed to a different provider. So, this will ensure that the path is always set to OpenAI.
	if forceBodyMutation {
		newHeaders = append(newHeaders, internalapi.Header{contentLengthHeaderName, strconv.Itoa(len(raw))})
	}
	return
}

// openAIToAzureOpenAITranslatorV1Responses adapts OpenAI Responses requests for Azure OpenAI Service.
type openAIToAzureOpenAITranslatorV1Responses struct {
	apiVersion string
	openAIToOpenAITranslatorV1Responses
	// unmarked holds the bytes of a streamed event that is not yet complete,
	// and unmarkedScan how far they have been searched for its end.
	unmarked     []byte
	unmarkedScan sseEventScan
}

// RequestBody implements [OpenAIResponsesTranslator.RequestBody].
func (o *openAIToAzureOpenAITranslatorV1Responses) RequestBody(raw []byte, req *openai.ResponseRequest, forceBodyMutation bool) (
	newHeaders []internalapi.Header, newBody []byte, err error,
) {
	newHeaders, newBody, err = o.openAIToOpenAITranslatorV1Responses.RequestBody(raw, req, forceBodyMutation)
	if err != nil {
		return nil, nil, err
	}

	path := newHeaders[0].Value()
	if path == "" {
		path = "/openai/responses"
	}
	newHeaders[0] = internalapi.Header{pathHeaderName, appendAzureOpenAIAPIVersion(path, o.apiVersion)}
	return
}

// ResponseHeaders implements [OpenAIResponsesTranslator.ResponseHeaders]. Every
// response, an error included, says which region this upstream is in.
func (o *openAIToAzureOpenAITranslatorV1Responses) ResponseHeaders(respHeaders map[string]string) ([]internalapi.Header, error) {
	o.learnRegion(respHeaders)
	return o.openAIToOpenAITranslatorV1Responses.ResponseHeaders(respHeaders)
}

// ResponseBody implements [OpenAIResponsesTranslator.ResponseBody]. For an
// upstream that marks, it marks the encrypted reasoning Azure OpenAI returns so
// that later requests carrying it can be matched to the provider that is able
// to decrypt it: see azureReasoningOriginPrefix.
func (o *openAIToAzureOpenAITranslatorV1Responses) ResponseBody(respHeaders map[string]string, body io.Reader, endOfStream bool, span tracingapi.ResponsesSpan) (
	newHeaders []internalapi.Header, newBody []byte, tokenUsage metrics.TokenUsage, responseModel string, err error,
) {
	if !o.marks {
		return o.openAIToOpenAITranslatorV1Responses.ResponseBody(respHeaders, body, endOfStream, span)
	}
	raw, err := io.ReadAll(body)
	if err != nil {
		return nil, nil, tokenUsage, "", fmt.Errorf("failed to read body: %w", err)
	}
	newHeaders, _, tokenUsage, responseModel, err = o.openAIToOpenAITranslatorV1Responses.ResponseBody(respHeaders, bytes.NewReader(raw), endOfStream, span)
	if err != nil {
		return nil, nil, tokenUsage, responseModel, err
	}
	// The mark names the region this response reports, not the one remembered
	// for the upstream: the response is the authority on where it was encrypted.
	region := azureRegionFromHeaders(respHeaders)
	if o.stream {
		// Always replace the chunk: an event may be split across chunks, and a
		// partial event must not reach the client before it has been marked.
		return newHeaders, o.markStreamedChunk(raw, endOfStream, region), tokenUsage, responseModel, nil
	}
	if marked, changed := markAzureReasoningItems(raw, responsesOutputField, region); changed {
		newBody = marked
		newHeaders = append(newHeaders, internalapi.Header{contentLengthHeaderName, strconv.Itoa(len(newBody))})
	}
	return
}

// markStreamedChunk returns the complete events available after chunk, with
// their reasoning items marked, and keeps an unfinished trailing event for the
// next call. The result is never nil, so that it replaces the upstream chunk.
func (o *openAIToAzureOpenAITranslatorV1Responses) markStreamedChunk(chunk []byte, endOfStream bool, region string) []byte {
	o.unmarked = append(o.unmarked, chunk...)
	// Empty, not sized to the buffer: an event that arrives in many chunks would
	// otherwise allocate its whole length on every one of them for no output.
	out := []byte{}
	consumed := 0
	for {
		end := o.unmarkedScan.end(o.unmarked[consumed:], endOfStream)
		if end < 0 {
			break
		}
		out = append(out, markAzureReasoningSSEEvent(o.unmarked[consumed:consumed+end], region)...)
		consumed += end
	}
	if endOfStream {
		// What is left has no blank line after it. It is marked like any event
		// all the same, since a client may read it: a reasoning item that can
		// be read in it gets its mark, and the rest is passed on as it is.
		rest := o.unmarked[consumed:]
		o.unmarked, o.unmarkedScan = nil, sseEventScan{}
		if len(rest) > 0 {
			out = append(out, markAzureReasoningSSEEvent(rest, region)...)
		}
		return out
	}
	o.unmarked = append(o.unmarked[:0], o.unmarked[consumed:]...)
	return out
}

func appendAzureOpenAIAPIVersion(path, apiVersion string) string {
	separator := "?"
	if strings.Contains(path, "?") && !strings.HasSuffix(path, "?") && !strings.HasSuffix(path, "&") {
		separator = "&"
	} else if strings.HasSuffix(path, "?") || strings.HasSuffix(path, "&") {
		separator = ""
	}
	return path + separator + "api-version=" + apiVersion
}
