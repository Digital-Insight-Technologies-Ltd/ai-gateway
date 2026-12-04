// Copyright Envoy AI Gateway Authors
// SPDX-License-Identifier: Apache-2.0
// The full text of the Apache license is available in the LICENSE file at
// the root of the repo.

package translator

import (
	"bytes"
	"strconv"
	"strings"
	"sync"

	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"
)

// Encrypted reasoning from the Responses API only decrypts where it was
// produced: at OpenAI, or at Azure OpenAI in the Azure region of the resource
// that returned it (resources in one region share it, across subscriptions and
// across Global and DataZone deployments; two regions do not). A client that
// sets store:false and include:["reasoning.encrypted_content"] sends each
// reasoning item back on the next turn, so a conversation that moves between
// providers or regions (a weighted route, or a fallback on 429/5xx) fails with
// 400 invalid_encrypted_content, which is not retried.
//
// The blobs cannot be told apart, so the gateway marks the ones an Azure OpenAI
// upstream returns, for the upstreams that are configured to (see
// SetMarksReasoningOrigin). On the way back to the client their
// encrypted_content becomes
//
//	aigw-azure:<region>:<blob>
//
// where <region> is the x-ms-region header of that very response. On the way
// in, each translator keeps only the reasoning items its upstream can decrypt:
//
//   - Azure OpenAI upstream: an item marked with this upstream's region has the
//     mark removed and is sent on. A marked item of another region, or of any
//     region while this upstream's is not known yet, is dropped. An unmarked
//     item is dropped by an upstream that marks (it came from elsewhere) and
//     passes unchanged to one that does not.
//   - any other upstream: a marked item is dropped; unmarked items pass unchanged.
//
// An upstream that does not mark therefore behaves as it would without any of
// this, until marked content exists: only a client that has been through a
// marking upstream holds any. That matters when gateways with and without this
// code serve together, as they do while one replaces the other: a mark handed
// out by one is passed on as it is by the other, and no provider accepts it.
// Marking is for routes that only a gateway with this code can take.
//
// An upstream's region is learned from the x-ms-region header of its responses
// and kept for the life of the process, so the first request to an Azure
// upstream after start-up goes without reasoning. That errs towards dropping:
// nothing is ever sent to a provider that has not been seen to be able to
// decrypt it.
//
// Dropping a reasoning item costs that turn's hidden reasoning as context and
// nothing else: both providers accept the function_call and message items that
// followed it. Reasoning items without encrypted content are never touched.
const azureReasoningOriginPrefix = "aigw-azure:"

// azureRegionHeader is the response header in which Azure OpenAI names the
// region of the resource that answered, e.g. "East US".
const azureRegionHeader = "x-ms-region"

const (
	responsesReasoningItemType  = "reasoning"
	responsesEncryptedContent   = "encrypted_content"
	responsesInputField         = "input"
	responsesOutputField        = "output"
	responsesStreamItemField    = "item"
	responsesStreamOutputField  = "response.output"
	responsesTypeField          = "type"
	responsesStreamItemAdded    = "response.output_item.added"
	responsesStreamItemDone     = "response.output_item.done"
	responsesEncryptedContentQT = `"encrypted_content"`
)

// mayHoldEncryptedContent reports whether doc can have an encrypted_content
// field, without parsing it. JSON allows a field name to be written with
// \u escapes ("encrypted\u005fcontent"), so a document that has any is parsed.
func mayHoldEncryptedContent(doc []byte) bool {
	return bytes.Contains(doc, []byte(responsesEncryptedContentQT)) || bytes.Contains(doc, []byte(`\u`))
}

// azureUpstreamRegions maps an Azure OpenAI upstream's name to the region its
// responses last reported.
var azureUpstreamRegions sync.Map

// azureReasoningUpstream is the part of a translator that knows which Azure
// OpenAI upstream it talks to. The zero value is an upstream of unknown region
// that does not mark.
type azureReasoningUpstream struct {
	name  string
	marks bool
}

// SetMarksReasoningOrigin says whether this upstream marks the encrypted
// reasoning it returns and, in turn, refuses unmarked reasoning as not its own.
// It has no effect on an upstream that is not Azure OpenAI.
func (a *azureReasoningUpstream) SetMarksReasoningOrigin(marks bool) { a.marks = marks }

// SetUpstreamName names the upstream, so that the region its responses report
// can be remembered for later requests to it. Without a name nothing is
// remembered and every encrypted reasoning item is dropped.
func (a *azureReasoningUpstream) SetUpstreamName(name string) { a.name = name }

// region returns the region this upstream is known to be in, or "".
func (a *azureReasoningUpstream) region() string {
	if a.name == "" {
		return ""
	}
	region, _ := azureUpstreamRegions.Load(a.name)
	s, _ := region.(string)
	return s
}

// learnRegion remembers the region a response from this upstream reports.
func (a *azureReasoningUpstream) learnRegion(respHeaders map[string]string) {
	if region := azureRegionFromHeaders(respHeaders); a.name != "" && region != "" {
		azureUpstreamRegions.Store(a.name, region)
	}
}

// azureRegionFromHeaders returns the region a response names, as it is written
// in a mark: lower case without spaces ("East US" becomes "eastus"). It returns
// "" when the header is missing or is not a plain region name.
func azureRegionFromHeaders(respHeaders map[string]string) string {
	var region strings.Builder
	for _, r := range strings.ToLower(respHeaders[azureRegionHeader]) {
		switch {
		case r == ' ':
		case (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9'):
			region.WriteRune(r)
		default:
			return ""
		}
	}
	return region.String()
}

// cutAzureReasoningMark splits marked encrypted content into the region it was
// marked with and the provider's own blob. marked is false for content that
// carries no mark. A mark without a region is still a mark.
func cutAzureReasoningMark(encrypted string) (region, blob string, marked bool) {
	rest, ok := strings.CutPrefix(encrypted, azureReasoningOriginPrefix)
	if !ok {
		return "", encrypted, false
	}
	region, blob, _ = strings.Cut(rest, ":")
	return region, blob, true
}

// rewriteResponsesReasoningInput returns body with its input reasoning items
// rewritten for the upstream, and whether anything changed. azureRegion is the
// region of an Azure OpenAI upstream, "" when it is not known yet, and
// azureMarks whether that upstream marks; both are unused for any other
// upstream. body is never modified, and it is returned as is when there is
// nothing to rewrite or it cannot be rewritten.
func rewriteResponsesReasoningInput(body []byte, azureUpstream bool, azureRegion string, azureMarks bool) ([]byte, bool) {
	if !mayHoldEncryptedContent(body) {
		return body, false
	}
	input := gjson.GetBytes(body, responsesInputField)
	if !input.IsArray() {
		return body, false
	}

	var (
		items   bytes.Buffer
		kept    int
		changed bool
		failed  bool
	)
	items.Grow(len(input.Raw))
	items.WriteByte('[')
	input.ForEach(func(_, item gjson.Result) bool {
		raw := item.Raw
		if enc, ok := encryptedReasoning(item); ok {
			region, blob, marked := cutAzureReasoningMark(enc)
			switch {
			case !marked && (!azureUpstream || !azureMarks):
				// Not marked, and not going to an upstream that would have
				// marked it had it been its own.
			case azureUpstream && marked && region != "" && region == azureRegion:
				unmarked, err := sjson.Set(raw, responsesEncryptedContent, blob)
				if err != nil {
					failed = true
					return false
				}
				raw, changed = unmarked, true
			default:
				// This upstream cannot decrypt it, or is not known to be able to.
				changed = true
				return true
			}
		}
		if kept > 0 {
			items.WriteByte(',')
		}
		items.WriteString(raw)
		kept++
		return true
	})
	if failed || !changed {
		return body, false
	}
	items.WriteByte(']')

	out, err := sjson.SetRawBytesOptions(body, responsesInputField, items.Bytes(), sjsonOptions)
	if err != nil {
		return body, false
	}
	return out, true
}

// encryptedReasoning returns the encrypted content of a reasoning item, and
// false for any other item or a reasoning item without encrypted content.
func encryptedReasoning(item gjson.Result) (string, bool) {
	if item.Get(responsesTypeField).Str != responsesReasoningItemType {
		return "", false
	}
	enc := item.Get(responsesEncryptedContent)
	if enc.Type != gjson.String || enc.Str == "" {
		return "", false
	}
	return enc.Str, true
}

// markAzureReasoningItem marks the reasoning item at path in doc as produced by
// Azure OpenAI in region. An empty region still marks the item, as one that no
// upstream is known to decrypt. doc is never modified; it is returned as is
// when the item is not encrypted reasoning or is already marked.
func markAzureReasoningItem(doc []byte, path, region string) ([]byte, bool) {
	enc, ok := encryptedReasoning(gjson.GetBytes(doc, path))
	if !ok || strings.HasPrefix(enc, azureReasoningOriginPrefix) {
		return doc, false
	}
	out, err := sjson.SetBytesOptions(doc, path+"."+responsesEncryptedContent, azureReasoningOriginPrefix+region+":"+enc, sjsonOptions)
	if err != nil {
		return doc, false
	}
	return out, true
}

// markAzureReasoningItems marks every reasoning item of the array at path.
func markAzureReasoningItems(doc []byte, path, region string) ([]byte, bool) {
	if !mayHoldEncryptedContent(doc) {
		return doc, false
	}
	items := gjson.GetBytes(doc, path)
	if !items.IsArray() {
		return doc, false
	}
	n := int(items.Get("#").Int())
	changed := false
	for i := range n {
		var ok bool
		if doc, ok = markAzureReasoningItem(doc, path+"."+strconv.Itoa(i), region); ok {
			changed = true
		}
	}
	return doc, changed
}

// markAzureReasoningSSEEvent marks the reasoning items one server-sent event
// carries. event is a complete event including its terminating blank line, or
// what is left of the stream when it ends without one. Line endings and every
// byte outside the data lines are preserved.
//
// The payload of an event is its data lines joined by a line feed, so an event
// whose JSON is spread over several data lines is marked as one document and
// written back on the lines it came from.
func markAzureReasoningSSEEvent(event []byte, region string) []byte {
	if !mayHoldEncryptedContent(event) {
		return event
	}
	// A data line of event: [start, end) with its terminator, the value in
	// [value, contentEnd).
	type dataLine struct{ start, value, contentEnd, end int }
	var lines []dataLine
	for pos := 0; pos < len(event); {
		n, term, ok := sseLine(event[pos:], true)
		if !ok {
			// The last line of a stream that ended without a line ending.
			n, term = len(event)-pos, 0
		}
		content := event[pos : pos+n-term]
		if value, isData := cutSSEDataPrefix(content); isData {
			lines = append(lines, dataLine{pos, pos + len(content) - len(value), pos + n - term, pos + n})
		}
		pos += n
	}
	if len(lines) == 0 {
		return event
	}
	payload := event[lines[0].value:lines[0].contentEnd]
	if len(lines) > 1 {
		payload = nil
		for i, l := range lines {
			if i > 0 {
				payload = append(payload, '\n')
			}
			payload = append(payload, event[l.value:l.contentEnd]...)
		}
	}
	marked, changed := markAzureReasoningStreamEvent(payload, region)
	if !changed {
		return event
	}
	// Marking changes the inside of one JSON string, so the document still has
	// one part per data line. Were it not so, the line feeds, which in JSON can
	// only stand between tokens, become spaces and the document goes on the
	// first data line.
	parts := bytes.Split(marked, []byte("\n"))
	if len(parts) != len(lines) {
		parts = make([][]byte, len(lines))
		parts[0] = bytes.ReplaceAll(marked, []byte("\n"), []byte(" "))
	}
	out := make([]byte, 0, len(event)+len(marked)-len(payload)+len(lines))
	prev := 0
	for i, l := range lines {
		out = append(out, event[prev:l.start]...)
		out = append(out, sseDataPrefixSpace...)
		out = append(out, parts[i]...)
		out = append(out, event[l.contentEnd:l.end]...)
		prev = l.end
	}
	return append(out, event[prev:]...)
}

// markAzureReasoningStreamEvent marks the reasoning items in the JSON payload of
// one Responses stream event: the item of an output_item event, or the output
// of the response snapshot the lifecycle events carry.
func markAzureReasoningStreamEvent(data []byte, region string) ([]byte, bool) {
	switch gjson.GetBytes(data, responsesTypeField).Str {
	case responsesStreamItemAdded, responsesStreamItemDone:
		return markAzureReasoningItem(data, responsesStreamItemField, region)
	default:
		return markAzureReasoningItems(data, responsesStreamOutputField, region)
	}
}

// sseLine returns the length of the first line of b with its line ending, and
// the length of that ending: a line feed, a carriage return, or the two
// together, any of which may end a line of one stream. ok is false when b does
// not hold a whole line: it has no line ending, or it ends in a carriage return
// that the next bytes may complete to a pair, unless final says none will come.
func sseLine(b []byte, final bool) (n, ending int, ok bool) {
	i := bytes.IndexAny(b, "\r\n")
	switch {
	case i < 0:
		return 0, 0, false
	case b[i] == '\n':
		return i + 1, 1, true
	case i+1 < len(b) && b[i+1] == '\n':
		return i + 2, 2, true
	case i+1 < len(b) || final:
		return i + 1, 1, true
	default:
		return 0, 0, false
	}
}

// sseEventScan finds the end of the first server-sent event in a buffer that
// grows between calls, and remembers how far it has looked, so that an event
// arriving in many chunks is searched once and not again from its start on
// every chunk.
type sseEventScan struct {
	// line is where the line being read starts: every line before it is whole
	// and not blank.
	line int
	// seen is how far the buffer has been searched for a line ending.
	seen int
}

// end returns the index just past the first complete event in buffer,
// including the blank line that ends it, or -1 when there is none yet. buffer
// must be the one of the last call that returned -1 with more bytes appended,
// or, after a call that returned an index, what follows that index. final says
// that no more bytes will follow.
func (s *sseEventScan) end(buffer []byte, final bool) int {
	for {
		i := bytes.IndexAny(buffer[s.seen:], "\r\n")
		if i < 0 {
			s.seen = len(buffer)
			return -1
		}
		i += s.seen
		ending := 1
		switch {
		case buffer[i] == '\n':
		case i+1 < len(buffer):
			if buffer[i+1] == '\n' {
				ending = 2
			}
		case !final:
			// A carriage return at the very end may be half of a pair: it is
			// looked at again when more bytes are in.
			s.seen = i
			return -1
		}
		blank := i == s.line
		s.line, s.seen = i+ending, i+ending
		if blank {
			end := s.line
			*s = sseEventScan{}
			return end
		}
	}
}
