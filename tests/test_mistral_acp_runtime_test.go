//go:build unit

// sub2api-package: backend/internal/service
package service

import (
	"archive/tar"
	"bufio"
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

// mistralTUpstream replaces the shared HTTP upstream in runtime tests.
type mistralTUpstream struct {
	HTTPUpstream
	do func(*http.Request) (*http.Response, error)
}

func (u mistralTUpstream) Do(r *http.Request, _ string, _ int64, _ int) (*http.Response, error) {
	return u.do(r)
}

func mistralTSSE(status int, body string) *http.Response {
	return &http.Response{StatusCode: status, Header: http.Header{"Content-Type": {"text/event-stream"}, "X-Request-Id": {"req-1"}}, Body: io.NopCloser(strings.NewReader(body))}
}

const mistralTStream = "data: {\"id\":\"cmpl-1\",\"model\":\"mistral-small-2603\",\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n" +
	"data: {\"choices\":[{\"delta\":{\"content\":\"lo\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":3,\"prompt_tokens_details\":{\"cached_tokens\":2}}}\n\n" +
	"data: [DONE]\n\n"

// writeMistralFakeACP installs a vibe-acp stand-in that re-runs this test
// binary as TestMistralACPFakeAgent.
func writeMistralFakeACP(t *testing.T, directory, version string) string {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("the fake vibe-acp uses a shell script")
	}
	program, err := os.Executable()
	require.NoError(t, err)
	require.NoError(t, os.MkdirAll(directory, 0700))
	file := filepath.Join(directory, "vibe-acp")
	script := fmt.Sprintf("#!/bin/sh\nSUB2API_FAKE_ACP=1 SUB2API_FAKE_VERSION=%q exec %q -test.run='^TestMistralACPFakeAgent$' -- \"$@\"\n", version, program)
	require.NoError(t, os.WriteFile(file, []byte(script), 0700))
	return file
}

func newMistralTManager(t *testing.T, do func(*http.Request) (*http.Response, error)) *mistralACPManager {
	t.Helper()
	dataDir := t.TempDir()
	writeMistralFakeACP(t, filepath.Join(dataDir, "vibe-acp", "v"+mistralVibeVersion), mistralVibeVersion)
	manager, err := newMistralACPManager(context.Background(), dataDir, 2<<30, mistralTUpstream{do: do})
	require.NoError(t, err)
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		_ = manager.close(ctx)
	})
	return manager
}

func mistralTTurn(text string, tools []acpToolDef) acpTurn {
	prompt, _ := json.Marshal(map[string]string{"type": "text", "text": text})
	return acpTurn{
		requestID: "req-" + strings.NewReplacer(":", "_", " ", "_").Replace(text), model: "mistral-small-latest", thinking: "off",
		prompt: []json.RawMessage{prompt}, tools: tools, card: acpModelCard{MaxContextLength: 128000},
		configHash: "cfg", prefixHash: "prefix-1",
		account:   &Account{ID: 7, Platform: PlatformMistral, Type: AccountTypeAPIKey, Concurrency: 1},
		targetURL: "https://api.mistral.ai/v1/chat/completions", apiKey: "account-key", headers: http.Header{},
	}
}

func mistralTCollect(text *strings.Builder, calls *[]acpToolCall) acpEmitFunc {
	return func(_ context.Context, kind, value string, batch []acpToolCall) error {
		switch kind {
		case "text":
			text.WriteString(value)
		case "tools":
			*calls = batch
		}
		return nil
	}
}

func TestMistralACPFakeAgent(t *testing.T) {
	if os.Getenv("SUB2API_FAKE_ACP") != "1" {
		return
	}
	if os.Args[len(os.Args)-1] == "--version" {
		fmt.Println("vibe-acp " + os.Getenv("SUB2API_FAKE_VERSION"))
		os.Exit(0)
	}
	runMistralFakeAgent()
	os.Exit(0)
}

type mistralFakeSession struct {
	mcpURL, mcpAuth, apiBase, model string
	cancel                          chan struct{}
	once                            sync.Once
}

var mistralTOMLPattern = regexp.MustCompile(`(?m)^(api_base|active_model) = "([^"]*)"`)

func runMistralFakeAgent() {
	var mu sync.Mutex
	encoder := json.NewEncoder(os.Stdout)
	write := func(value any) {
		mu.Lock()
		defer mu.Unlock()
		_ = encoder.Encode(value)
	}
	sessions := map[string]*mistralFakeSession{}
	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 64<<10), acpMaxFrameBytes)
	for scanner.Scan() {
		var message acpRPC
		if json.Unmarshal(scanner.Bytes(), &message) != nil {
			return
		}
		var params struct {
			SessionID string `json:"sessionId"`
			ConfigID  string `json:"configId"`
			Value     string `json:"value"`
			MCP       []struct {
				URL     string `json:"url"`
				Headers []struct{ Name, Value string }
			} `json:"mcpServers"`
			Prompt []struct{ Text string } `json:"prompt"`
		}
		_ = json.Unmarshal(message.Params, &params)
		sess := sessions[params.SessionID]
		reply := acpRPC{JSONRPC: "2.0", ID: message.ID, Result: json.RawMessage(`{}`)}
		switch message.Method {
		case "":
			continue
		case "session/new":
			id := fmt.Sprintf("s-%d", len(sessions)+1)
			created := &mistralFakeSession{cancel: make(chan struct{})}
			if len(params.MCP) > 0 {
				created.mcpURL, created.mcpAuth = params.MCP[0].URL, params.MCP[0].Headers[0].Value
			}
			sessions[id] = created
			reply.Result, _ = json.Marshal(map[string]string{"sessionId": id})
		case "session/set_config_option":
			if params.ConfigID == "agent" && sess != nil {
				raw, _ := os.ReadFile(filepath.Join(os.Getenv("VIBE_HOME"), "agents", params.Value+".toml"))
				for _, match := range mistralTOMLPattern.FindAllStringSubmatch(string(raw), -1) {
					if match[1] == "api_base" {
						sess.apiBase = match[2]
					} else {
						sess.model = match[2]
					}
				}
			}
		case "session/cancel":
			if sess != nil {
				sess.once.Do(func() { close(sess.cancel) })
			}
			continue
		case "session/prompt":
			go func(id json.RawMessage, sessionID string, text string) {
				write(mistralFakePrompt(write, id, sessionID, sess, text))
			}(message.ID, params.SessionID, params.Prompt[0].Text)
			continue
		}
		write(reply)
	}
}

func mistralFakePrompt(write func(any), id json.RawMessage, sessionID string, sess *mistralFakeSession, text string) acpRPC {
	update := func(value map[string]any) {
		write(map[string]any{"jsonrpc": "2.0", "method": "session/update", "params": map[string]any{"sessionId": sessionID, "update": value}})
	}
	chunk := func(value string) {
		update(map[string]any{"sessionUpdate": "agent_message_chunk", "content": map[string]string{"type": "text", "text": value}})
	}
	done := func(stop string) acpRPC {
		result, _ := json.Marshal(map[string]string{"stopReason": stop})
		return acpRPC{JSONRPC: "2.0", ID: id, Result: result}
	}
	fail := func(message string) acpRPC {
		return acpRPC{JSONRPC: "2.0", ID: id, Error: &acpRPCError{Code: -32603, Message: message}}
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() {
		select {
		case <-sess.cancel:
			cancel()
		case <-ctx.Done():
		}
	}()
	// Vibe sends tool updates with a content array. They must not stop the turn.
	update(map[string]any{"sessionUpdate": "tool_call_update", "toolCallId": "t1", "status": "failed", "content": []any{map[string]any{"type": "content", "content": map[string]string{"type": "text", "text": "SyntaxError"}}}})
	client := &http.Client{Transport: &http.Transport{Proxy: nil}}
	if names, ok := strings.CutPrefix(text, "tool:"); ok {
		list := strings.Split(names, ",")
		results := make([]string, len(list))
		var wg sync.WaitGroup
		var callMu sync.Mutex
		cancelled := false
		for i, tool := range list {
			wg.Add(1)
			go func(idx int, name string) {
				defer wg.Done()
				payload, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": idx + 1, "method": "tools/call", "params": map[string]any{"name": name, "arguments": map[string]int{"q": idx + 1}}})
				request, _ := http.NewRequestWithContext(ctx, http.MethodPost, sess.mcpURL, bytes.NewReader(payload))
				request.Header.Set("Authorization", sess.mcpAuth)
				response, err := client.Do(request)
				if err != nil {
					callMu.Lock()
					cancelled = true
					callMu.Unlock()
					return
				}
				defer response.Body.Close()
				raw, _ := io.ReadAll(response.Body)
				results[idx] = gjson.GetBytes(raw, "result.content.0.text").String()
			}(i, tool)
		}
		wg.Wait()
		if cancelled {
			return done("cancelled")
		}
		chunk("tool result " + strings.Join(results, ","))
		return done("end_turn")
	}
	attempts := 1
	if text == "two-attempts" {
		attempts = 2
	}
	for range attempts {
		body := fmt.Sprintf(`{"model":%q,"stream":true,"messages":[{"role":"user","content":%q}],"tools":[{"type":"function","function":{"name":"bash"}}]}`, sess.model, text)
		request, _ := http.NewRequestWithContext(ctx, http.MethodPost, sess.apiBase+"/chat/completions", strings.NewReader(body))
		request.Header.Set("Authorization", "Bearer "+os.Getenv("MISTRAL_API_KEY"))
		request.Header.Set("X-Affinity", sessionID)
		response, err := client.Do(request)
		if err != nil {
			return fail(err.Error())
		}
		if response.StatusCode != http.StatusOK {
			_ = response.Body.Close()
			return fail(fmt.Sprintf("upstream status %d", response.StatusCode))
		}
		lines := bufio.NewScanner(response.Body)
		for lines.Scan() {
			data, ok := strings.CutPrefix(lines.Text(), "data: ")
			if !ok {
				continue
			}
			if data == "[DONE]" {
				// Close immediately on [DONE] before upstream EOF to reproduce the vibe-acp loopback race.
				_ = response.Body.Close()
				break
			}
			if content := gjson.Get(data, "choices.0.delta.content").String(); content != "" {
				chunk(content)
				if text == "abort-early" {
					_ = response.Body.Close()
					return done("end_turn")
				}
			}
		}
		_ = response.Body.Close()
		if lines.Err() != nil {
			return fail("stream interrupted")
		}
	}
	update(map[string]any{"sessionUpdate": "usage_update", "_meta": map[string]int{"inputTokens": 5, "outputTokens": 2}})
	return done("end_turn")
}

func TestMistralACPPoolLifecycle(t *testing.T) {
	var mu sync.Mutex
	var auth, target string
	var upstreamBody []byte
	manager := newMistralTManager(t, func(r *http.Request) (*http.Response, error) {
		body, _ := io.ReadAll(r.Body)
		mu.Lock()
		auth, target, upstreamBody = r.Header.Get("Authorization"), r.URL.String(), body
		mu.Unlock()
		return mistralTSSE(http.StatusOK, mistralTStream), nil
	})

	for round := range 2 {
		var text strings.Builder
		result, err := manager.runTurn(context.Background(), mistralTTurn(fmt.Sprintf("hello %d", round), nil), mistralTCollect(&text, nil))
		require.NoError(t, err)
		require.Equal(t, "Hello", text.String())
		require.Equal(t, "end_turn", result.stopReason)
		require.Equal(t, "stop", mistralACPFinishReason(result))
		// Physical upstream usage wins over the agent's own usage report.
		require.Equal(t, OpenAIUsage{InputTokens: 7, OutputTokens: 3, CacheReadInputTokens: 2}, result.usage)
		require.Len(t, result.attempts, 1)
		require.Equal(t, http.StatusOK, result.attempts[0].StatusCode)
		require.Equal(t, "req-1", result.requestID)
		require.Equal(t, "mistral-small-2603", result.attempts[0].ReportedModel)
	}
	mu.Lock()
	require.Equal(t, "Bearer account-key", auth)
	require.Equal(t, "https://api.mistral.ai/v1/chat/completions", target)
	require.False(t, gjson.GetBytes(upstreamBody, "tools").Exists(), "tool-less turns drop the agent's built-in tools")
	mu.Unlock()

	for _, path := range []string{"/w/unknown/v1/chat/completions", "/mcp/unknown", "/other"} {
		response, err := http.Post(manager.url+path, "application/json", strings.NewReader(`{}`))
		require.NoError(t, err)
		response.Body.Close()
		require.Contains(t, []int{http.StatusForbidden, http.StatusNotFound}, response.StatusCode, path)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	require.NoError(t, manager.close(ctx))
	entries, err := os.ReadDir(manager.root)
	require.NoError(t, err)
	for _, entry := range entries {
		require.False(t, strings.HasPrefix(entry.Name(), ".worker-"), "worker home %s survived close", entry.Name())
	}
	_, err = manager.runTurn(context.Background(), mistralTTurn("after close", nil), mistralTCollect(&strings.Builder{}, nil))
	require.ErrorIs(t, err, errACPManagerStopped)
}

func TestMistralACPEgressFailures(t *testing.T) {
	releaseUpstream := make(chan struct{})
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		switch r.URL.Path {
		case "/stall-after-done":
			w.Header().Set("X-Request-Id", "req-stall")
			_, _ = io.WriteString(w, mistralTStream)
			w.(http.Flusher).Flush()
			select {
			case <-r.Context().Done():
			case <-releaseUpstream:
			}
		case "/stall-before-done":
			w.Header().Set("X-Request-Id", "req-early")
			_, _ = io.WriteString(w, "data: {\"id\":\"cmpl-1\",\"model\":\"mistral-small-2603\",\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n")
			w.(http.Flusher).Flush()
			select {
			case <-r.Context().Done():
			case <-releaseUpstream:
			}
		case "/unterminated-done":
			w.Header().Set("X-Request-Id", "req-unterminated")
			_, _ = io.WriteString(w, strings.TrimRight(mistralTStream, "\n"))
		default:
			w.Header().Set("X-Request-Id", "req-real")
			_, _ = io.WriteString(w, mistralTStream)
		}
	}))
	defer upstream.Close()
	defer close(releaseUpstream)

	var mu sync.Mutex
	reply := mistralTSSE(http.StatusTooManyRequests, `{"message":"Rate limit exceeded","code":"1300"}`)
	realClient := &http.Client{Transport: &http.Transport{Proxy: nil}}
	defer realClient.CloseIdleConnections()
	manager := newMistralTManager(t, func(r *http.Request) (*http.Response, error) {
		if r.URL.Host == upstream.Listener.Addr().String() {
			return realClient.Do(r)
		}
		mu.Lock()
		defer mu.Unlock()
		return reply, nil
	})

	// Real http.Client.Do rejects non-empty RequestURI left by ReverseProxy.
	realTurn := mistralTTurn("via client do", nil)
	realTurn.targetURL = upstream.URL + "/v1/chat/completions"
	var text strings.Builder
	result, err := manager.runTurn(context.Background(), realTurn, mistralTCollect(&text, nil))
	require.NoError(t, err)
	require.Equal(t, "Hello", text.String())
	require.Len(t, result.attempts, 1)
	require.Equal(t, http.StatusOK, result.attempts[0].StatusCode)
	require.Equal(t, "req-real", result.requestID)

	stallTurn := mistralTTurn("stall after done", nil)
	stallTurn.targetURL = upstream.URL + "/stall-after-done"
	text.Reset()
	result, err = manager.runTurn(context.Background(), stallTurn, mistralTCollect(&text, nil))
	require.NoError(t, err)
	require.Equal(t, "Hello", text.String())
	require.Equal(t, OpenAIUsage{InputTokens: 7, OutputTokens: 3, CacheReadInputTokens: 2}, result.usage)
	require.Equal(t, "req-stall", result.requestID)
	require.Equal(t, "stop", mistralACPFinishReason(result))

	abortTurn := mistralTTurn("abort-early", nil)
	abortTurn.targetURL = upstream.URL + "/stall-before-done"
	_, err = manager.runTurn(context.Background(), abortTurn, mistralTCollect(&strings.Builder{}, nil))
	require.ErrorIs(t, err, errACPEgressAborted)
	require.False(t, errors.Is(err, context.Canceled))

	unterminatedTurn := mistralTTurn("unterminated done", nil)
	unterminatedTurn.targetURL = upstream.URL + "/unterminated-done"
	text.Reset()
	result, err = manager.runTurn(context.Background(), unterminatedTurn, mistralTCollect(&text, nil))
	require.NoError(t, err)
	require.Equal(t, "Hello", text.String())
	require.Equal(t, OpenAIUsage{InputTokens: 7, OutputTokens: 3, CacheReadInputTokens: 2}, result.usage)

	cancelCtx, cancelTurn := context.WithCancel(context.Background())
	defer cancelTurn()
	cancelReq := mistralTTurn("cancel mid-stream", nil)
	cancelReq.targetURL = upstream.URL + "/stall-before-done"
	_, err = manager.runTurn(cancelCtx, cancelReq, func(_ context.Context, kind, value string, _ []acpToolCall) error {
		if kind == "text" && value == "Hel" {
			cancelTurn()
		}
		return nil
	})
	require.ErrorIs(t, err, context.Canceled)

	result, err = manager.runTurn(context.Background(), mistralTTurn("limited", nil), mistralTCollect(&strings.Builder{}, nil))
	require.Error(t, err)
	require.Len(t, result.attempts, 1)
	require.Equal(t, http.StatusTooManyRequests, result.attempts[0].StatusCode)
	require.Contains(t, result.attempts[0].ErrorMessage, "Rate limit exceeded")
	require.False(t, result.measured())

	mu.Lock()
	reply = mistralTSSE(http.StatusOK, "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":1}}\n\n")
	mu.Unlock()
	result, err = manager.runTurn(context.Background(), mistralTTurn("truncated", nil), mistralTCollect(&strings.Builder{}, nil))
	require.ErrorIs(t, err, errACPUpstreamTruncated)
	require.Len(t, result.attempts, 1)
	require.Equal(t, http.StatusOK, result.attempts[0].StatusCode)
	require.True(t, result.measured(), "usage seen before the cut stays billable")

	body := []byte(`{"model":"m","tools":[{"type":"function","function":{"name":"bash"}},{"type":"function","function":{"name":"run_typescript"}}],"tool_choice":"auto","n":1}`)
	require.Equal(t, `{"model":"m","n":1}`, string(filterMistralEgressTools(body, false)))
	require.Equal(t, `{"model":"m","tools":[{"type":"function","function":{"name":"run_typescript"}}],"tool_choice":"auto","n":1}`, string(filterMistralEgressTools(body, true)))
	require.Equal(t, `{"model":"m"}`, string(filterMistralEgressTools([]byte(`{"model":"m"}`), true)))
}

func TestMistralACPMCPBatchAndResume(t *testing.T) {
	manager := newMistralTManager(t, func(*http.Request) (*http.Response, error) {
		return nil, errors.New("tool turns must not reach the upstream")
	})
	tools := []acpToolDef{{Name: "lookup", Description: "Find a value", InputSchema: json.RawMessage(`{"type":"object"}`)}}
	first := mistralTTurn("tool:lookup,lookup", tools)
	var calls []acpToolCall
	result, err := manager.runTurn(context.Background(), first, mistralTCollect(&strings.Builder{}, &calls))
	require.NoError(t, err)
	require.Equal(t, "tool_calls", mistralACPFinishReason(result))
	require.Len(t, calls, 2)
	require.NotEqual(t, calls[0].ID, calls[1].ID)

	manager.mu.Lock()
	parked := 0
	var mcpToken string
	for _, worker := range manager.pool {
		if worker != nil && worker.state == acpWorkerParked {
			parked++
			if sess := worker.session.Load(); sess != nil {
				mcpToken = sess.mcpToken
			}
		}
	}
	manager.mu.Unlock()
	require.Equal(t, 1, parked)
	require.NotEmpty(t, mcpToken)

	idPattern := regexp.MustCompile(`^[0-9A-Za-z]{9}$`)
	resumeResults := make(map[string]json.RawMessage, len(calls))
	for _, call := range calls {
		require.Regexp(t, idPattern, call.ID)
		require.Equal(t, "lookup", call.Name)
		require.NotContains(t, call.ID, mcpToken[:6])
		require.NotContains(t, mcpToken, call.ID)
		if gjson.GetBytes(call.Arguments, "q").Int() == 1 {
			require.JSONEq(t, `{"q":1}`, string(call.Arguments))
			resumeResults[call.ID] = json.RawMessage(`"42"`)
		} else {
			require.JSONEq(t, `{"q":2}`, string(call.Arguments))
			resumeResults[call.ID] = json.RawMessage(`"43"`)
		}
	}

	second := mistralTTurn("tool:lookup,lookup", tools)
	second.prefixHash = "prefix-2"
	second.resumePrefix = first.prefixHash
	second.resumeCalls = calls
	second.resumeResults = resumeResults
	var text strings.Builder
	resumed := false
	result, err = manager.runTurn(context.Background(), second, func(ctx context.Context, kind, value string, batch []acpToolCall) error {
		resumed = resumed || kind == "resumed"
		return mistralTCollect(&text, &calls)(ctx, kind, value, batch)
	})
	require.NoError(t, err)
	require.True(t, resumed)
	require.Equal(t, "tool result 42,43", text.String())
	require.Equal(t, "stop", mistralACPFinishReason(result))

	names := acpWireToolNames([]acpToolDef{{Name: "a.b"}, {Name: "a_b"}, {Name: strings.Repeat("x", 80)}}, 20)
	require.Len(t, names, 3)
	seen := map[string]bool{}
	for _, wire := range names {
		require.LessOrEqual(t, len(wire), 20)
		require.False(t, seen[wire], "wire names must be unique")
		seen[wire] = true
	}
	_, ok := mistralCanonicalJSON([]byte(`{"a":1} {"b":2}`))
	require.False(t, ok, "trailing JSON values are rejected")
}

func TestMistralParseACPSessionUpdateContentShapes(t *testing.T) {
	for raw, want := range map[string][2]string{
		`{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"hi"}}`:                                              {"text", "hi"},
		`{"sessionUpdate":"agent_thought_chunk","content":{"type":"text","text":"hm"}}`:                                              {"reasoning", "hm"},
		`{"sessionUpdate":"tool_call_update","toolCallId":"t1","content":[{"type":"content","content":{"type":"text","text":"x"}}]}`: {"", ""},
	} {
		update, err := parseACPSessionUpdate(json.RawMessage(`{"sessionId":"s","update":` + raw + `}`))
		require.NoError(t, err)
		require.Equal(t, want, [2]string{update.kind, update.text})
	}
}

func TestMistralACPProvisionerAndGLIBC(t *testing.T) {
	require.Equal(t, []string{"3.2.0"}, extractACPVersions("vibe-acp v3.2.0\n"))
	require.Empty(t, extractACPVersions("PASS"))
	require.True(t, acpNeedsPrivateGLIBC(errors.New("error while loading shared libraries: libz.so.1"), ""))
	require.False(t, acpNeedsPrivateGLIBC(fmt.Errorf("start: %w", os.ErrPermission), ""))

	root := t.TempDir()
	writeMistralFakeACP(t, filepath.Join(root, "v"+mistralVibeVersion), "3.1.0")
	_, err := ensureACPRuntime(context.Background(), root)
	require.ErrorContains(t, err, "version mismatch")

	archive := func(entries ...*tar.Header) *os.File {
		var buffer bytes.Buffer
		compressed := gzip.NewWriter(&buffer)
		writer := tar.NewWriter(compressed)
		for _, header := range entries {
			require.NoError(t, writer.WriteHeader(header))
			if header.Typeflag == tar.TypeReg {
				_, _ = writer.Write(make([]byte, header.Size))
			}
		}
		require.NoError(t, writer.Close())
		require.NoError(t, compressed.Close())
		file, err := os.CreateTemp(t.TempDir(), "vibe-*.tar.gz")
		require.NoError(t, err)
		_, _ = file.Write(buffer.Bytes())
		_, _ = file.Seek(0, io.SeekStart)
		t.Cleanup(func() { file.Close() })
		return file
	}
	good := archive(&tar.Header{Name: "vibe-acp", Typeflag: tar.TypeReg, Mode: 0755, Size: 4}, &tar.Header{Name: "_internal/lib.so", Typeflag: tar.TypeSymlink, Linkname: "../vibe-acp"})
	require.NoError(t, extractACPRuntime(good, 0, t.TempDir(), false))
	for _, bad := range []*tar.Header{
		{Name: "../escape", Typeflag: tar.TypeReg, Mode: 0644, Size: 1},
		{Name: "link", Typeflag: tar.TypeSymlink, Linkname: "../../etc/passwd"},
		{Name: "fifo", Typeflag: tar.TypeFifo},
	} {
		require.Error(t, extractACPRuntime(archive(bad), 0, t.TempDir(), false), bad.Name)
	}

	spec := acpArchSpecs["amd64"]
	deb := func(entries ...*tar.Header) io.Reader {
		var data bytes.Buffer
		compressed := gzip.NewWriter(&data)
		writer := tar.NewWriter(compressed)
		for _, header := range entries {
			require.NoError(t, writer.WriteHeader(header))
			if header.Typeflag == tar.TypeReg {
				_, _ = writer.Write(make([]byte, header.Size))
			}
		}
		require.NoError(t, writer.Close())
		require.NoError(t, compressed.Close())
		member := func(name string, body []byte) string {
			padding := ""
			if len(body)%2 == 1 {
				padding = "\n"
			}
			return fmt.Sprintf("%-16s%-12s%-6s%-6s%-8s%-10d`\n", name, "0", "0", "0", "644", len(body)) + string(body) + padding
		}
		return strings.NewReader("!<arch>\n" + member("debian-binary", []byte("2.0\n")) + member("data.tar.gz", data.Bytes()))
	}
	libraries := t.TempDir()
	libraryRoot, err := os.OpenRoot(libraries)
	require.NoError(t, err)
	defer libraryRoot.Close()
	var expanded int64
	require.NoError(t, extractACPGLIBC(deb(
		&tar.Header{Name: "./usr/lib/x86_64-linux-gnu/libc.so.6", Typeflag: tar.TypeReg, Mode: 0644, Size: 8},
		&tar.Header{Name: "./usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2", Typeflag: tar.TypeReg, Mode: 0755, Size: 8},
		&tar.Header{Name: "./lib/x86_64-linux-gnu/libz.so.1", Typeflag: tar.TypeSymlink, Linkname: "/usr/lib/x86_64-linux-gnu/libc.so.6"},
		&tar.Header{Name: "./usr/share/doc/readme", Typeflag: tar.TypeReg, Mode: 0644, Size: 3},
	), libraryRoot, spec, &expanded))
	require.Equal(t, int64(16), expanded)
	for _, name := range []string{"libc.so.6", "ld-linux-x86-64.so.2", "libz.so.1"} {
		_, err := os.Lstat(filepath.Join(libraries, name))
		require.NoError(t, err, name)
	}
	_, err = os.Lstat(filepath.Join(libraries, "readme"))
	require.ErrorIs(t, err, os.ErrNotExist)

	escapeRoot, err := os.OpenRoot(t.TempDir())
	require.NoError(t, err)
	defer escapeRoot.Close()
	require.ErrorContains(t, extractACPGLIBC(deb(
		&tar.Header{Name: "./usr/lib/x86_64-linux-gnu/libbad.so", Typeflag: tar.TypeSymlink, Linkname: "../../../../etc/shadow.so"},
	), escapeRoot, spec, new(int64)), "escapes")
}
