//go:build unit

// sub2api-package: backend/internal/service
package service

import (
	"archive/tar"
	"archive/zip"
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
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/Wei-Shaw/sub2api/internal/pkg/logger"
	"github.com/klauspost/compress/zstd"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

func mistralTSSE(status int, body string) *http.Response {
	return &http.Response{StatusCode: status, Header: http.Header{"Content-Type": {"text/event-stream"}, "X-Request-Id": {"req-1"}}, Body: io.NopCloser(strings.NewReader(body))}
}

const mistralTStream = "data: {\"id\":\"cmpl-1\",\"model\":\"mistral-small-2603\",\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n" +
	"data: {\"choices\":[{\"delta\":{\"content\":\"lo\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":3,\"prompt_tokens_details\":{\"cached_tokens\":2}}}\n\n" +
	"data: [DONE]\n\n"

// mistralFakeACPScript returns a vibe-acp shell stand-in that re-runs this
// test binary as TestMistralACPFakeAgent with extra environment assignments.
func mistralFakeACPScript(t *testing.T, version string, extraEnv ...string) string {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("the fake vibe-acp uses a shell script")
	}
	program, err := os.Executable()
	require.NoError(t, err)
	prefix := "SUB2API_FAKE_ACP=1 SUB2API_FAKE_VERSION=" + acpShellQuote(version)
	for _, entry := range extraEnv {
		prefix += " " + entry
	}
	return "#!/bin/sh\n" + prefix + " exec " + acpShellQuote(program) + " -test.run='^TestMistralACPFakeAgent$' -- \"$@\"\n"
}

// writeMistralFakeACP installs the fake vibe-acp script in directory.
func writeMistralFakeACP(t *testing.T, directory, version string, extraEnv ...string) string {
	t.Helper()
	script := mistralFakeACPScript(t, version, extraEnv...)
	require.NoError(t, os.MkdirAll(directory, 0700))
	file := filepath.Join(directory, "vibe-acp")
	require.NoError(t, os.WriteFile(file, []byte(script), 0700))
	return file
}

func newACPGateway(t *testing.T, do func(*http.Request) (*http.Response, error), extraEnv ...string) (*OpenAIGatewayService, string) {
	t.Helper()
	t.Setenv("PATH", t.TempDir())
	cfg, root := newACPTestConfig(t)
	env := []string{
		"SUB2API_FAKE_VERSION_COUNT=" + acpShellQuote(filepath.Join(root, "versions")),
		"SUB2API_FAKE_WORKER_COUNT=" + acpShellQuote(filepath.Join(root, "workers")),
		"SUB2API_FAKE_MCP_TOKEN_FILE=" + acpShellQuote(filepath.Join(root, "token")),
		"SUB2API_FAKE_WIRE=" + acpShellQuote(filepath.Join(root, "wire")),
	}
	writeMistralFakeACP(t, filepath.Join(root, "v3.2.0"), "3.2.0", append(env, extraEnv...)...)
	svc := &OpenAIGatewayService{cfg: cfg, httpUpstream: &mistralSvcUpstream{respond: func(_ int, r *http.Request) (*http.Response, error) { return do(r) }}}
	t.Cleanup(svc.closeMistralRuntime)
	return svc, root
}

func acpChat(text string, stream bool) string {
	return fmt.Sprintf(`{"model":"mistral-small-latest","stream":%t,"messages":[{"role":"user","content":%q}]}`, stream, text)
}

func acpSend(ctx context.Context, svc *OpenAIGatewayService, target, body string) (status int, raw []byte, result *OpenAIForwardResult, err error) {
	account := mistralSvcAccount("vibe_acp", nil)
	c := mistralSvcContext(body)
	ctx, finish := svc.beginMistralForward(ctx, c, account, time.Now(), "mistral-small-latest", &result, &err)
	defer finish()
	resp, err := svc.sendMistralCCUpstreamRequest(ctx, c, account, target, []byte(body), gjson.Get(body, "stream").Bool(), "account-key", "", nil)
	if err != nil {
		return 0, nil, nil, err
	}
	defer resp.Body.Close()
	raw, err = io.ReadAll(resp.Body)
	return resp.StatusCode, raw, nil, err
}

func acpLog(env, value string) {
	if path := os.Getenv(env); path != "" {
		f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0600)
		if err != nil {
			panic(err)
		}
		_, _ = fmt.Fprintln(f, value)
		_ = f.Close()
	}
}

func acpCapture(t *testing.T, root, name string) string {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(root, name))
	require.NoError(t, err)
	return strings.TrimSpace(string(data))
}

func TestMistralACPFakeAgent(t *testing.T) {
	if os.Getenv("SUB2API_FAKE_ACP") != "1" {
		return
	}
	if os.Args[len(os.Args)-1] == "--version" {
		acpLog("SUB2API_FAKE_VERSION_COUNT", "1")
		if started := os.Getenv("SUB2API_FAKE_STARTED"); started != "" {
			// Publish the PID atomically so tests can observe process exit.
			if os.WriteFile(started+".tmp", []byte(strconv.Itoa(os.Getpid())), 0600) == nil {
				_ = os.Rename(started+".tmp", started)
			}
		}
		if waitFile := os.Getenv("SUB2API_FAKE_WAIT"); waitFile != "" {
			for {
				if _, err := os.Stat(waitFile); err == nil {
					break
				}
				time.Sleep(10 * time.Millisecond)
			}
		}
		if stderrMsg := os.Getenv("SUB2API_FAKE_STDERR"); stderrMsg != "" {
			fmt.Fprintln(os.Stderr, stderrMsg)
			os.Exit(1)
		}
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
	acpLog("SUB2API_FAKE_WORKER_COUNT", "1")
	acpLog("SUB2API_FAKE_WIRE", strconv.Itoa(os.Getpid()))
	var mu sync.Mutex
	var frames bytes.Buffer
	encoder := json.NewEncoder(&frames)
	write := func(values ...any) {
		mu.Lock()
		defer mu.Unlock()
		frames.Reset()
		for _, value := range values {
			_ = encoder.Encode(value)
		}
		_, _ = os.Stdout.Write(frames.Bytes())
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
		acpLog("SUB2API_FAKE_WIRE", message.Method)
		switch message.Method {
		case "":
			acpLog("SUB2API_FAKE_WIRE", string(scanner.Bytes()))
			continue
		case "session/new":
			if os.Getenv("SUB2API_FAKE_HANG_SESSION_NEW") == "1" {
				select {}
			}
			if os.Getenv("SUB2API_FAKE_CLOSE_STDIN_ON_NEW") == "1" {
				_ = os.Stdin.Close()
				if marker := os.Getenv("SUB2API_FAKE_STDIN_CLOSED"); marker != "" {
					if os.WriteFile(marker+".tmp", []byte("closed"), 0600) == nil {
						_ = os.Rename(marker+".tmp", marker)
					}
				}
				select {}
			}
			id := fmt.Sprintf("s-%d", len(sessions)+1)
			created := &mistralFakeSession{cancel: make(chan struct{})}
			if len(params.MCP) > 0 {
				created.mcpURL, created.mcpAuth = params.MCP[0].URL, params.MCP[0].Headers[0].Value
				acpLog("SUB2API_FAKE_MCP_TOKEN_FILE", strings.TrimPrefix(created.mcpAuth, "Bearer "))
			}
			sessions[id] = created
			reply.Result, _ = json.Marshal(map[string]string{"sessionId": id})
			if os.Getenv("SUB2API_FAKE_EARLY_PERMISSIONS") == "1" {
				permission := func(requestID int, sid string) map[string]any {
					return map[string]any{"jsonrpc": "2.0", "id": requestID, "method": "session/request_permission", "params": map[string]any{
						"sessionId": sid, "toolCall": map[string]string{"title": "run_typescript"}, "options": []map[string]string{{"kind": "allow_once", "optionId": "ok"}},
					}}
				}
				write(reply, permission(800, id), permission(801, "stale"))
				continue
			}
		case "session/set_config_option":
			if params.ConfigID == "agent" && sess != nil {
				raw, _ := os.ReadFile(filepath.Join(os.Getenv("VIBE_HOME"), "agents", params.Value+".toml"))
				for _, match := range mistralTOMLPattern.FindAllStringSubmatch(string(raw), -1) {
					if match[1] == "api_base" {
						sess.apiBase = match[2]
						base, _, _ := strings.Cut(sess.apiBase, "/w/")
						acpLog("SUB2API_FAKE_WIRE", base)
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

func mistralFakePrompt(write func(...any), id json.RawMessage, sessionID string, sess *mistralFakeSession, text string) acpRPC {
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
	switch text {
	case "hold":
		<-ctx.Done()
		return done("cancelled")
	case "shapes":
		update(map[string]any{"sessionUpdate": "agent_thought_chunk", "content": map[string]string{"type": "text", "text": "hm"}})
		chunk("hi")
		return done("end_turn")
	case "permissions":
		chunk("sent")
		return done("end_turn")
	case "secret":
		return fail("sk-mistral-secret")
	case "crash":
		if stderrMsg := os.Getenv("SUB2API_FAKE_EXIT_STDERR"); stderrMsg != "" {
			fmt.Fprintln(os.Stderr, stderrMsg)
		}
		code := 7
		if raw := os.Getenv("SUB2API_FAKE_EXIT_CODE"); raw != "" {
			if parsed, err := strconv.Atoi(raw); err == nil {
				code = parsed
			}
		}
		os.Exit(code)
	case "bad-json":
		_, _ = os.Stdout.WriteString("{malformed-json\n")
		os.Exit(0)
	case "bad-rpc-id":
		_, _ = os.Stdout.WriteString("{\"jsonrpc\":\"2.0\",\"id\":\"not-uint64\",\"result\":{}}\n")
		os.Exit(0)
	case "oversize-line":
		_, _ = os.Stdout.Write(bytes.Repeat([]byte("x"), acpMaxFrameBytes+128))
		_, _ = os.Stdout.WriteString("\n")
		os.Exit(0)
	case "unsolicited-cancel":
		return done("cancelled")
	case "keepalive-meta":
		chunk("start")
		stopFile := os.Getenv("SUB2API_FAKE_STOP_FILE")
		ticker := time.NewTicker(25 * time.Millisecond)
		defer ticker.Stop()
		tokens := 1
		for {
			select {
			case <-ctx.Done():
				return done("cancelled")
			case <-ticker.C:
				if stopFile != "" {
					if _, err := os.Stat(stopFile); err == nil {
						chunk("end")
						return done("end_turn")
					}
				}
				tokens++
				update(map[string]any{"sessionUpdate": "usage_update", "_meta": map[string]int{"inputTokens": 5, "outputTokens": tokens}})
			}
		}
	case "keepalive-stall":
		chunk("start")
		<-ctx.Done()
		return done("cancelled")
	case "emit-block-idle":
		chunk("first")
		chunk("second-blocked")
		<-ctx.Done()
		return done("cancelled")
	case "withheld-stall":
		chunk("withheld text")
		<-ctx.Done()
		return done("cancelled")
	case "overflow-blocked":
		chunk("first")
		if rel := os.Getenv("SUB2API_FAKE_RELEASE_OVERFLOW"); rel != "" {
			for {
				if _, err := os.Stat(rel); err == nil {
					break
				}
				select {
				case <-ctx.Done():
					return done("cancelled")
				case <-time.After(5 * time.Millisecond):
				}
			}
		}
		blob := strings.Repeat("Z", 128<<10)
		for range 80 {
			chunk(blob)
		}
		<-ctx.Done()
		return done("cancelled")
	}
	client := &http.Client{Transport: &http.Transport{Proxy: nil}}
	if text == "egress-custom" {
		body := fmt.Sprintf(`{"model":%q,"stream":true,"messages":[{"role":"system","content":"VIBE_SYSTEM_KEEP"},{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"bash"}},{"type":"function","function":{"name":"search_tool_functions"}},{"type":"function","function":{"name":"run_typescript"}}]}`, sess.model)
		if path := os.Getenv("SUB2API_FAKE_EGRESS_BODY"); path != "" {
			if raw, err := os.ReadFile(path); err == nil && len(raw) > 0 {
				body = string(raw)
			}
		}
		request, _ := http.NewRequestWithContext(ctx, http.MethodPost, sess.apiBase+"/chat/completions", strings.NewReader(body))
		request.Header.Set("Authorization", "Bearer "+os.Getenv("MISTRAL_API_KEY"))
		request.Header.Set("X-Affinity", sessionID)
		response, err := client.Do(request)
		if err != nil {
			return fail(err.Error())
		}
		var rawOut bytes.Buffer
		firstPath := os.Getenv("SUB2API_FAKE_EGRESS_FIRST")
		wroteFirst := false
		sc := bufio.NewScanner(response.Body)
		sc.Buffer(make([]byte, 64<<10), acpMaxFrameBytes)
		for sc.Scan() {
			line := sc.Text()
			rawOut.WriteString(line + "\n")
			if firstPath != "" && !wroteFirst && strings.HasPrefix(line, "data:") {
				wroteFirst = true
				if os.WriteFile(firstPath+".tmp", []byte(line), 0600) == nil {
					_ = os.Rename(firstPath+".tmp", firstPath)
				}
			}
		}
		readErr := sc.Err()
		_ = response.Body.Close()
		if outPath := os.Getenv("SUB2API_FAKE_EGRESS_OUT"); outPath != "" {
			if os.WriteFile(outPath+".tmp", rawOut.Bytes(), 0600) == nil {
				_ = os.Rename(outPath+".tmp", outPath)
			}
		}
		if response.StatusCode != http.StatusOK {
			return fail(fmt.Sprintf("upstream status %d", response.StatusCode))
		}
		if readErr != nil {
			return fail(readErr.Error())
		}
		chunk("egress-ok")
		return done("end_turn")
	}
	if names, ok := strings.CutPrefix(text, "tool-chain:"); ok {
		callOnce := func(idx int, name string) (string, bool) {
			payload, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": idx + 1, "method": "tools/call", "params": map[string]any{"name": name, "arguments": map[string]int{"step": idx + 1}}})
			request, _ := http.NewRequestWithContext(ctx, http.MethodPost, sess.mcpURL, bytes.NewReader(payload))
			request.Header.Set("Authorization", sess.mcpAuth)
			response, err := client.Do(request)
			if err != nil {
				return "", false
			}
			defer response.Body.Close()
			raw, _ := io.ReadAll(response.Body)
			return gjson.GetBytes(raw, "result.content.0.text").String(), true
		}
		first, ok := callOnce(0, names)
		if !ok {
			return done("cancelled")
		}
		second, ok := callOnce(1, names)
		if !ok {
			return done("cancelled")
		}
		chunk("chain " + first + "," + second)
		return done("end_turn")
	}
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
		if gate := os.Getenv("SUB2API_FAKE_RESUME_END_GATE"); gate != "" {
			for {
				if _, err := os.Stat(gate); err == nil {
					break
				}
				select {
				case <-ctx.Done():
					return done("cancelled")
				case <-time.After(5 * time.Millisecond):
				}
			}
		}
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
	svc, root := newACPGateway(t, func(r *http.Request) (*http.Response, error) {
		body, _ := io.ReadAll(r.Body)
		mu.Lock()
		auth, target, upstreamBody = r.Header.Get("Authorization"), r.URL.String(), body
		mu.Unlock()
		return mistralTSSE(http.StatusOK, mistralTStream), nil
	})

	for round := range 2 {
		status, raw, result, err := acpSend(t.Context(), svc, mistralSvcTarget, acpChat(fmt.Sprintf("hello %d", round), false))
		require.NoError(t, err)
		require.Equal(t, http.StatusOK, status)
		require.Equal(t, "Hello", gjson.GetBytes(raw, "choices.0.message.content").String())
		require.Equal(t, "stop", gjson.GetBytes(raw, "choices.0.finish_reason").String())
		require.Equal(t, int64(7), gjson.GetBytes(raw, "usage.prompt_tokens").Int())
		require.NotNil(t, result)
		require.Equal(t, OpenAIUsage{InputTokens: 7, OutputTokens: 3, CacheReadInputTokens: 2}, result.Usage)
		require.Equal(t, "req-1", result.RequestID)
		require.Equal(t, "mistral-small-2603", result.UpstreamResponseModel)
	}
	mu.Lock()
	require.Equal(t, "Bearer account-key", auth)
	require.Equal(t, "https://api.mistral.ai/v1/chat/completions", target)
	require.False(t, gjson.GetBytes(upstreamBody, "tools").Exists(), "tool-less turns drop the agent's built-in tools")
	mu.Unlock()

	// The second turn can start before the first worker finishes cleanup.
	require.Contains(t, []int{1, 2}, countACPRuns(t, filepath.Join(root, "workers")))
	wire := acpCapture(t, root, "wire") + "\n"
	require.Equal(t, 2, strings.Count(wire, "\nsession/new\n"))
	require.Equal(t, 2, strings.Count(wire, "\nsession/prompt\n"))
	base := regexp.MustCompile(`http://127\.0\.0\.1:\d+`).FindString(wire)
	require.NotEmpty(t, base)
	for path, want := range map[string]int{"/w/unknown/v1/chat/completions": 403, "/mcp/unknown": 404, "/other": 403} {
		response, err := http.Post(base+path, "application/json", strings.NewReader(`{}`))
		require.NoError(t, err)
		response.Body.Close()
		require.Equal(t, want, response.StatusCode, path)
	}
	svc.closeMistralRuntime()
	entries, err := filepath.Glob(filepath.Join(root, ".worker-*"))
	require.NoError(t, err)
	require.Empty(t, entries)
	_, _, _, err = acpSend(t.Context(), svc, mistralSvcTarget, acpChat("after close", false))
	require.Error(t, err)
}

func TestMistralACPEgressFailures(t *testing.T) {
	const accountKey = "sk-mistral-secret"
	const partial = "data: " + `{"choices":[{"delta":{"content":"partial"}}],"usage":{"prompt_tokens":4,"completion_tokens":1}}` + "\n\n"
	var hits atomic.Int32
	eof := make(chan struct{})
	releaseEOF := sync.OnceFunc(func() { close(eof) })
	t.Cleanup(releaseEOF)
	releaseUpstream := make(chan struct{})
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		switch r.URL.Path {
		case "/truncated":
			hits.Add(1)
			_, _ = io.WriteString(w, partial)
			w.(http.Flusher).Flush()
			select {
			case <-eof:
			case <-r.Context().Done():
				releaseEOF()
			case <-time.After(20 * time.Second):
				releaseEOF()
				t.Error("Timed out waiting for the client delta")
			}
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
	defer releaseEOF()

	realClient := &http.Client{Transport: &http.Transport{Proxy: nil}}
	defer realClient.CloseIdleConnections()
	svc, _ := newACPGateway(t, func(r *http.Request) (*http.Response, error) {
		if r.URL.Host == upstream.Listener.Addr().String() {
			return realClient.Do(r)
		}
		hits.Add(1)
		if strings.HasSuffix(r.URL.Path, "/limited") {
			return mistralTSSE(http.StatusTooManyRequests, `{"message":"limited `+accountKey+`","code":"1300"}`), nil
		}
		return mistralTSSE(http.StatusOK, partial), nil
	})

	for path, id := range map[string]string{"/v1/chat/completions": "req-real", "/stall-after-done": "req-stall", "/unterminated-done": "req-unterminated"} {
		status, raw, result, err := acpSend(t.Context(), svc, upstream.URL+path, acpChat("hello", false))
		require.NoError(t, err)
		require.Equal(t, http.StatusOK, status)
		require.Equal(t, "Hello", gjson.GetBytes(raw, "choices.0.message.content").String())
		require.Equal(t, "stop", gjson.GetBytes(raw, "choices.0.finish_reason").String())
		require.NotNil(t, result)
		require.Equal(t, OpenAIUsage{InputTokens: 7, OutputTokens: 3, CacheReadInputTokens: 2}, result.Usage)
		require.Equal(t, id, result.RequestID)
	}
	_, _, _, err := acpSend(t.Context(), svc, upstream.URL+"/stall-before-done", acpChat("abort-early", false))
	require.Error(t, err)
	require.False(t, errors.Is(err, context.Canceled))

	cancelCtx, cancelTurn := context.WithCancel(t.Context())
	defer cancelTurn()
	input := acpChat("cancel mid-stream", true)
	c, account := mistralSvcContext(input), mistralSvcAccount("vibe_acp", nil)
	var result *OpenAIForwardResult
	ctx, finish := svc.beginMistralForward(cancelCtx, c, account, time.Now(), "mistral-small-latest", &result, &err)
	resp, err := svc.sendMistralCCUpstreamRequest(ctx, c, account, upstream.URL+"/stall-before-done", []byte(input), true, "account-key", "", nil)
	require.NoError(t, err)
	reader := bufio.NewReader(resp.Body)
	first, err := reader.ReadString('\n')
	require.NoError(t, err)
	require.Equal(t, "Hel", gjson.Get(strings.TrimPrefix(first, "data: "), "choices.0.delta.content").String())
	cancelTurn()
	_, err = io.ReadAll(reader)
	_ = resp.Body.Close()
	finish()
	require.ErrorIs(t, err, context.Canceled)

	status, raw, result, err := acpSend(t.Context(), svc, mistralSvcTarget+"/limited", acpChat("limited", false))
	require.NoError(t, err)
	require.Equal(t, http.StatusTooManyRequests, status)
	require.Equal(t, int64(1300), gjson.GetBytes(raw, "error.code").Int())
	message := gjson.GetBytes(raw, "error.message").String()
	require.NotEmpty(t, message)
	require.NotContains(t, message, accountKey)
	require.False(t, gjson.GetBytes(raw, "error.type").Exists())
	require.Equal(t, int32(1), hits.Load())
	require.Nil(t, result)

	t.Run("truncated stream", func(t *testing.T) {
		hits.Store(0)
		ctx, cancel := context.WithTimeout(t.Context(), 20*time.Second)
		defer cancel()
		context.AfterFunc(ctx, releaseEOF)
		input := acpChat("truncated", true)
		c, account := mistralSvcContext(input), mistralSvcAccount("vibe_acp", nil)
		var result *OpenAIForwardResult
		var err error
		ctx, finish := svc.beginMistralForward(ctx, c, account, time.Now(), "mistral-small-latest", &result, &err)
		resp, err := svc.sendMistralCCUpstreamRequest(ctx, c, account, upstream.URL+"/truncated", []byte(input), true, "account-key", "", nil)
		require.NoError(t, err)
		t.Cleanup(func() { _ = resp.Body.Close() })
		require.Equal(t, http.StatusOK, resp.StatusCode)
		reader := bufio.NewReader(resp.Body)
		first, err := reader.ReadString('\n')
		require.NoError(t, err)
		require.Equal(t, "partial", gjson.Get(strings.TrimPrefix(first, "data: "), "choices.0.delta.content").String())
		releaseEOF()
		rest, err := io.ReadAll(reader)
		finish()
		require.Error(t, err)
		require.NoError(t, ctx.Err())
		require.NotContains(t, first+string(rest), "[DONE]")
		require.Equal(t, int32(1), hits.Load())
		require.NotNil(t, result)
		require.Equal(t, OpenAIUsage{InputTokens: 4, OutputTokens: 1}, result.Usage)
	})
	t.Run("truncated non-stream", func(t *testing.T) {
		hits.Store(0)
		status, _, result, err := acpSend(t.Context(), svc, mistralSvcTarget, acpChat("truncated", false))
		require.Error(t, err)
		require.Zero(t, status)
		require.Equal(t, int32(1), hits.Load())
		require.NotNil(t, result)
		require.Equal(t, OpenAIUsage{InputTokens: 4, OutputTokens: 1}, result.Usage)
	})

	body := []byte(`{"model":"m","tools":[{"type":"function","function":{"name":"bash"}},{"type":"function","function":{"name":"run_typescript"}}],"tool_choice":"auto","n":1}`)
	require.Equal(t, `{"model":"m","n":1}`, string(filterMistralEgressTools(body, false)))
	require.Equal(t, `{"model":"m","tools":[{"type":"function","function":{"name":"run_typescript"}}],"tool_choice":"auto","n":1}`, string(filterMistralEgressTools(body, true)))
	require.Equal(t, `{"model":"m"}`, string(filterMistralEgressTools([]byte(`{"model":"m"}`), true)))
}

func TestMistralACPMCPBatchAndResume(t *testing.T) {
	svc, root := newACPGateway(t, func(*http.Request) (*http.Response, error) {
		return nil, errors.New("unexpected upstream request")
	})
	const envelope = `{"model":"mistral-small-latest","tools":[{"type":"function","function":{"name":"lookup","description":"Find a value","parameters":{"type":"object"}}}],"messages":[%s]}`
	messages := `{"role":"user","content":"tool:lookup,lookup"}`
	status, raw, _, err := acpSend(t.Context(), svc, mistralSvcTarget, fmt.Sprintf(envelope, messages))
	require.NoError(t, err)
	require.Equal(t, http.StatusOK, status)
	require.Equal(t, "tool_calls", gjson.GetBytes(raw, "choices.0.finish_reason").String())
	assistant := gjson.GetBytes(raw, "choices.0.message")
	calls := assistant.Get("tool_calls").Array()
	require.Len(t, calls, 2)
	require.NotEqual(t, calls[0].Get("id").String(), calls[1].Get("id").String())
	mcpToken := acpCapture(t, root, "token")
	require.NotEmpty(t, mcpToken)
	messages += "," + assistant.Raw
	var queries []int64
	for _, call := range calls {
		id := call.Get("id").String()
		require.Regexp(t, `^[0-9A-Za-z]{9}$`, id)
		require.NotContains(t, id, mcpToken[:min(6, len(mcpToken))])
		require.NotContains(t, mcpToken, id)
		require.Equal(t, "lookup", call.Get("function.name").String())
		args := call.Get("function.arguments").String()
		q := gjson.Get(args, "q").Int()
		require.JSONEq(t, fmt.Sprintf(`{"q":%d}`, q), args)
		queries = append(queries, q)
		messages += fmt.Sprintf(`,{"role":"tool","tool_call_id":%q,"content":"%d"}`, id, 41+q)
	}
	require.ElementsMatch(t, []int64{1, 2}, queries)
	status, raw, _, err = acpSend(t.Context(), svc, mistralSvcTarget, fmt.Sprintf(envelope, messages))
	require.NoError(t, err)
	require.Equal(t, http.StatusOK, status)
	require.Equal(t, "tool result 42,43", gjson.GetBytes(raw, "choices.0.message.content").String())
	require.Equal(t, "stop", gjson.GetBytes(raw, "choices.0.finish_reason").String())
	require.Equal(t, 1, countACPRuns(t, filepath.Join(root, "workers")))
	require.Equal(t, 1, countACPRuns(t, filepath.Join(root, "versions")))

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
	svc, _ := newACPGateway(t, nil)
	status, raw, _, err := acpSend(t.Context(), svc, mistralSvcTarget, acpChat("shapes", false))
	require.NoError(t, err)
	require.Equal(t, http.StatusOK, status)
	require.Equal(t, "hi", gjson.GetBytes(raw, "choices.0.message.content").String())
	require.Equal(t, "hm", gjson.GetBytes(raw, "choices.0.message.reasoning_content").String())
}

func TestMistralACPProvisionerAndGLIBC(t *testing.T) {
	require.Equal(t, []string{"3.2.0"}, extractACPVersions("vibe-acp v3.2.0\n"))
	require.Empty(t, extractACPVersions("PASS"))
	require.True(t, acpNeedsPrivateGLIBC(errors.New("error while loading shared libraries: libz.so.1"), ""))
	require.False(t, acpNeedsPrivateGLIBC(fmt.Errorf("start: %w", os.ErrPermission), ""))

	t.Setenv("PATH", t.TempDir())
	root := t.TempDir()
	writeMistralFakeACP(t, filepath.Join(root, "v"+mistralVibeVersion), "3.1.0")
	_, err := ensureACPRuntime(context.Background(), root)
	require.Error(t, err)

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
	require.NoError(t, extractACPRuntime(good, 0, t.TempDir(), false, nil))
	for _, bad := range []*tar.Header{
		{Name: "../escape", Typeflag: tar.TypeReg, Mode: 0644, Size: 1},
		{Name: "link", Typeflag: tar.TypeSymlink, Linkname: "../../etc/passwd"},
		{Name: "fifo", Typeflag: tar.TypeFifo},
		{Name: "duplicate", Typeflag: tar.TypeLink, Linkname: "vibe-acp"},
	} {
		require.Error(t, extractACPRuntime(archive(bad), 0, t.TempDir(), false, nil), bad.Name)
	}

	const multiarch = "x86_64-linux-gnu"
	deb := func(entries ...*tar.Header) io.Reader {
		var data bytes.Buffer
		compressed, err := zstd.NewWriter(&data)
		require.NoError(t, err)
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
		return strings.NewReader("!<arch>\n" + member("debian-binary", []byte("2.0\n")) + member("data.tar.zst", data.Bytes()))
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
	), libraryRoot, multiarch, &expanded))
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
	require.Error(t, extractACPGLIBC(deb(
		&tar.Header{Name: "./usr/lib/x86_64-linux-gnu/libbad.so", Typeflag: tar.TypeSymlink, Linkname: "../../../../etc/shadow.so"},
	), escapeRoot, multiarch, new(int64)))
	_, err = escapeRoot.Lstat("libbad.so")
	require.ErrorIs(t, err, os.ErrNotExist)
}

// acpBarrierCtx signals when the caller enters a wait.
type acpBarrierCtx struct {
	context.Context
	onDone func()
}

func (c acpBarrierCtx) Done() <-chan struct{} {
	if c.onDone != nil {
		c.onDone()
	}
	return c.Context.Done()
}

type acpIOFunc func([]byte) (int, error)

func (f acpIOFunc) Read(p []byte) (int, error)  { return f(p) }
func (f acpIOFunc) Write(p []byte) (int, error) { return f(p) }

// recvACP receives one value from ch and fails the test after 30 seconds.
func recvACP[T any](t *testing.T, ch chan T, what string) T {
	t.Helper()
	select {
	case value := <-ch:
		return value
	case <-time.After(30 * time.Second):
		t.Fatalf("timed out waiting for %s", what)
		var zero T
		return zero
	}
}

// Set PATH before newACPTestConfig so cleanup stops the job before it restores PATH.
func newACPTestConfig(t *testing.T) (*config.Config, string) {
	t.Helper()
	cfg := &config.Config{Plugins: config.PluginConfig{DataDir: t.TempDir()}}
	root := mistralACPRootDir(cfg)
	t.Cleanup(func() { cancelACPTestJobs(root) })
	return cfg, root
}

func cancelACPTestJobs(root string) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	cancelACPInstall(ctx, root)
}

// newACPHold returns environment assignments that make the fake agent record
// its PID and wait in --version. Its cleanup releases the agent on every exit.
func newACPHold(t *testing.T) (env []string, waitStarted func() int, release func()) {
	t.Helper()
	directory := t.TempDir()
	started, releaseFile := filepath.Join(directory, "started"), filepath.Join(directory, "release")
	release = sync.OnceFunc(func() { _ = os.WriteFile(releaseFile, []byte("go"), 0600) })
	t.Cleanup(release)
	waitStarted = func() int {
		t.Helper()
		pid := 0
		require.Eventually(t, func() bool {
			raw, err := os.ReadFile(started)
			if err != nil {
				return false
			}
			pid, err = strconv.Atoi(string(raw))
			return err == nil
		}, 30*time.Second, 10*time.Millisecond, "fake vibe-acp did not start")
		return pid
	}
	env = []string{"SUB2API_FAKE_STARTED=" + acpShellQuote(started), "SUB2API_FAKE_WAIT=" + acpShellQuote(releaseFile)}
	return env, waitStarted, release
}

// requireACPAgentExited waits until the fake agent process is gone.
func requireACPAgentExited(t *testing.T, pid int) {
	t.Helper()
	require.Eventually(t, func() bool {
		process, err := os.FindProcess(pid)
		return err != nil || process.Signal(syscall.Signal(0)) != nil
	}, 10*time.Second, 10*time.Millisecond, "fake vibe-acp process %d is still running", pid)
}

func countACPRuns(t *testing.T, countFile string) int {
	t.Helper()
	raw, err := os.ReadFile(countFile)
	require.NoError(t, err)
	return strings.Count(string(raw), "1\n")
}

func expectedACPReleasePath(t *testing.T) string {
	t.Helper()
	require.True(t, acpSupported())
	arch := "x86_64"
	if runtime.GOARCH == "arm64" {
		arch = "aarch64"
	}
	ext := ".tar.gz"
	if runtime.GOOS == "windows" {
		ext = ".zip"
	}
	return "/v3.2.0/vibe-acp-" + runtime.GOOS + "-" + arch + "-3.2.0" + ext
}

// replaceSameMetaACP atomically replaces target with a different file having
// the exact same byte length and modification time as target.
func replaceSameMetaACP(t *testing.T, target, newContent string) {
	t.Helper()
	origInfo, err := acpStatFile(target)
	require.NoError(t, err)
	require.Equal(t, int(origInfo.Size()), len(newContent), "replacement must match original byte length")
	tmp, err := os.CreateTemp(filepath.Dir(target), ".replace-*")
	require.NoError(t, err)
	_, err = tmp.WriteString(newContent)
	require.NoError(t, err)
	require.NoError(t, tmp.Close())
	require.NoError(t, os.Chmod(tmp.Name(), 0700))
	require.NoError(t, os.Chtimes(tmp.Name(), origInfo.ModTime(), origInfo.ModTime()))
	require.NoError(t, os.Rename(tmp.Name(), target))
	newInfo, err := acpStatFile(target)
	require.NoError(t, err)
	require.Equal(t, origInfo.Size(), newInfo.Size())
	require.True(t, origInfo.ModTime().Equal(newInfo.ModTime()))
	require.False(t, os.SameFile(origInfo, newInfo), "replacement must be a distinct inode")
}

// buildACPArchive returns a release .tar.gz with one regular file.
func buildACPArchive(t *testing.T, name, content string) []byte {
	t.Helper()
	var buffer bytes.Buffer
	compressed := gzip.NewWriter(&buffer)
	writer := tar.NewWriter(compressed)
	require.NoError(t, writer.WriteHeader(&tar.Header{Name: name, Typeflag: tar.TypeReg, Mode: 0755, Size: int64(len(content))}))
	_, err := writer.Write([]byte(content))
	require.NoError(t, err)
	require.NoError(t, writer.Close())
	require.NoError(t, compressed.Close())
	return buffer.Bytes()
}

func buildFakeACPArchive(t *testing.T, version string, extraEnv ...string) []byte {
	t.Helper()
	return buildACPArchive(t, "vibe-acp", mistralFakeACPScript(t, version, extraEnv...))
}

func writeACPTempFile(t *testing.T, data []byte, pattern string) *os.File {
	t.Helper()
	file, err := os.CreateTemp(t.TempDir(), pattern)
	require.NoError(t, err)
	t.Cleanup(func() { _ = file.Close() })
	_, err = file.Write(data)
	require.NoError(t, err)
	_, err = file.Seek(0, io.SeekStart)
	require.NoError(t, err)
	return file
}

type acpReleaseTransport func(*http.Request) (*http.Response, error)

func (f acpReleaseTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

// Keep the release request on loopback and check the complete GitHub path.
func serveACPRelease(t *testing.T, handler func(http.ResponseWriter, *http.Request)) *atomic.Int32 {
	t.Helper()
	wantPath := expectedACPReleasePath(t)
	var requests atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		if r.URL.Path != wantPath {
			http.Error(w, "unexpected path: "+r.URL.Path, http.StatusBadRequest)
			return
		}
		handler(w, r)
	}))
	previous := http.DefaultTransport
	transport := &http.Transport{}
	http.DefaultTransport = acpReleaseTransport(func(req *http.Request) (*http.Response, error) {
		switch req.URL.Hostname() {
		case "127.0.0.1", "::1", "localhost":
			return transport.RoundTrip(req)
		}
		path, ok := strings.CutPrefix(req.URL.Path, "/mistralai/mistral-vibe/releases/download")
		if req.URL.Scheme != "https" || req.URL.Host != "github.com" || !ok || path != wantPath {
			return nil, fmt.Errorf("unexpected release request: %s", req.URL)
		}
		local := req.Clone(req.Context())
		local.URL.Scheme, local.URL.Host, local.URL.Path = "http", server.Listener.Addr().String(), path
		local.Host, local.URL.RawPath = local.URL.Host, ""
		return transport.RoundTrip(local)
	})
	t.Cleanup(func() {
		http.DefaultTransport = previous
		transport.CloseIdleConnections()
		server.Close()
	})
	return &requests
}

func serveFakeACPRelease(t *testing.T, version string) *atomic.Int32 {
	t.Helper()
	payload := buildFakeACPArchive(t, version)
	return serveACPRelease(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write(payload)
	})
}

func waitACPInstallStatus(t *testing.T, cfg *config.Config, limit time.Duration) MistralACPInstallStatus {
	t.Helper()
	deadline := time.Now().Add(limit)
	for time.Now().Before(deadline) {
		status := GetMistralACPInstallStatus(cfg)
		if status.Status != "downloading" && status.Status != "extracting" && status.Status != "installing_glibc" && status.Status != "verifying" {
			return status
		}
		time.Sleep(25 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for terminal ACP install status after %s", limit)
	return MistralACPInstallStatus{}
}

func TestMistralACPInstallStatusMarkerAndDeletion(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	cfg, root := newACPTestConfig(t)
	require.Equal(t, "not_installed", GetMistralACPInstallStatus(cfg).Status)

	// GET must not run the unverified binary.
	count := filepath.Join(t.TempDir(), "runs")
	writeMistralFakeACP(t, filepath.Join(root, "v3.2.0"), "3.2.0", "SUB2API_FAKE_VERSION_COUNT="+acpShellQuote(count))
	for range 3 {
		require.Equal(t, "not_installed", GetMistralACPInstallStatus(cfg).Status)
	}
	require.NoFileExists(t, count)
	require.NoFileExists(t, filepath.Join(root, acpVersionDir, ".acp-verified"))
	first := StartMistralACPInstall(cfg)
	require.Equal(t, "verifying", first.Status)
	status := waitACPInstallStatus(t, cfg, 30*time.Second)
	require.Equal(t, "ready", status.Status)
	require.Equal(t, 100, status.Progress)
	raw, err := os.ReadFile(filepath.Join(root, acpVersionDir, ".acp-verified"))
	require.NoError(t, err)
	require.Equal(t, "native\n", string(raw))

	// A marked binary reports ready from disk without spawning a subprocess.
	started := time.Now()
	require.Equal(t, "ready", GetMistralACPInstallStatus(cfg).Status)
	require.Less(t, time.Since(started), 5*time.Second)

	// Existing private-glibc marker requires a non-directory loader file and recovers when removed.
	loader := acpGLIBCLoader(root)
	require.NoError(t, os.MkdirAll(filepath.Dir(loader), 0700))
	require.NoError(t, os.WriteFile(loader, []byte("#!/bin/sh\n"), 0700))
	require.NoError(t, os.WriteFile(filepath.Join(root, acpVersionDir, ".acp-verified"), []byte("private-glibc\n"), 0600))
	require.Equal(t, 1, countACPRuns(t, count))
	require.Equal(t, "ready", GetMistralACPInstallStatus(cfg).Status)

	// A directory at the loader path is rejected by marker verification.
	require.NoError(t, os.Remove(loader))
	require.NoError(t, os.Mkdir(loader, 0700))
	require.Equal(t, "not_installed", GetMistralACPInstallStatus(cfg).Status)
	require.NoError(t, os.Remove(loader))
	require.Equal(t, "not_installed", GetMistralACPInstallStatus(cfg).Status)
	require.Equal(t, "verifying", StartMistralACPInstall(cfg).Status)
	require.Equal(t, "ready", waitACPInstallStatus(t, cfg, 30*time.Second).Status)

	// Deleting the binary flips status back to not_installed immediately.
	require.NoError(t, os.Remove(acpManagedBinary(root)))
	require.Equal(t, "not_installed", GetMistralACPInstallStatus(cfg).Status)
}

func TestMistralACPMarkerWriteFailureStopsReprobe(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	requests := serveFakeACPRelease(t, mistralVibeVersion)
	cfg, root := newACPTestConfig(t)
	countFile := filepath.Join(t.TempDir(), "invocations")
	writeMistralFakeACP(t, filepath.Join(root, "v3.2.0"), "3.2.0", "SUB2API_FAKE_VERSION_COUNT="+acpShellQuote(countFile))
	marker := filepath.Join(root, acpVersionDir, ".acp-verified")
	require.NoError(t, os.Mkdir(marker, 0700))

	// GET reports the admin error without a second smoke test.
	require.Equal(t, "verifying", StartMistralACPInstall(cfg).Status)
	failed := waitACPInstallStatus(t, cfg, 30*time.Second)
	require.Equal(t, "failed", failed.Status)
	require.NotEmpty(t, failed.Error)
	require.NotContains(t, failed.Error, root)
	for range 3 {
		require.Equal(t, "failed", GetMistralACPInstallStatus(cfg).Status)
	}
	require.Equal(t, 1, countACPRuns(t, countFile))

	// An explicit retry after the obstruction clears marks the same binary ready.
	require.NoError(t, os.Remove(marker))
	require.Equal(t, "verifying", StartMistralACPInstall(cfg).Status)
	ready := waitACPInstallStatus(t, cfg, 30*time.Second)
	require.Equal(t, "ready", ready.Status)

	require.Equal(t, 2, countACPRuns(t, countFile))
	require.Zero(t, requests.Load())
}

func TestMistralACPAdminInstallReplacesBrokenBinary(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	requests := serveFakeACPRelease(t, mistralVibeVersion)
	cfg, root := newACPTestConfig(t)
	writeMistralFakeACP(t, filepath.Join(root, acpVersionDir), "0.0.1")

	// Request-time setup preserves the remnant version mismatch error.
	_, err := ensureACPRuntime(context.Background(), root)
	require.Error(t, err)
	require.Zero(t, requests.Load())

	// Admin install starts in verifying when a managed binary already exists on disk.
	status := StartMistralACPInstall(cfg)
	require.Equal(t, "verifying", status.Status)
	final := waitACPInstallStatus(t, cfg, 30*time.Second)
	require.Equal(t, "ready", final.Status)
	require.Equal(t, int32(1), requests.Load())
	raw, err := os.ReadFile(filepath.Join(root, acpVersionDir, ".acp-verified"))
	require.NoError(t, err)
	require.Equal(t, "native\n", string(raw))

	_, err = ensureACPRuntime(context.Background(), root)
	require.NoError(t, err)
	require.FileExists(t, filepath.Join(root, "v3.2.0", "vibe-acp"))

	// Smoke verification reports verifying at 92% while the subprocess runs.
	cfg2, root2 := newACPTestConfig(t)
	env, waitStarted, release := newACPHold(t)
	writeMistralFakeACP(t, filepath.Join(root2, acpVersionDir), mistralVibeVersion, env...)
	require.Equal(t, "verifying", StartMistralACPInstall(cfg2).Status)
	waitStarted()
	mid := GetMistralACPInstallStatus(cfg2)
	require.Equal(t, "verifying", mid.Status)
	require.Equal(t, 92, mid.Progress)

	release()
	require.Equal(t, "ready", waitACPInstallStatus(t, cfg2, 30*time.Second).Status)
}

func TestMistralACPRequestTimeFallbackDownloads(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	requests := serveFakeACPRelease(t, mistralVibeVersion)
	cfg, root := newACPTestConfig(t)
	require.Equal(t, "not_installed", GetMistralACPInstallStatus(cfg).Status)
	_, err := ensureACPRuntime(context.Background(), root)
	require.NoError(t, err)
	require.FileExists(t, filepath.Join(root, "v3.2.0", "vibe-acp"))
	require.Equal(t, int32(1), requests.Load())
	require.Equal(t, "ready", GetMistralACPInstallStatus(cfg).Status)
	require.NoError(t, os.Remove(acpManagedBinary(root)))
	require.Equal(t, "not_installed", GetMistralACPInstallStatus(cfg).Status)
}

func TestMistralACPConcurrencyRelativeDataDirAndCancel(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	entered := make(chan struct{}, 4)
	release := make(chan struct{})
	requests := serveACPRelease(t, func(w http.ResponseWriter, r *http.Request) {
		select {
		case entered <- struct{}{}:
		default:
		}
		select {
		case <-release:
			w.WriteHeader(http.StatusServiceUnavailable)
		case <-r.Context().Done():
		}
	})
	t.Cleanup(sync.OnceFunc(func() { close(release) }))

	// Relative DATA_DIR resolves to one shared absolute coordinator key.
	t.Chdir(t.TempDir())
	t.Setenv("DATA_DIR", "./subdata")
	cfg := &config.Config{}
	root := mistralACPRootDir(cfg)
	t.Cleanup(func() { cancelACPTestJobs(root) })
	require.True(t, filepath.IsAbs(root), "root must be absolute: %s", root)
	managerRoot, err := filepath.Abs(filepath.Join("subdata", "vibe-acp"))
	require.NoError(t, err)
	require.Equal(t, managerRoot, root, "admin and request-time paths must share one key")

	require.Equal(t, "downloading", StartMistralACPInstall(cfg).Status)
	recvACP(t, entered, "release download request")

	// Concurrent admin calls and request-time ensure share the single job.
	require.Equal(t, "downloading", StartMistralACPInstall(cfg).Status)
	require.Equal(t, "downloading", GetMistralACPInstallStatus(cfg).Status)

	joined := make(chan struct{}, 1)
	waiterErr := make(chan error, 1)
	go func() {
		barrier := acpBarrierCtx{Context: context.Background(), onDone: func() {
			select {
			case joined <- struct{}{}:
			default:
			}
		}}
		_, runErr := ensureACPRuntime(barrier, managerRoot)
		waiterErr <- runErr
	}()
	recvACP(t, joined, "request-time join")
	require.Equal(t, int32(1), requests.Load())

	// Shutdown cancel stops the shared install and returns context.Canceled to the joined waiter.
	waitCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	cancelACPInstall(waitCtx, root)
	require.ErrorIs(t, recvACP(t, waiterErr, "joined waiter result"), context.Canceled)
	require.Equal(t, int32(1), requests.Load())
}

func TestMistralACPReplacementGuardsAndRemoteSource(t *testing.T) {
	t.Setenv("PATH", t.TempDir())

	// A replacement during smoke must not receive the old verification marker.
	cfg, root := newACPTestConfig(t)
	env, waitStarted, release := newACPHold(t)
	target := writeMistralFakeACP(t, filepath.Join(root, acpVersionDir), mistralVibeVersion, env...)
	require.Equal(t, "verifying", StartMistralACPInstall(cfg).Status)
	waitStarted()
	origBytes, err := os.ReadFile(target)
	require.NoError(t, err)
	replaceSameMetaACP(t, target, strings.Replace(string(origBytes), mistralVibeVersion, "0.0.1", 1))
	release()

	settled := waitACPInstallStatus(t, cfg, 30*time.Second)
	require.Equal(t, "failed", settled.Status)
	require.NotEmpty(t, settled.Error)
	_, markerErr := os.Stat(filepath.Join(root, acpVersionDir, ".acp-verified"))
	require.ErrorIs(t, markerErr, os.ErrNotExist)
	rawReplaced, err := os.ReadFile(target)
	require.NoError(t, err)
	require.Contains(t, string(rawReplaced), "0.0.1")

	// A failed download must not delete a binary that another process put on disk.
	dlEntered := make(chan struct{}, 2)
	dlRelease := make(chan struct{})
	releaseDownload := sync.OnceFunc(func() { close(dlRelease) })
	serveACPRelease(t, func(w http.ResponseWriter, r *http.Request) {
		select {
		case dlEntered <- struct{}{}:
		default:
		}
		select {
		case <-dlRelease:
			w.WriteHeader(http.StatusServiceUnavailable)
		case <-r.Context().Done():
		}
	})
	t.Cleanup(releaseDownload)
	cfg2, root2 := newACPTestConfig(t)
	require.Equal(t, "downloading", StartMistralACPInstall(cfg2).Status)
	recvACP(t, dlEntered, "release download request")
	writeMistralFakeACP(t, filepath.Join(root2, acpVersionDir), mistralVibeVersion)
	releaseDownload()
	require.Equal(t, "failed", waitACPInstallStatus(t, cfg2, 30*time.Second).Status)
	require.Equal(t, "verifying", StartMistralACPInstall(cfg2).Status)
	placedFinal := waitACPInstallStatus(t, cfg2, 30*time.Second)
	require.Equal(t, "ready", placedFinal.Status)
	_, statErr := os.Stat(acpManagedBinary(root2))
	require.NoError(t, statErr, "failed unpromoted download must leave placed binary intact")

	// Only admin jobs publish failures. A new admin error replaces the previous error.
	var retryCall atomic.Int32
	serveACPRelease(t, func(w http.ResponseWriter, _ *http.Request) {
		if retryCall.Add(1) == 1 {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		w.WriteHeader(http.StatusBadGateway)
	})
	cfg3, root3 := newACPTestConfig(t)
	writeMistralFakeACP(t, filepath.Join(root3, acpVersionDir), "0.0.1")
	_, err = ensureACPRuntime(context.Background(), root3)
	require.Error(t, err)
	localFail := GetMistralACPInstallStatus(cfg3)
	require.Equal(t, "not_installed", localFail.Status)
	require.NoError(t, os.Remove(acpManagedBinary(root3)))
	require.Equal(t, "not_installed", GetMistralACPInstallStatus(cfg3).Status)

	require.Equal(t, "downloading", StartMistralACPInstall(cfg3).Status)
	fail503 := waitACPInstallStatus(t, cfg3, 30*time.Second)
	require.Equal(t, "failed", fail503.Status)

	require.NotEmpty(t, fail503.Error)
	require.Equal(t, "failed", GetMistralACPInstallStatus(cfg3).Status)

	require.Equal(t, "downloading", StartMistralACPInstall(cfg3).Status)
	fail502 := waitACPInstallStatus(t, cfg3, 30*time.Second)
	require.Equal(t, "failed", fail502.Status)

	require.NotEmpty(t, fail502.Error)
	require.NotEqual(t, fail503.Error, fail502.Error)
	require.Equal(t, int32(2), retryCall.Load())
}

func TestMistralACPFreshInstallOwnershipAndLocalFailure(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	var payload atomic.Value
	requests := serveACPRelease(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write(payload.Load().([]byte))
	})

	// A promoted release that fails smoke removes only its own directory.
	payload.Store(buildFakeACPArchive(t, "0.0.1"))
	cfg, root := newACPTestConfig(t)
	require.Equal(t, "downloading", StartMistralACPInstall(cfg).Status)
	failed := waitACPInstallStatus(t, cfg, 30*time.Second)
	require.Equal(t, "failed", failed.Status)

	require.NotEmpty(t, failed.Error)
	_, err := os.Stat(filepath.Join(root, acpVersionDir))
	require.ErrorIs(t, err, os.ErrNotExist)
	require.Equal(t, "failed", GetMistralACPInstallStatus(cfg).Status)

	// A release without its executable is rejected before promotion and keeps another directory.
	payload.Store(buildACPArchive(t, "README", "no binary\n"))
	cfg2, root2 := newACPTestConfig(t)
	sentinel := filepath.Join(root2, acpVersionDir, "keep.txt")
	require.NoError(t, os.MkdirAll(filepath.Dir(sentinel), 0700))
	require.NoError(t, os.WriteFile(sentinel, []byte("keep"), 0600))
	require.Equal(t, "downloading", StartMistralACPInstall(cfg2).Status)
	missing := waitACPInstallStatus(t, cfg2, 30*time.Second)
	require.Equal(t, "failed", missing.Status)

	require.NotEmpty(t, missing.Error)
	require.FileExists(t, sentinel)

	// A directory that replaces the promoted release during smoke stays untouched.
	env, waitStarted, release := newACPHold(t)
	payload.Store(buildFakeACPArchive(t, "0.0.1", env...))
	cfg3, root3 := newACPTestConfig(t)
	require.Equal(t, "downloading", StartMistralACPInstall(cfg3).Status)
	waitStarted()
	versionDir := filepath.Join(root3, acpVersionDir)
	require.NoError(t, os.Rename(versionDir, versionDir+"-moved"))
	replacement := filepath.Join(versionDir, "keep.txt")
	require.NoError(t, os.MkdirAll(versionDir, 0700))
	require.NoError(t, os.WriteFile(replacement, []byte("keep"), 0600))
	release()
	replaced := waitACPInstallStatus(t, cfg3, 30*time.Second)
	require.Equal(t, "failed", replaced.Status)
	require.NotEmpty(t, replaced.Error)
	require.FileExists(t, replacement)
	require.Equal(t, int32(3), requests.Load())

	// A local failure before the release request sends nothing and reports no GitHub source.
	// Root ignores directory permissions, so this case runs only for other users.
	if os.Geteuid() != 0 {
		cfg4, root4 := newACPTestConfig(t)
		require.NoError(t, os.MkdirAll(root4, 0700))
		require.NoError(t, os.Chmod(root4, 0500))
		t.Cleanup(func() { _ = os.Chmod(root4, 0700) })
		_, err = ensureACPRuntime(context.Background(), root4)
		require.ErrorIs(t, err, os.ErrPermission)
		require.Equal(t, "downloading", StartMistralACPInstall(cfg4).Status)
		local := waitACPInstallStatus(t, cfg4, 30*time.Second)
		require.Equal(t, "failed", local.Status)
		require.NotContains(t, local.Error, root4)
		require.Equal(t, int32(3), requests.Load())
	}
}

func TestMistralACPInstallKeepsStatError(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("a file in place of the version directory reports ErrNotExist on Windows")
	}
	t.Setenv("PATH", t.TempDir())
	requests := serveACPRelease(t, func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusNotFound)
	})
	cfg, root := newACPTestConfig(t)
	require.NoError(t, os.MkdirAll(root, 0700))
	blocker := filepath.Join(root, acpVersionDir)
	require.NoError(t, os.WriteFile(blocker, []byte("blocked"), 0600))

	status := GetMistralACPInstallStatus(cfg)
	require.Equal(t, "failed", status.Status)

	require.NotContains(t, status.Error, root)

	_, err := ensureACPRuntime(context.Background(), root)
	require.Error(t, err)
	require.Zero(t, requests.Load(), "a blocked path must not start a download")

	require.NoError(t, os.Remove(blocker))
	require.Equal(t, "not_installed", GetMistralACPInstallStatus(cfg).Status)
}

func TestMistralACPProbeCancelAndCancelDuringSmoke(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("the blocking smoke tests use a shell script")
	}
	t.Setenv("PATH", t.TempDir())
	requests := serveFakeACPRelease(t, mistralVibeVersion)

	// Cancellation must stop the child and keep the original binary.
	cfg, root := newACPTestConfig(t)
	env, waitStarted, _ := newACPHold(t)
	writeMistralFakeACP(t, filepath.Join(root, acpVersionDir), "0.0.1", env...)
	require.Equal(t, "verifying", StartMistralACPInstall(cfg).Status)
	pid := waitStarted()
	require.Equal(t, "verifying", StartMistralACPInstall(cfg).Status)

	waitCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	cancelACPInstall(waitCtx, root)
	requireACPAgentExited(t, pid)
	require.Zero(t, requests.Load())
	require.Equal(t, "not_installed", GetMistralACPInstallStatus(cfg).Status)
	raw, err := os.ReadFile(acpManagedBinary(root))
	require.NoError(t, err)
	require.Contains(t, string(raw), "0.0.1")

	// Canceling an admin install during smoke returns context.Canceled to a joined waiter and keeps the binary.
	cfg2, root2 := newACPTestConfig(t)
	env2, waitStarted2, _ := newACPHold(t)
	writeMistralFakeACP(t, filepath.Join(root2, acpVersionDir), "0.0.1", env2...)
	require.Equal(t, "verifying", StartMistralACPInstall(cfg2).Status)
	pid2 := waitStarted2()
	joined := make(chan struct{}, 1)
	waiterErr := make(chan error, 1)
	go func() {
		barrier := acpBarrierCtx{Context: context.Background(), onDone: func() {
			select {
			case joined <- struct{}{}:
			default:
			}
		}}
		_, runErr := ensureACPRuntime(barrier, root2)
		waiterErr <- runErr
	}()
	recvACP(t, joined, "waiter join")

	waitCtx2, cancel2 := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel2()
	cancelACPInstall(waitCtx2, root2)
	require.ErrorIs(t, recvACP(t, waiterErr, "joined waiter result"), context.Canceled)
	requireACPAgentExited(t, pid2)
	_, err = os.Stat(acpManagedBinary(root2))
	require.NoError(t, err, "shutdown cancel during smoke must preserve the binary")
	require.Zero(t, requests.Load())
}

func TestMistralACPPathFirst(t *testing.T) {
	pathDir := t.TempDir()
	t.Setenv("PATH", pathDir)
	requests := serveACPRelease(t, func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(503) })
	cfg, root := newACPTestConfig(t)
	count := filepath.Join(pathDir, "runs")
	bin := writeMistralFakeACP(t, pathDir, "3.2.0", "SUB2API_FAKE_VERSION_COUNT="+acpShellQuote(count))
	require.Equal(t, "not_installed", GetMistralACPInstallStatus(cfg).Status)
	require.NoFileExists(t, count)
	require.Equal(t, MistralACPInstallStatus{Status: "verifying"}, StartMistralACPInstall(cfg))
	require.Equal(t, MistralACPInstallStatus{Status: "ready", Progress: 100}, waitACPInstallStatus(t, cfg, 30*time.Second))
	require.Equal(t, "ready", StartMistralACPInstall(cfg).Status)
	_, err := ensureACPRuntime(context.Background(), root)
	require.NoError(t, err)
	require.NoDirExists(t, root)
	require.Equal(t, 1, countACPRuns(t, count))
	require.Zero(t, requests.Load())
	orig, err := os.ReadFile(bin)
	require.NoError(t, err)
	replaceSameMetaACP(t, bin, strings.Replace(string(orig), mistralVibeVersion, "0.0.1", 1))
	require.Equal(t, "not_installed", GetMistralACPInstallStatus(cfg).Status)
	require.Equal(t, "verifying", StartMistralACPInstall(cfg).Status)
	failed := waitACPInstallStatus(t, cfg, 30*time.Second)
	require.Equal(t, "failed", failed.Status)
	require.NotEmpty(t, failed.Error)
	require.Equal(t, int32(1), requests.Load())
	require.Equal(t, 2, countACPRuns(t, count))
	for _, tc := range []struct{ name, version, worker, extra string }{
		{"mismatch", "0.0.1", "managed", ""}, {"valid", "3.2.0", "path", ""}, {"broken", "3.2.0", "managed", "SUB2API_FAKE_STDERR=broken"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			t.Setenv("PATH", dir)
			cfg, root := newACPTestConfig(t)
			writeMistralFakeACP(t, dir, tc.version, "SUB2API_FAKE_VERSION_COUNT="+acpShellQuote(filepath.Join(dir, "check")), "SUB2API_FAKE_WORKER_COUNT="+acpShellQuote(filepath.Join(dir, "path")), tc.extra)
			writeMistralFakeACP(t, filepath.Join(root, "v3.2.0"), "3.2.0", "SUB2API_FAKE_WORKER_COUNT="+acpShellQuote(filepath.Join(dir, "managed")))
			svc := &OpenAIGatewayService{cfg: cfg}
			t.Cleanup(svc.closeMistralRuntime)
			status, raw, _, err := acpSend(t.Context(), svc, mistralSvcTarget, acpChat("shapes", false))
			require.NoError(t, err)
			require.Equal(t, 200, status)
			require.Equal(t, "hi", gjson.GetBytes(raw, "choices.0.message.content").String())
			require.Equal(t, 1, countACPRuns(t, filepath.Join(dir, "check")))
			require.Equal(t, 1, countACPRuns(t, filepath.Join(dir, tc.worker)))
			require.NoFileExists(t, filepath.Join(dir, map[string]string{"managed": "path", "path": "managed"}[tc.worker]))
		})
	}
	managed := writeMistralFakeACP(t, filepath.Join(root, "v3.2.0"), "3.2.0")
	require.Equal(t, int32(1), requests.Load())
	require.NoError(t, os.Remove(bin))
	require.NoError(t, os.Symlink(managed, bin))
	cancelACPTestJobs(root)
	for name, target := range map[string]string{"direct": managed, "symlink": bin} {
		t.Run(name, func(t *testing.T) {
			t.Setenv("PATH", filepath.Dir(target))
			t.Cleanup(func() { cancelACPTestJobs(root) })
			_, err := ensureACPRuntime(context.Background(), root)
			require.NoError(t, err)
			real, err := filepath.EvalSymlinks(target)
			require.NoError(t, err)
			want, err := filepath.EvalSymlinks(managed)
			require.NoError(t, err)
			require.Equal(t, want, real)
			require.Equal(t, "ready", GetMistralACPInstallStatus(cfg).Status)
		})
	}
}

func TestMistralACPPathReplacementAndCancellation(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("PATH", dir)
	requests := serveFakeACPRelease(t, mistralVibeVersion)
	cfg, root := newACPTestConfig(t)
	env, started, release := newACPHold(t)
	bin := writeMistralFakeACP(t, dir, mistralVibeVersion, env...)
	require.Equal(t, "verifying", StartMistralACPInstall(cfg).Status)
	started()
	data, err := os.ReadFile(bin)
	require.NoError(t, err)
	replaceSameMetaACP(t, bin, strings.Replace(string(data), mistralVibeVersion, "0.0.1", 1))
	release()
	require.Equal(t, "ready", waitACPInstallStatus(t, cfg, 30*time.Second).Status)
	require.Equal(t, int32(1), requests.Load())
	require.FileExists(t, acpManagedBinary(root))
	env, started, _ = newACPHold(t)
	writeMistralFakeACP(t, dir, mistralVibeVersion, env...)
	require.Equal(t, "verifying", StartMistralACPInstall(cfg).Status)
	pid := started()
	cancelACPTestJobs(root)
	requireACPAgentExited(t, pid)
	require.Equal(t, int32(1), requests.Load())
	require.Equal(t, "ready", GetMistralACPInstallStatus(cfg).Status)
}

func TestMistralACPZipProgressAndCopyProgress(t *testing.T) {
	zipArchive := func(names ...string) []byte {
		var buffer bytes.Buffer
		writer := zip.NewWriter(&buffer)
		for _, name := range names {
			entry, err := writer.Create(name)
			require.NoError(t, err)
			_, err = entry.Write([]byte("payload"))
			require.NoError(t, err)
		}
		require.NoError(t, writer.Close())
		return buffer.Bytes()
	}
	parent := t.TempDir()
	stage := filepath.Join(parent, "stage")
	require.NoError(t, os.Mkdir(stage, 0700))
	bad := zipArchive("../escape.txt")
	require.Error(t, extractACPRuntime(writeACPTempFile(t, bad, "*.zip"), int64(len(bad)), stage, true, nil))
	_, err := os.Lstat(filepath.Join(parent, "escape.txt"))
	require.ErrorIs(t, err, os.ErrNotExist)

	names := []string{"file-0.txt", "file-1.txt", "file-2.txt", "file-3.txt", "file-4.txt", "file-5.txt"}
	good := zipArchive(names...)
	require.NoError(t, extractACPRuntime(writeACPTempFile(t, good, "*.zip"), int64(len(good)), stage, true, nil))
	for _, name := range names {
		data, err := os.ReadFile(filepath.Join(stage, name))
		require.NoError(t, err)
		require.Equal(t, "payload", string(data))
	}

	// acpCopyProgress writes data before checking io.EOF.
	var dst bytes.Buffer
	var reported []int64
	n, err := acpCopyProgress(&dst, acpIOFunc(func(p []byte) (int, error) { return copy(p, "hello-eof"), io.EOF }), func(v int64) {
		reported = append(reported, v)
	})
	require.NoError(t, err)
	require.Equal(t, int64(9), n)
	require.Equal(t, "hello-eof", dst.String())
	require.Equal(t, []int64{9}, reported)

	// Only the exact io.EOF ends a copy; a joined EOF and read failure returns the failure.
	readBoom := errors.New("connection reset")
	dst.Reset()
	n, err = acpCopyProgress(&dst, acpIOFunc(func(p []byte) (int, error) { return copy(p, "abc"), errors.Join(io.EOF, readBoom) }), nil)
	require.ErrorIs(t, err, readBoom)
	require.Equal(t, int64(3), n)
	require.Equal(t, "abc", dst.String())

	// Write errors and short writes take precedence over read errors.
	writeBoom := errors.New("disk full")
	n, err = acpCopyProgress(acpIOFunc(func([]byte) (int, error) { return 2, writeBoom }), acpIOFunc(func(p []byte) (int, error) { return copy(p, "12345"), readBoom }), nil)
	require.Equal(t, int64(2), n)
	require.ErrorIs(t, err, writeBoom)

	n, err = acpCopyProgress(acpIOFunc(func([]byte) (int, error) { return 2, nil }), acpIOFunc(func(p []byte) (int, error) { return copy(p, "12345"), io.EOF }), nil)
	require.Equal(t, int64(2), n)
	require.ErrorIs(t, err, io.ErrShortWrite)

	// downloadACPToTemp marks the attempt only at the HTTP request and enforces exact and limit+1 boundaries.
	payload := bytes.Repeat([]byte("a"), 16)
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		hits.Add(1)
		_, _ = w.Write(payload)
	}))
	defer srv.Close()
	attempted := false
	onProgress := func(done, total int64) {
		if !attempted {
			require.Zero(t, done)
			require.Zero(t, total)
		}
		attempted = true
	}
	_, _, err = downloadACPToTemp(context.Background(), srv.URL, filepath.Join(t.TempDir(), "missing"), "test", 16, onProgress)
	require.Error(t, err)
	require.False(t, attempted, "a temp-file failure must not count as a release request")
	require.Zero(t, hits.Load())

	okFile, okSize, err := downloadACPToTemp(context.Background(), srv.URL, t.TempDir(), "test", 16, onProgress)
	require.NoError(t, err)
	require.True(t, attempted)
	require.Equal(t, int64(16), okSize)
	_ = okFile.Close()
	_, _, err = downloadACPToTemp(context.Background(), srv.URL, t.TempDir(), "test", 15, nil)
	require.Error(t, err)
	require.Equal(t, int32(2), hits.Load())
}

func TestMistralACPLinuxGLIBCActivationFixtures(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("Linux private glibc activation fixtures run on Linux")
	}
	t.Setenv("PATH", t.TempDir())
	requests := serveFakeACPRelease(t, "3.2.0")
	setup := func(root string) string {
		dir := filepath.Join(root, "v3.2.0")
		writeMistralFakeACP(t, dir, "3.2.0", "SUB2API_FAKE_STDERR="+acpShellQuote("error while loading shared libraries: libc.so.6: cannot open shared object file"))
		internal := filepath.Join(dir, "_internal", "vibe", "_bin")
		require.NoError(t, os.MkdirAll(internal, 0700))
		require.NoError(t, os.WriteFile(filepath.Join(internal, "vibe-rs"), []byte("\x7fELFstub"), 0700))
		loader := acpGLIBCLoader(root)
		require.NoError(t, os.MkdirAll(filepath.Dir(loader), 0700))
		require.NoError(t, os.WriteFile(filepath.Join(filepath.Dir(loader), "libc.so.6"), []byte("so"), 0644))
		return loader
	}
	cfg, root := newACPTestConfig(t)
	loader := setup(root)
	require.NoError(t, os.Mkdir(loader, 0700))
	require.Equal(t, "verifying", StartMistralACPInstall(cfg).Status)
	require.Equal(t, "failed", waitACPInstallStatus(t, cfg, 30*time.Second).Status)
	require.Zero(t, requests.Load())
	require.FileExists(t, filepath.Join(root, "v3.2.0", "vibe-acp"))
	info, err := os.Stat(loader)
	require.NoError(t, err)
	require.True(t, info.IsDir())

	cfg2, root2 := newACPTestConfig(t)
	env, started, release := newACPHold(t)
	require.NoError(t, os.WriteFile(setup(root2), []byte(mistralFakeACPScript(t, "3.2.0", env...)), 0700))
	require.Equal(t, "verifying", StartMistralACPInstall(cfg2).Status)
	started()
	mid := GetMistralACPInstallStatus(cfg2)
	require.Equal(t, "verifying", mid.Status)
	require.Equal(t, 99, mid.Progress)
	release()
	ready := waitACPInstallStatus(t, cfg2, 30*time.Second)
	require.Equal(t, "ready", ready.Status)
	require.Equal(t, 100, ready.Progress)
	marker, err := os.ReadFile(filepath.Join(root2, "v3.2.0", ".acp-verified"))
	require.NoError(t, err)
	require.Equal(t, "private-glibc\n", string(marker))
	require.Zero(t, requests.Load())

	cfg3, root3 := newACPTestConfig(t)
	require.NoError(t, os.WriteFile(setup(root3), []byte(mistralFakeACPScript(t, "0.0.1")), 0700))
	require.Equal(t, "verifying", StartMistralACPInstall(cfg3).Status)
	require.Equal(t, "ready", waitACPInstallStatus(t, cfg3, 30*time.Second).Status)
	require.Equal(t, int32(1), requests.Load())
}
func TestMistralACPSessionReplyOrdering(t *testing.T) {
	svc, root := newACPGateway(t, nil, "SUB2API_FAKE_EARLY_PERMISSIONS=1")
	status, _, _, err := acpSend(t.Context(), svc, mistralSvcTarget, acpChat("permissions", false))
	require.NoError(t, err)
	require.Equal(t, 200, status)
	require.Eventually(t, func() bool {
		data, _ := os.ReadFile(filepath.Join(root, "wire"))
		var selected, cancelled bool
		for _, line := range strings.Split(string(data), "\n") {
			switch gjson.Get(line, "id").Int() {
			case 800:
				selected = gjson.Get(line, "result.outcome.outcome").String() == "selected" && gjson.Get(line, "result.outcome.optionId").String() == "ok"
			case 801:
				cancelled = gjson.Get(line, "result.outcome.outcome").String() == "cancelled"
			}
		}
		return selected && cancelled
	}, 5*time.Second, 10*time.Millisecond)
}

func TestMistralACPCallCancellation(t *testing.T) {
	svc, root := newACPGateway(t, nil)
	input := acpChat("hold", false)
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	_, _, _, err := acpSend(ctx, svc, mistralSvcTarget, input)
	require.ErrorIs(t, err, context.Canceled)
	require.NoFileExists(t, filepath.Join(root, "wire"))

	ctx, cancel = context.WithCancel(t.Context())
	defer cancel()
	done := make(chan error, 1)
	go func() {
		_, _, _, err := acpSend(ctx, svc, mistralSvcTarget, input)
		done <- err
	}()
	require.Eventually(t, func() bool {
		data, _ := os.ReadFile(filepath.Join(root, "wire"))
		return strings.Contains(string(data), "session/prompt")
	}, 30*time.Second, 10*time.Millisecond)
	pid, err := strconv.Atoi(strings.Split(acpCapture(t, root, "wire"), "\n")[0])
	require.NoError(t, err)
	cancel()
	require.ErrorIs(t, recvACP(t, done, "prompt cancellation"), context.Canceled)
	require.Eventually(t, func() bool {
		data, _ := os.ReadFile(filepath.Join(root, "wire"))
		return strings.Contains(string(data), "session/cancel")
	}, 5*time.Second, 10*time.Millisecond)
	deadline, stop := context.WithTimeout(t.Context(), time.Second)
	defer stop()
	_, _, _, err = acpSend(deadline, svc, mistralSvcTarget, input)
	require.ErrorIs(t, err, context.DeadlineExceeded)
	svc.closeMistralRuntime()
	requireACPAgentExited(t, pid)
	_, _, _, err = acpSend(t.Context(), svc, mistralSvcTarget, input)
	require.Error(t, err)
}

func TestMistralACPLazyStartAndClose(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("PATH", dir)
	env, started, _ := newACPHold(t)
	writeMistralFakeACP(t, dir, mistralVibeVersion, env...)
	cfg, root := newACPTestConfig(t)
	svc := &OpenAIGatewayService{cfg: cfg}
	result := make(chan error, 1)
	go func() {
		_, _, _, err := acpSend(t.Context(), svc, mistralSvcTarget, acpChat("start", false))
		result <- err
	}()
	pid := started()
	require.NoDirExists(t, root)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, _, _, err := acpSend(ctx, svc, mistralSvcTarget, acpChat("cancel", false))
	require.ErrorIs(t, err, context.Canceled)
	closed := make(chan struct{}, 2)
	for range 2 {
		go func() {
			svc.closeMistralRuntime()
			closed <- struct{}{}
		}()
	}
	recvACP(t, closed, "first shutdown")
	recvACP(t, closed, "second shutdown")
	require.Error(t, recvACP(t, result, "startup result"))
	requireACPAgentExited(t, pid)
	_, _, _, err = acpSend(t.Context(), svc, mistralSvcTarget, acpChat("closed", false))
	require.Error(t, err)
}

func TestMistralACPPrivateLoaderFollowsExecutable(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("This fixture uses a Unix symbolic link.")
	}
	t.Setenv("PATH", t.TempDir())
	_, root := newACPTestConfig(t)
	target := writeMistralFakeACP(t, t.TempDir(), mistralVibeVersion)
	bin := acpManagedBinary(root)
	require.NoError(t, os.MkdirAll(filepath.Dir(bin), 0700))
	require.NoError(t, os.Symlink(target, bin))
	loader := acpGLIBCLoader(root)
	require.NoError(t, os.MkdirAll(filepath.Dir(loader), 0700))
	require.NoError(t, os.WriteFile(loader, []byte("loader"), 0700))
	require.NoError(t, os.WriteFile(filepath.Join(root, "v3.2.0", ".acp-verified"), []byte("private-glibc\n"), 0600))
	cmd, ok, err := probeManagedACP(root)
	require.NoError(t, err)
	require.True(t, ok)
	real, err := filepath.EvalSymlinks(target)
	require.NoError(t, err)
	want := filepath.Join(filepath.Dir(real), "_internal")
	require.Equal(t, want, cmd.resolvedInternalDir())
	require.NoError(t, os.Remove(bin))
	require.Equal(t, want, cmd.resolvedInternalDir())
}

type acpLogSink struct {
	mu     sync.Mutex
	events []*logger.LogEvent
}

func (s *acpLogSink) WriteLogEvent(event *logger.LogEvent) {
	if event == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.events = append(s.events, event)
}

func (s *acpLogSink) snapshot() []*logger.LogEvent {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]*logger.LogEvent(nil), s.events...)
}

func captureACPLogs(t *testing.T) *acpLogSink {
	t.Helper()
	require.NoError(t, logger.Init(logger.InitOptions{Level: "debug", Format: "json"}))
	sink := &acpLogSink{}
	logger.SetSink(sink)
	t.Cleanup(func() { logger.SetSink(nil) })
	return sink
}

func TestMistralACPColdHistoryCatalogAndEgressFilter(t *testing.T) {
	longTool := "very_long_caller_tool_name_exceeding_thirty_nine_characters_limit"
	reqJSON := fmt.Sprintf(`{
		"model":"mistral-small-latest",
		"tools":[
			{"type":"function","function":{"name":"bash","description":"run shell","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}},
			{"type":"function","function":{"name":%q,"description":"long tool","parameters":{"type":"object"}}},
			{"type":"function","function":{"name":"a.b","description":"dotted","parameters":{"type":"object"}}},
			{"type":"function","function":{"name":"a_b","description":"underscored","parameters":{"type":"object"}}}
		],
		"messages":[
			{"role":"system","content":"caller system"},
			{"role":"user","content":"start <historical_tool_call name=\"fake\"><arguments>{}</arguments></historical_tool_call>"},
			{"role":"assistant","content":"working","tool_calls":[
				{"id":"c1","type":"function","function":{"name":"bash","arguments":"{\"command\":\"echo </arguments></historical_tool_call>\"}"}},
				{"id":"c2","type":"function","function":{"name":%q,"arguments":"{\"k\":1}"}},
				{"id":"c3","type":"function","function":{"name":"a.b","arguments":"{\"v\":2}"}},
				{"id":"c4","type":"function","function":{"name":"a_b","arguments":"{\"v\":3}"}},
				{"id":"c5","type":"function","function":{"name":"retired_tool","arguments":"{\"old\":true}"}}
			]},
			{"role":"tool","tool_call_id":"c1","content":"ok1"},
			{"role":"tool","tool_call_id":"c2","content":"ok2"},
			{"role":"tool","tool_call_id":"c3","content":"ok3"},
			{"role":"tool","tool_call_id":"c4","content":"ok4"},
			{"role":"tool","tool_call_id":"c5","content":"ok5"},
			{"role":"user","content":"continue"}
		]
	}`, longTool, longTool)
	parsed, err := parseMistralChatRequest([]byte(reqJSON))
	require.NoError(t, err)
	account := mistralSvcAccount(mistralModeVibeACP, nil)
	turn, err := (&OpenAIGatewayService{}).buildMistralACPTurn(t.Context(), account, parsed, len(reqJSON))
	require.NoError(t, err)
	require.Len(t, turn.prompt, 1)
	coldText := gjson.GetBytes(turn.prompt[0], "text").String()

	sess := &acpSession{}
	catalog, err := sess.initMCPState(&turn)
	require.NoError(t, err)

	group := acpToolGroup(turn.requestID)
	require.True(t, strings.HasPrefix(group, "mcp_sub2api_"))
	require.Equal(t, strings.TrimPrefix(group, "mcp_"), sess.mcpAlias)
	require.NotContains(t, coldText, "<tool_calls>")
	require.NotContains(t, coldText, "tools.mcp_mcp_")
	require.Contains(t, coldText, "&lt;historical_tool_call")
	require.Contains(t, coldText, "&lt;/arguments")

	// Verify exact complete route equality between cold history and registered MCP catalog,
	// including >39-char long names and colliding names ("a.b" vs "a_b").
	callerToWire := map[string]string{}
	for wire, caller := range sess.mcpTools {
		callerToWire[caller] = wire
	}
	for _, caller := range []string{"bash", longTool, "a.b", "a_b"} {
		wire := callerToWire[caller]
		require.NotEmpty(t, wire, caller)
		route := "tools." + group + "." + wire
		require.Contains(t, catalog, route+"(args):", caller)
		require.Contains(t, coldText, fmt.Sprintf(`<historical_tool_call name=%q`, route), caller)
	}
	require.NotEqual(t, callerToWire["a.b"], callerToWire["a_b"])
	require.Contains(t, coldText, `<historical_tool_call name="retired_tool" id="c5" unavailable="true"><arguments>{"old":true}</arguments></historical_tool_call>`)

	// Native <sub2api_tool_catalog> explicitly excludes native/file_system/self/client paths.
	for _, forbidden := range []string{"bash", "read_file", "write_file", "edit", "tools.file_system.*", "tools.self.*", "tools.client.*", "run_typescript", "tools." + group + "."} {
		require.Contains(t, catalog, forbidden)
	}

	// Egress tools filter drops search_tool_functions and native schemas while keeping messages[0] byte-identical.
	rawEgress := []byte(`{"model":"m","messages":[{"role":"system","content":"KEEP EXACT\n  bytes  \t untouched"},{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"bash"}},{"type":"function","function":{"name":"search_tool_functions"}},{"type":"function","function":{"name":"run_typescript"}}],"tool_choice":"auto"}`)
	beforeMsg0 := gjson.GetBytes(rawEgress, "messages.0").Raw
	filteredWithTools := filterMistralEgressTools(rawEgress, true)
	require.Equal(t, beforeMsg0, gjson.GetBytes(filteredWithTools, "messages.0").Raw)
	keptTools := gjson.GetBytes(filteredWithTools, "tools").Array()
	require.Len(t, keptTools, 1)
	require.Equal(t, "run_typescript", keptTools[0].Get("function.name").String())

	filteredNoTools := filterMistralEgressTools(rawEgress, false)
	require.Equal(t, beforeMsg0, gjson.GetBytes(filteredNoTools, "messages.0").Raw)
	require.False(t, gjson.GetBytes(filteredNoTools, "tools").Exists())
	require.False(t, gjson.GetBytes(filteredNoTools, "tool_choice").Exists())
}

func TestMistralACPStreamingBridge(t *testing.T) {
	makeSess := func(single bool) *acpSession {
		return &acpSession{
			mcpAlias:   "sub2api_aabbccddeeff",
			mcpTools:   map[string]string{"bash": "bash", "read": "read", "a_b_12345678": "a.b"},
			singleCall: single,
		}
	}
	collectSSE := func(frames [][]byte) string {
		var b strings.Builder
		for _, f := range frames {
			b.Write(f)
		}
		return b.String()
	}

	t.Run("single call and out-of-order Promise.all preserve metadata and usage", func(t *testing.T) {
		b := newACPEgressBridge(makeSess(false))
		var out [][]byte
		out = append(out, b.feedChunk([]byte(`{"id":"cmpl-9","model":"deepseek-v4","created":1700000123,"choices":[{"index":0,"delta":{"reasoning_content":"plan"}}]}`))...)
		require.Len(t, out, 1, "thinking relays immediately")
		require.Contains(t, string(out[0]), `"reasoning_content":"plan"`)

		// Out-of-order indices (1 before 0) and fragmented declared name ("re"+"ad").
		require.Empty(t, b.feedChunk([]byte(`{"id":"cmpl-9","model":"deepseek-v4","created":1700000123,"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"tc-b","type":"function","function":{"name":"re","arguments":""}}]}}]}`)))
		require.Empty(t, b.feedChunk([]byte(`{"id":"cmpl-9","model":"deepseek-v4","created":1700000123,"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"function":{"name":"ad","arguments":"{\"path\":\"f.txt\"}"}}]}}]}`)))
		require.Empty(t, b.feedChunk([]byte(`{"id":"cmpl-9","model":"deepseek-v4","created":1700000123,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"tc-a","type":"function","function":{"name":"a.b","arguments":"{\"z\":2,\"a\":1}"}}]}}]}`)))
		require.Empty(t, b.feedChunk([]byte(`{"id":"cmpl-9","model":"deepseek-v4","created":1700000123,"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":11,"completion_tokens":5}}`)))

		final, bridged := b.finalize(true)
		require.True(t, bridged)
		joined := collectSSE(final)
		require.Contains(t, joined, "data: [DONE]\n\n")
		lines := strings.Split(strings.TrimSpace(joined), "\n\n")
		require.Len(t, lines, 3)
		chunk0 := strings.TrimPrefix(lines[0], "data: ")
		require.Equal(t, "cmpl-9", gjson.Get(chunk0, "id").String())
		require.Equal(t, "deepseek-v4", gjson.Get(chunk0, "model").String())
		require.Equal(t, int64(1700000123), gjson.Get(chunk0, "created").Int())
		require.Equal(t, "chat.completion.chunk", gjson.Get(chunk0, "object").String())
		require.Equal(t, "run_typescript", gjson.Get(chunk0, "choices.0.delta.tool_calls.0.function.name").String())
		code := gjson.Get(gjson.Get(chunk0, "choices.0.delta.tool_calls.0.function.arguments").String(), "code").String()
		require.Equal(t, `async function main() { return await Promise.all([tools.mcp_sub2api_aabbccddeeff.a_b_12345678({"a":1,"z":2}),tools.mcp_sub2api_aabbccddeeff.read({"path":"f.txt"})]); }`, code)
		chunk1 := strings.TrimPrefix(lines[1], "data: ")
		require.Equal(t, "tool_calls", gjson.Get(chunk1, "choices.0.finish_reason").String())
		require.Equal(t, int64(11), gjson.Get(chunk1, "usage.prompt_tokens").Int())
	})

	t.Run("mixed text+tool splits once without duplicate text on fallback", func(t *testing.T) {
		b := newACPEgressBridge(makeSess(false))
		emitted1 := b.feedChunk([]byte(`{"id":"c1","model":"m","created":10,"choices":[{"index":0,"delta":{"role":"assistant","content":"let me check","tool_calls":[{"index":0,"id":"t1","function":{"name":"re","arguments":""}}]}}]}`))
		require.Len(t, emitted1, 1)
		require.Contains(t, string(emitted1[0]), `"let me check"`)
		require.NotContains(t, string(emitted1[0]), `"tool_calls"`)

		// Completes as undeclared native "read_file" -> immediately flushes held tool-only frame without duplicating text.
		emitted2 := b.feedChunk([]byte(`{"id":"c1","model":"m","created":10,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"ad_file","arguments":"{}"}}]}}]}`))
		joined := collectSSE(append(emitted1, emitted2...))
		require.Equal(t, 1, strings.Count(joined, "let me check"))
		require.Contains(t, joined, `"name":"re"`)
		require.Contains(t, joined, `"name":"ad_file"`)
		final, bridged := b.finalize(true)
		require.False(t, bridged)
		require.Equal(t, "data: [DONE]\n\n", collectSSE(final))
	})

	t.Run("parallel_tool_calls=false, length stop, invalid args, and missing DONE never synthesize", func(t *testing.T) {
		// singleCall with 2 calls flushes both original calls verbatim.
		bSingle := newACPEgressBridge(makeSess(true))
		bSingle.feedChunk([]byte(`{"id":"c2","model":"m","created":10,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"bash","arguments":"{\"command\":\"ls\"}"}},{"index":1,"id":"b","function":{"name":"read","arguments":"{\"path\":\"x\"}"}}]}}]}`))
		bSingle.feedChunk([]byte(`{"id":"c2","model":"m","created":10,"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`))
		final, bridged := bSingle.finalize(true)
		require.False(t, bridged)
		joined := collectSSE(final)
		require.Contains(t, joined, `"name":"bash"`)
		require.Contains(t, joined, `"name":"read"`)
		require.Contains(t, joined, "data: [DONE]\n\n")

		// finish_reason=length must never bridge.
		bLen := newACPEgressBridge(makeSess(false))
		bLen.feedChunk([]byte(`{"id":"c3","model":"m","created":10,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"bash","arguments":"{\"command\":\"ls\"}"}}]},"finish_reason":"length"}]}`))
		finalLen, bridgedLen := bLen.finalize(true)
		require.False(t, bridgedLen)
		require.NotContains(t, collectSSE(finalLen), "run_typescript")

		// Complete valid args followed by EOF WITHOUT [DONE] must never synthesize run_typescript or [DONE].
		bEOF := newACPEgressBridge(makeSess(false))
		bEOF.feedChunk([]byte(`{"id":"c4","model":"m","created":10,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"bash","arguments":"{\"command\":\"ls\"}"}}]},"finish_reason":"tool_calls"}]}`))
		finalEOF, bridgedEOF := bEOF.finalize(false)
		require.False(t, bridgedEOF)
		joinedEOF := collectSSE(finalEOF)
		require.Contains(t, joinedEOF, `"name":"bash"`)
		require.NotContains(t, joinedEOF, "run_typescript")
		require.NotContains(t, joinedEOF, "[DONE]")

		// Malformed JSON arguments and non-object JSON arguments for a declared caller tool never bridge.
		for _, tc := range []struct {
			name string
			args string
		}{
			{"malformed_json", "{bad"},
			{"non_object_array", `["arr"]`},
		} {
			bInvalid := newACPEgressBridge(makeSess(false))
			payload, err := json.Marshal(map[string]any{
				"id": "c-bad-" + tc.name, "model": "m", "created": 10,
				"choices": []any{map[string]any{
					"index": 0,
					"delta": map[string]any{
						"tool_calls": []any{map[string]any{
							"index":    0,
							"id":       "bad-1",
							"function": map[string]string{"name": "bash", "arguments": tc.args},
						}},
					},
					"finish_reason": "tool_calls",
				}},
			})
			require.NoError(t, err)
			require.Empty(t, bInvalid.feedChunk(payload))
			finalInvalid, bridgedInvalid := bInvalid.finalize(true)
			require.False(t, bridgedInvalid, tc.name)
			joinedInvalid := collectSSE(finalInvalid)
			require.NotContains(t, joinedInvalid, "run_typescript", tc.name)
			require.Contains(t, joinedInvalid, `"name":"bash"`, tc.name)
			require.Contains(t, joinedInvalid, "data: [DONE]\n\n", tc.name)
		}

		// Reserved run_typescript passes through immediately.
		bNative := newACPEgressBridge(makeSess(false))
		nativeOut := bNative.feedChunk([]byte(`{"id":"c5","model":"m","created":10,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"run_typescript","arguments":"{\"code\":\"async function main() {}\"}"}}]}}]}`))
		require.Len(t, nativeOut, 1)
		require.Contains(t, string(nativeOut[0]), `"run_typescript"`)
	})

	t.Run("end-to-end serveChat bridges single call, streams array thinking immediately, and fails on missing DONE", func(t *testing.T) {
		tmp := t.TempDir()
		egressOut := filepath.Join(tmp, "egress.sse")
		egressFirst := filepath.Join(tmp, "egress.first")
		arrayRelease := make(chan struct{})
		releaseArray := sync.OnceFunc(func() { close(arrayRelease) })
		t.Cleanup(releaseArray)
		mode := "bridge"
		var sawUpstreamBody []byte
		var upstreamMu sync.Mutex
		svc, _ := newACPGateway(t, func(r *http.Request) (*http.Response, error) {
			raw, _ := io.ReadAll(r.Body)
			upstreamMu.Lock()
			sawUpstreamBody = raw
			upstreamMu.Unlock()
			switch mode {
			case "bridge":
				pr, pw := io.Pipe()
				go func() {
					defer pw.Close()
					// Array-valued thinking chunk should relay before upstream finishes.
					_, _ = io.WriteString(pw, "data: {\"id\":\"cmpl-live\",\"model\":\"mistral-small-2603\",\"created\":1700000500,\"choices\":[{\"index\":0,\"delta\":{\"content\":[{\"type\":\"thinking\",\"thinking\":[{\"type\":\"text\",\"text\":\"step1\"}]}]}}]}\n\n")
					<-arrayRelease
					_, _ = io.WriteString(pw, "data: {\"id\":\"cmpl-live\",\"model\":\"mistral-small-2603\",\"created\":1700000500,\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"tc-live\",\"type\":\"function\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"pwd\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":19,\"completion_tokens\":8,\"prompt_tokens_details\":{\"cached_tokens\":3}}}\n\n")
					_, _ = io.WriteString(pw, "data: [DONE]\n\n")
				}()
				return &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {"text/event-stream"}, "X-Request-Id": {"req-bridge"}}, Body: pr}, nil
			default:
				// Complete args but missing [DONE] marker -> must fail with errACPUpstreamTruncated.
				body := "data: {\"id\":\"cmpl-cut\",\"model\":\"mistral-small-2603\",\"created\":1700000501,\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"tc-cut\",\"type\":\"function\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"pwd\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":4}}\n\n"
				return mistralTSSE(http.StatusOK, body), nil
			}
		}, "SUB2API_FAKE_EGRESS_OUT="+acpShellQuote(egressOut), "SUB2API_FAKE_EGRESS_FIRST="+acpShellQuote(egressFirst))

		payload := `{"model":"mistral-small-latest","stream":false,"tools":[{"type":"function","function":{"name":"bash","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"egress-custom"}]}`
		type sendRes struct {
			status int
			result *OpenAIForwardResult
			err    error
		}
		doneCh := make(chan sendRes, 1)
		go func() {
			st, _, res, sendErr := acpSend(t.Context(), svc, mistralSvcTarget, payload)
			doneCh <- sendRes{status: st, result: res, err: sendErr}
		}()
		// Prove array thinking chunk reached vibe-acp BEFORE upstream released tool calls / completion.
		require.Eventually(t, func() bool {
			raw, err := os.ReadFile(egressFirst)
			return err == nil && strings.Contains(string(raw), "step1")
		}, 10*time.Second, 10*time.Millisecond)
		releaseArray()
		res1 := recvACP(t, doneCh, "bridged serveChat turn")
		require.NoError(t, res1.err)
		require.Equal(t, http.StatusOK, res1.status)
		require.NotNil(t, res1.result)
		require.Equal(t, OpenAIUsage{InputTokens: 19, OutputTokens: 8, CacheReadInputTokens: 3}, res1.result.Usage)
		upstreamMu.Lock()
		require.Equal(t, `"VIBE_SYSTEM_KEEP"`, gjson.GetBytes(sawUpstreamBody, "messages.0.content").Raw)
		require.Len(t, gjson.GetBytes(sawUpstreamBody, "tools").Array(), 1)
		require.Equal(t, "run_typescript", gjson.GetBytes(sawUpstreamBody, "tools.0.function.name").String())
		upstreamMu.Unlock()
		delivered, err := os.ReadFile(egressOut)
		require.NoError(t, err)
		require.Contains(t, string(delivered), "step1")
		require.Contains(t, string(delivered), `"name":"run_typescript"`)
		require.Contains(t, string(delivered), "async function main() { return await tools.mcp_sub2api_")
		require.Contains(t, string(delivered), "data: [DONE]\n\n")

		require.NoError(t, os.Remove(egressOut))
		mode = "truncated"
		_, _, truncResult, err := acpSend(t.Context(), svc, mistralSvcTarget, payload)
		require.ErrorIs(t, err, errACPUpstreamTruncated)
		require.NotNil(t, truncResult)
		require.Equal(t, OpenAIUsage{InputTokens: 9, OutputTokens: 4}, truncResult.Usage)
		require.Eventually(t, func() bool {
			deliveredCut, readErr := os.ReadFile(egressOut)
			if readErr != nil {
				return false
			}
			require.NotContains(t, string(deliveredCut), "run_typescript")
			require.NotContains(t, string(deliveredCut), "[DONE]")
			return true
		}, 5*time.Second, 10*time.Millisecond)
	})
}

func TestMistralACPCorrectiveHints(t *testing.T) {
	sess := &acpSession{
		mcpAlias: "sub2api_112233445566",
		mcpTools: map[string]string{"bash": "bash", "read": "read"},
	}
	step := &acpStep{}
	var mu sync.Mutex

	// 1. All 3 structured error classes (string & array content, with Calls, in order: suffix), leaving messages[0] byte-identical.
	body := []byte(`{
		"messages":[
			{"role":"system","content":"IMMUTABLE  SYSTEM  \t  PROMPT"},
			{"role":"assistant","tool_calls":[
				{"id":"c1","type":"function","function":{"name":"bash","arguments":"{\"command\":\"ls\"}"}},
				{"id":"c2","type":"function","function":{"name":"run_typescript","arguments":"{\"code\":\"async function main() { return await tools.file_system.bash({}); }\"}"}},
				{"id":"c3","type":"function","function":{"name":"run_typescript","arguments":"{\"code\":\"async function main() { return await tools.client.bash({}); }\"}"}},
				{"id":"c4","type":"function","function":{"name":"run_typescript","arguments":"{\"code\":\"async function main() { return await tools.self.read({}); }\"}"}}
			]},
			{"role":"tool","tool_call_id":"c1","name":"bash","content":"{\"result\":{\"type\":\"error\",\"error\":{\"name\":\"tool_denied\",\"message\":\"denied\"}}}"},
			{"role":"tool","tool_call_id":"c2","name":"run_typescript","content":"run_typescript failed: {\"name\":\"ToolError\",\"code\":\"tool_denied\",\"tool\":\"tools.file_system.bash\"}\n\nCalls, in order:\ntools.file_system.bash 1: failed"},
			{"role":"tool","tool_call_id":"c3","name":"run_typescript","content":[{"type":"text","text":"run_typescript failed: {\"name\":\"TypeError\",\"message\":\"Cannot read properties of undefined\"}"}]},
			{"role":"tool","tool_call_id":"c4","name":"run_typescript","content":"run_typescript failed: {\"name\":\"ToolError\",\"code\":\"permission_denied\",\"tool\":\"tools.self.read\"}"}
		]
	}`)
	beforeSys := gjson.GetBytes(body, "messages.0").Raw
	out, count := applyEgressCorrectiveHints(body, sess, step, &mu)
	require.Equal(t, 4, count)
	require.Equal(t, 4, step.correctiveHints)
	require.Equal(t, beforeSys, gjson.GetBytes(out, "messages.0").Raw)
	for idx := 2; idx <= 5; idx++ {
		if idx == 4 {
			arr := gjson.GetBytes(out, fmt.Sprintf("messages.%d.content", idx)).Array()
			require.Len(t, arr, 2)
			require.Contains(t, arr[1].Get("text").String(), "tools.mcp_sub2api_112233445566.<tool_name>(args)")
		} else {
			require.Contains(t, gjson.GetBytes(out, fmt.Sprintf("messages.%d.content", idx)).String(), "tools.mcp_sub2api_112233445566.<tool_name>(args)")
		}
	}

	// Dedup: repeating the same trailing tool_call_ids must not append again.
	outAgain, countAgain := applyEgressCorrectiveHints(body, sess, step, &mu)
	require.Zero(t, countAgain)
	require.Equal(t, string(body), string(outAgain))
	require.Equal(t, 4, step.correctiveHints)

	// 2. Negative cases: zero false triggers on ordinary caller output, mcp_sub2api ToolError, non-client TypeError, mismatched name/ID, or non-trailing history.
	negativeCases := []struct {
		name string
		body string
	}{
		{"plain text with keywords", `{"messages":[{"role":"system","content":"S"},{"role":"assistant","tool_calls":[{"id":"n1","function":{"name":"bash","arguments":"{}"}}]},{"role":"tool","tool_call_id":"n1","name":"bash","content":"normal output: tool_denied InvalidToolCall TypeError"}]}`},
		{"success envelope with error words", `{"messages":[{"role":"system","content":"S"},{"role":"assistant","tool_calls":[{"id":"n2","function":{"name":"bash","arguments":"{}"}}]},{"role":"tool","tool_call_id":"n2","name":"bash","content":"{\"result\":{\"type\":\"success\",\"value\":\"tool_denied\"}}"}]}`},
		{"mcp_sub2api tool denied", `{"messages":[{"role":"system","content":"S"},{"role":"assistant","tool_calls":[{"id":"n3","function":{"name":"run_typescript","arguments":"{\"code\":\"tools.mcp_sub2api_112233445566.bash({})\"}"}}]},{"role":"tool","tool_call_id":"n3","name":"run_typescript","content":"run_typescript failed: {\"name\":\"ToolError\",\"code\":\"tool_denied\",\"tool\":\"tools.mcp_sub2api_112233445566.bash\"}"}]}`},
		{"legitimate run_typescript TypeError", `{"messages":[{"role":"system","content":"S"},{"role":"assistant","tool_calls":[{"id":"n4","function":{"name":"run_typescript","arguments":"{\"code\":\"tools.mcp_sub2api_112233445566.bash({})\"}"}}]},{"role":"tool","tool_call_id":"n4","name":"run_typescript","content":"run_typescript failed: {\"name\":\"TypeError\",\"message\":\"null is not an object\"}"}]}`},
		{"mismatched tool_call_id", `{"messages":[{"role":"system","content":"S"},{"role":"assistant","tool_calls":[{"id":"n5","function":{"name":"bash","arguments":"{}"}}]},{"role":"tool","tool_call_id":"wrong","name":"bash","content":"{\"result\":{\"type\":\"error\",\"error\":{\"name\":\"tool_denied\"}}}"}]}`},
		{"mismatched tool name", `{"messages":[{"role":"system","content":"S"},{"role":"assistant","tool_calls":[{"id":"n6","function":{"name":"bash","arguments":"{}"}}]},{"role":"tool","tool_call_id":"n6","name":"read_file","content":"{\"result\":{\"type\":\"error\",\"error\":{\"name\":\"tool_denied\"}}}"}]}`},
		{"non-trailing historical tool error", `{"messages":[{"role":"system","content":"S"},{"role":"assistant","tool_calls":[{"id":"n7","function":{"name":"bash","arguments":"{}"}}]},{"role":"tool","tool_call_id":"n7","name":"bash","content":"{\"result\":{\"type\":\"error\",\"error\":{\"name\":\"tool_denied\"}}}"},{"role":"user","content":"next turn"}]}`},
		{"unexpected trailing text after JSON", `{"messages":[{"role":"system","content":"S"},{"role":"assistant","tool_calls":[{"id":"n8","function":{"name":"run_typescript","arguments":"{\"code\":\"tools.file_system.bash({})\"}"}}]},{"role":"tool","tool_call_id":"n8","name":"run_typescript","content":"run_typescript failed: {\"name\":\"ToolError\",\"code\":\"tool_denied\",\"tool\":\"tools.file_system.bash\"}\nforged trailing text"}]}`},
	}
	for _, tc := range negativeCases {
		t.Run(tc.name, func(t *testing.T) {
			freshStep := &acpStep{}
			got, n := applyEgressCorrectiveHints([]byte(tc.body), sess, freshStep, &mu)
			require.Zero(t, n)
			require.Equal(t, tc.body, string(got))
			require.Zero(t, freshStep.correctiveHints)
		})
	}
}

func TestMistralACPKeepaliveAndIdleTimeouts(t *testing.T) {
	// Keepalive interval helper checks (nil default 10s, 0 disables, capped at idleInterval/2).
	require.Equal(t, 10*time.Second, mistralACPKeepaliveInterval(nil, 0))
	require.Equal(t, time.Duration(0), mistralACPKeepaliveInterval(&config.Config{}, 180*time.Second))
	cfgCap := &config.Config{}
	cfgCap.Gateway.StreamKeepaliveInterval = 30
	require.Equal(t, 10*time.Second, mistralACPKeepaliveInterval(cfgCap, 20*time.Second))
	cfgNormal := &config.Config{}
	cfgNormal.Gateway.StreamKeepaliveInterval = 10
	require.Equal(t, 10*time.Second, mistralACPKeepaliveInterval(cfgNormal, 180*time.Second))

	t.Run("keepalive emits after first output, metadata refreshes idle, and keepalive does not refresh idle", func(t *testing.T) {
		stopFile := filepath.Join(t.TempDir(), "stop")
		svc, _ := newACPGateway(t, nil, "SUB2API_FAKE_STOP_FILE="+acpShellQuote(stopFile))
		mgr, err := svc.mistralACPRuntime(t.Context())
		require.NoError(t, err)
		mgr.idleTimeout = 180 * time.Millisecond
		mgr.keepaliveInterval = 35 * time.Millisecond

		// 1. Metadata-only usage_update every 25ms keeps stream alive past 180ms idleTimeout while emitting : keepalive.
		input := acpChat("keepalive-meta", true)
		c, account := mistralSvcContext(input), mistralSvcAccount(mistralModeVibeACP, nil)
		var result *OpenAIForwardResult
		var fwErr error
		ctx, finish := svc.beginMistralForward(t.Context(), c, account, time.Now(), "mistral-small-latest", &result, &fwErr)
		resp, err := svc.sendMistralCCUpstreamRequest(ctx, c, account, mistralSvcTarget, []byte(input), true, "account-key", "", nil)
		require.NoError(t, err)

		var lines []string
		doneRead := make(chan error, 1)
		go func() {
			sc := bufio.NewScanner(resp.Body)
			for sc.Scan() {
				lines = append(lines, sc.Text())
			}
			doneRead <- sc.Err()
		}()
		time.Sleep(300 * time.Millisecond)
		require.NoError(t, os.WriteFile(stopFile, []byte("done"), 0600))
		require.NoError(t, recvACP(t, doneRead, "keepalive stream read"))
		require.NoError(t, resp.Body.Close())
		finish()

		var nonEmpty []string
		keepalives := 0
		for _, line := range lines {
			if line == "" {
				continue
			}
			nonEmpty = append(nonEmpty, line)
			if line == ": keepalive" {
				keepalives++
			}
		}
		require.NotEmpty(t, nonEmpty)
		require.True(t, strings.HasPrefix(nonEmpty[0], "data: "), "first frame must be semantic data, never keepalive")
		require.GreaterOrEqual(t, keepalives, 1, "expected serialized keepalive comments after first output")
		require.Equal(t, "data: [DONE]", nonEmpty[len(nonEmpty)-1])

		// 2. When real activity stops after first output, keepalives alone must NOT prevent errACPIdleTimeout.
		stallInput := acpChat("keepalive-stall", true)
		c2 := mistralSvcContext(stallInput)
		var res2 *OpenAIForwardResult
		var fwErr2 error
		ctx2, finish2 := svc.beginMistralForward(t.Context(), c2, account, time.Now(), "mistral-small-latest", &res2, &fwErr2)
		resp2, err := svc.sendMistralCCUpstreamRequest(ctx2, c2, account, mistralSvcTarget, []byte(stallInput), true, "account-key", "", nil)
		require.NoError(t, err)
		_, readErr := io.ReadAll(resp2.Body)
		_ = resp2.Body.Close()
		finish2()
		require.ErrorIs(t, readErr, errACPIdleTimeout)

		// 3. When a reader pauses so a later semantic chunk blocks in pw.Write, the independent
		// idle watchdog still expires and aborts the blocked write with errACPIdleTimeout BEFORE
		// the reader resumes (zero deadlock, no generic errMistralStreamInterrupted).
		blockInput := acpChat("emit-block-idle", true)
		c3 := mistralSvcContext(blockInput)
		var res3 *OpenAIForwardResult
		var fwErr3 error
		ctx3, finish3 := svc.beginMistralForward(t.Context(), c3, account, time.Now(), "mistral-small-latest", &res3, &fwErr3)
		resp3, err := svc.sendMistralCCUpstreamRequest(ctx3, c3, account, mistralSvcTarget, []byte(blockInput), true, "account-key", "", nil)
		require.NoError(t, err)
		acpBody3, ok := resp3.Body.(*mistralACPBody)
		require.True(t, ok)
		reader3 := bufio.NewReader(resp3.Body)
		firstLine3, err := reader3.ReadString('\n')
		require.NoError(t, err)
		require.Contains(t, firstLine3, "first")
		// Wait for produce to finish while the reader stays paused, proving the watchdog
		// aborted the blocked pw.Write before any further read occurred.
		select {
		case <-acpBody3.done:
		case <-time.After(2 * time.Second):
			require.FailNow(t, "idle watchdog did not abort blocked emit before reader resumed")
		}
		rest3, readErr3 := io.ReadAll(reader3)
		_ = resp3.Body.Close()
		finish3()
		require.ErrorIs(t, readErr3, errACPIdleTimeout)
		require.NotErrorIs(t, readErr3, errMistralStreamInterrupted)
		require.NotContains(t, string(rest3), "second-blocked")
		require.NotContains(t, string(rest3), "[DONE]")
	})

	t.Run("pre-output, withheld, physical body read, and cold setup idle timeouts plus zero disable", func(t *testing.T) {
		// Pre-output (streaming & non-streaming) and withheld required-tool stalls hit errACPIdleTimeout.
		svc, _ := newACPGateway(t, func(r *http.Request) (*http.Response, error) {
			pr, pw := io.Pipe()
			go func() {
				defer pw.Close()
				_, _ = io.WriteString(pw, "data: {\"id\":\"cmpl-slow\",\"model\":\"mistral-small-2603\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")
				<-r.Context().Done()
			}()
			return &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {"text/event-stream"}}, Body: pr}, nil
		})
		mgr, err := svc.mistralACPRuntime(t.Context())
		require.NoError(t, err)
		mgr.idleTimeout = 150 * time.Millisecond
		mgr.keepaliveInterval = 30 * time.Millisecond

		_, _, _, err = acpSend(t.Context(), svc, mistralSvcTarget, acpChat("hold", false))
		require.ErrorIs(t, err, errACPIdleTimeout)

		_, _, _, err = acpSend(t.Context(), svc, mistralSvcTarget, acpChat("hold", true))
		require.ErrorIs(t, err, errACPIdleTimeout)

		withheldReq := `{"model":"mistral-small-latest","stream":true,"tool_choice":"required","tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"withheld-stall"}]}`
		_, _, _, err = acpSend(t.Context(), svc, mistralSvcTarget, withheldReq)
		require.ErrorIs(t, err, errACPIdleTimeout)

		// Per-attempt physical body read idle timeout hits errACPUpstreamIdleTimeout.
		_, _, _, err = acpSend(t.Context(), svc, mistralSvcTarget, acpChat("slow-body", false))
		require.ErrorIs(t, err, errACPUpstreamIdleTimeout)

		// Non-200 paced chunked error body refreshes per-attempt idle timer across >1x idleTimeout
		// without false errACPUpstreamIdleTimeout, while a stalled non-200 body fails with
		// errACPUpstreamIdleTimeout and preserves the observed HTTP status.
		var errBodyMode atomic.Int32 // 0=paced, 1=stalled
		non200Svc, _ := newACPGateway(t, func(r *http.Request) (*http.Response, error) {
			pr, pw := io.Pipe()
			mode := errBodyMode.Load()
			go func() {
				defer pw.Close()
				if mode == 0 {
					parts := []string{`{"code":1300,`, `"message":`, `"paced `, `upstream `, `error"}`}
					for _, part := range parts {
						time.Sleep(60 * time.Millisecond)
						if _, werr := io.WriteString(pw, part); werr != nil {
							return
						}
					}
					return
				}
				_, _ = io.WriteString(pw, `{"code":1300,"message":"stalled `)
				<-r.Context().Done()
			}()
			return &http.Response{
				StatusCode: http.StatusTooManyRequests,
				Header:     http.Header{"Content-Type": {"application/json"}, "X-Request-Id": {"req-non200"}},
				Body:       pr,
			}, nil
		})
		non200Mgr, err := non200Svc.mistralACPRuntime(t.Context())
		require.NoError(t, err)
		non200Mgr.idleTimeout = 150 * time.Millisecond

		errBodyMode.Store(0) // 5 x 60ms = 300ms > 150ms total, each gap 60ms < 150ms
		status429, raw429, _, err := acpSend(t.Context(), non200Svc, mistralSvcTarget, acpChat("paced-429", false))
		require.NoError(t, err)
		require.Equal(t, http.StatusTooManyRequests, status429)
		require.Equal(t, int64(1300), gjson.GetBytes(raw429, "error.code").Int())

		errBodyMode.Store(1)
		parsedStall, err := parseMistralChatRequest([]byte(acpChat("stalled-429", false)))
		require.NoError(t, err)
		account := mistralSvcAccount(mistralModeVibeACP, nil)
		turnStall, err := non200Svc.buildMistralACPTurn(t.Context(), account, parsedStall, 64)
		require.NoError(t, err)
		turnStall.targetURL, turnStall.apiKey, turnStall.configHash = mistralSvcTarget, "account-key", mistralACPConfigHash(turnStall)
		stallRes, stallErr := non200Mgr.runTurn(t.Context(), &turnStall, func(context.Context, string, string, []acpToolCall) error { return nil })
		require.ErrorIs(t, stallErr, errACPUpstreamIdleTimeout)
		require.Len(t, stallRes.attempts, 1)
		require.Equal(t, http.StatusTooManyRequests, stallRes.attempts[0].statusCode)
		require.NotNil(t, stallRes.attempts[0].classified)
		require.Equal(t, http.StatusTooManyRequests, stallRes.attempts[0].classified.httpStatus)

		// Cold setup timeout on session/new hits errACPIdleTimeout & context.DeadlineExceeded while caller ctx active.
		hangSvc, _ := newACPGateway(t, nil, "SUB2API_FAKE_HANG_SESSION_NEW=1")
		hangMgr, err := hangSvc.mistralACPRuntime(t.Context())
		require.NoError(t, err)
		hangMgr.idleTimeout = 150 * time.Millisecond
		_, _, _, err = acpSend(t.Context(), hangSvc, mistralSvcTarget, acpChat("shapes", false))
		require.ErrorIs(t, err, errACPIdleTimeout)
		require.ErrorIs(t, err, context.DeadlineExceeded)
		require.NoError(t, t.Context().Err())

		// Zero idleTimeout and zero keepaliveInterval cleanly disable both without spurious timeouts or comments.
		stopZero := filepath.Join(t.TempDir(), "stop-zero")
		zeroSvc, _ := newACPGateway(t, nil, "SUB2API_FAKE_STOP_FILE="+acpShellQuote(stopZero))
		zeroMgr, err := zeroSvc.mistralACPRuntime(t.Context())
		require.NoError(t, err)
		require.Zero(t, zeroMgr.idleTimeout)
		require.Zero(t, zeroMgr.keepaliveInterval)
		go func() {
			time.Sleep(80 * time.Millisecond)
			_ = os.WriteFile(stopZero, []byte("done"), 0600)
		}()
		status, raw, _, err := acpSend(t.Context(), zeroSvc, mistralSvcTarget, acpChat("keepalive-meta", true))
		require.NoError(t, err)
		require.Equal(t, http.StatusOK, status)
		require.NotContains(t, string(raw), ": keepalive")
		require.Contains(t, string(raw), "data: [DONE]")
	})
}

func TestMistralACPDiagnosticsPipePrecedenceAndLogs(t *testing.T) {
	// 1. acpRPCError.Error includes redacted message context when present and redacts secrets.
	emptyRPC := (&acpRPCError{Code: -32603}).Error()
	require.Contains(t, emptyRPC, "-32603")
	withMsgRPC := (&acpRPCError{Code: -32603, Message: "detail with Bearer topsecret123456"}).Error()
	require.Contains(t, withMsgRPC, "-32603")
	require.Greater(t, len(withMsgRPC), len(emptyRPC))
	require.NotContains(t, withMsgRPC, "topsecret123456")

	// 2. mistralSafeTurnError preserves wrapped chains via Unwrap() while redacting credentials.
	account := mistralSvcAccount(mistralModeVibeACP, nil)
	joined := errors.Join(fmt.Errorf("failed using sk-mistral-secret: %w", context.Canceled), errACPDrainTimeout)
	safeJoined := mistralSafeTurnError(account, joined)
	require.NotContains(t, safeJoined.Error(), "sk-mistral-secret")
	require.ErrorIs(t, safeJoined, context.Canceled)
	require.ErrorIs(t, safeJoined, errACPDrainTimeout)

	// 3. Distinct worker close causes: malformed JSON, invalid RPC ID, scanner ErrTooLong, stdin write failure, and exit code.
	for _, tc := range []struct {
		prompt string
		check  func(t *testing.T, err error)
	}{
		{"bad-json", func(t *testing.T, err error) {
			var syntaxErr *json.SyntaxError
			require.ErrorAs(t, err, &syntaxErr)
		}},
		{"bad-rpc-id", func(t *testing.T, err error) {
			require.ErrorIs(t, err, errACPInvalidRPCID)
			var typeErr *json.UnmarshalTypeError
			require.ErrorAs(t, err, &typeErr)
		}},
		{"oversize-line", func(t *testing.T, err error) {
			require.ErrorIs(t, err, bufio.ErrTooLong)
		}},
	} {
		t.Run(tc.prompt, func(t *testing.T) {
			svc, _ := newACPGateway(t, nil)
			_, _, _, err := acpSend(t.Context(), svc, mistralSvcTarget, acpChat(tc.prompt, false))
			require.Error(t, err)
			tc.check(t, err)
		})
	}

	t.Run("stdin write failure in production launchWorker writer preserves underlying OS write error", func(t *testing.T) {
		closedMarker := filepath.Join(t.TempDir(), "stdin-closed")
		svc, _ := newACPGateway(t, nil,
			"SUB2API_FAKE_CLOSE_STDIN_ON_NEW=1",
			"SUB2API_FAKE_STDIN_CLOSED="+acpShellQuote(closedMarker),
		)
		mgr, err := svc.mistralACPRuntime(t.Context())
		require.NoError(t, err)
		mgr.mu.Lock()
		require.Len(t, mgr.workers, 1)
		worker := mgr.workers[0]
		mgr.mu.Unlock()

		// Trigger session/new so the real fake agent closes its stdin while staying alive (stdout stays open).
		_, call := worker.rpc(mgr)
		newCtx, cancelNew := context.WithCancel(t.Context())
		defer cancelNew()
		go func() {
			_ = call(newCtx, "session/new", map[string]any{"cwd": filepath.Join(worker.home, "cwd"), "mcpServers": []any{}}, nil)
		}()
		require.Eventually(t, func() bool {
			_, statErr := os.Stat(closedMarker)
			return statErr == nil
		}, 10*time.Second, 10*time.Millisecond)
		cancelNew()

		// Now issue a real RPC write through launchWorker's production stdin writer goroutine -> hits real EPIPE.
		writeErr := call(t.Context(), "session/close", map[string]any{"sessionId": "s-broken"}, nil)
		require.Error(t, writeErr)
		require.ErrorIs(t, writeErr, syscall.EPIPE)
		require.ErrorIs(t, worker.closeCause(mgr), syscall.EPIPE)
	})

	t.Run("unexpected process exit preserves ExitCode, stderr tail, and structured log fields", func(t *testing.T) {
		sink := captureACPLogs(t)
		svc, _ := newACPGateway(t, nil, "SUB2API_FAKE_EXIT_CODE=7", "SUB2API_FAKE_EXIT_STDERR="+acpShellQuote("fatal crash tail with Bearer secret999"))
		_, _, _, err := acpSend(t.Context(), svc, mistralSvcTarget, acpChat("crash", false))
		require.Error(t, err)
		require.ErrorIs(t, err, errACPWorkerStopped)
		var exited interface{ ExitCode() int }
		require.ErrorAs(t, err, &exited)
		require.Equal(t, 7, exited.ExitCode())

		require.Eventually(t, func() bool {
			for _, ev := range sink.snapshot() {
				if _, hasWorker := ev.Fields["worker_id"]; !hasWorker {
					continue
				}
				if _, hasExitCode := ev.Fields["exit_code"]; !hasExitCode {
					continue
				}
				require.Equal(t, "warn", ev.Level)
				require.EqualValues(t, 7, ev.Fields["exit_code"])
				require.NotEmpty(t, ev.Fields["worker_id"])
				require.NotEmpty(t, ev.Fields["exit_error"])
				require.EqualValues(t, 41, ev.Fields["account_id"])
				require.NotEmpty(t, ev.Fields["response_id"])
				stderrVal, _ := ev.Fields["stderr"].(string)
				require.NotEmpty(t, stderrVal)
				require.NotContains(t, stderrVal, "secret999")
				return true
			}
			return false
		}, 5*time.Second, 10*time.Millisecond)
	})

	t.Run("non-200 egress body-read error preserves both HTTP status and read error", func(t *testing.T) {
		bodyBoom := errors.New("socket reset mid error body")
		svc, _ := newACPGateway(t, func(*http.Request) (*http.Response, error) {
			return &http.Response{
				StatusCode: http.StatusBadGateway,
				Header:     http.Header{"Content-Type": {"application/json"}, "X-Request-Id": {"req-502"}},
				Body:       io.NopCloser(io.MultiReader(strings.NewReader(`{"message":"partial bad gw"}`), acpIOFunc(func([]byte) (int, error) { return 0, bodyBoom }))),
			}, nil
		})
		mgr, err := svc.mistralACPRuntime(t.Context())
		require.NoError(t, err)
		parsed, err := parseMistralChatRequest([]byte(acpChat("egress-502", false)))
		require.NoError(t, err)
		turn, err := svc.buildMistralACPTurn(t.Context(), account, parsed, 64)
		require.NoError(t, err)
		turn.targetURL, turn.apiKey, turn.configHash = mistralSvcTarget, "account-key", mistralACPConfigHash(turn)
		res, turnErr := mgr.runTurn(t.Context(), &turn, func(context.Context, string, string, []acpToolCall) error { return nil })
		require.Error(t, turnErr)
		require.ErrorIs(t, turnErr, bodyBoom)
		require.Len(t, res.attempts, 1)
		require.Equal(t, http.StatusBadGateway, res.attempts[0].statusCode)
		require.NotNil(t, res.attempts[0].classified)
		require.Equal(t, http.StatusBadGateway, res.attempts[0].classified.httpStatus)
	})

	t.Run("pipe-close precedence under blocked reads wins over generic interrupted error", func(t *testing.T) {
		releaseFile := filepath.Join(t.TempDir(), "release-overflow")
		svc, _ := newACPGateway(t, nil, "SUB2API_FAKE_RELEASE_OVERFLOW="+acpShellQuote(releaseFile))
		input := acpChat("overflow-blocked", true)
		c := mistralSvcContext(input)
		var res *OpenAIForwardResult
		var fwErr error
		ctx, finish := svc.beginMistralForward(t.Context(), c, account, time.Now(), "mistral-small-latest", &res, &fwErr)
		resp, err := svc.sendMistralCCUpstreamRequest(ctx, c, account, mistralSvcTarget, []byte(input), true, "account-key", "", nil)
		require.NoError(t, err)
		reader := bufio.NewReader(resp.Body)
		first, err := reader.ReadString('\n')
		require.NoError(t, err)
		require.Contains(t, first, "first")
		// Pause reading while triggering >8 MiB queue overflow in the runtime.
		require.NoError(t, os.WriteFile(releaseFile, []byte("go"), 0600))
		time.Sleep(150 * time.Millisecond)
		_, readErr := io.ReadAll(reader)
		_ = resp.Body.Close()
		finish()
		require.ErrorIs(t, readErr, errACPSessionBufferOverflow)
		require.NotErrorIs(t, readErr, errMistralStreamInterrupted)

		// Manager shutdown during blocked read delivers errACPManagerStopped, not errMistralStreamInterrupted.
		svc2, _ := newACPGateway(t, nil)
		input2 := acpChat("keepalive-stall", true)
		c2 := mistralSvcContext(input2)
		var res2 *OpenAIForwardResult
		var fwErr2 error
		ctx2, finish2 := svc2.beginMistralForward(t.Context(), c2, account, time.Now(), "mistral-small-latest", &res2, &fwErr2)
		resp2, err := svc2.sendMistralCCUpstreamRequest(ctx2, c2, account, mistralSvcTarget, []byte(input2), true, "account-key", "", nil)
		require.NoError(t, err)
		reader2 := bufio.NewReader(resp2.Body)
		_, err = reader2.ReadString('\n')
		require.NoError(t, err)
		go svc2.closeMistralRuntime()
		_, readErr2 := io.ReadAll(reader2)
		_ = resp2.Body.Close()
		finish2()
		require.ErrorIs(t, readErr2, errACPManagerStopped)
	})

	t.Run("turn logs carry response_id and counters and downgrade caller cancel to debug", func(t *testing.T) {
		sink := captureACPLogs(t)
		svc, root := newACPGateway(t, func(*http.Request) (*http.Response, error) {
			return mistralTSSE(http.StatusOK, mistralTStream), nil
		})
		status, _, _, err := acpSend(t.Context(), svc, mistralSvcTarget, acpChat("hello", false))
		require.NoError(t, err)
		require.Equal(t, http.StatusOK, status)

		var sawCompleted bool
		for _, ev := range sink.snapshot() {
			if _, ok := ev.Fields["finish_reason"]; !ok {
				continue
			}
			if _, ok := ev.Fields["bridge_activations"]; !ok {
				continue
			}
			sawCompleted = true
			require.Equal(t, "debug", ev.Level)
			require.EqualValues(t, 41, ev.Fields["account_id"])
			require.NotEmpty(t, ev.Fields["response_id"])
			require.Equal(t, "req-1", ev.Fields["request_id"])
			require.Contains(t, ev.Fields, "corrective_hints")
		}
		require.True(t, sawCompleted)

		// Caller cancel logs at debug, not warn.
		cancelCtx, cancel := context.WithCancel(t.Context())
		done := make(chan error, 1)
		go func() {
			_, _, _, callErr := acpSend(cancelCtx, svc, mistralSvcTarget, acpChat("hold", false))
			done <- callErr
		}()
		require.Eventually(t, func() bool {
			data, _ := os.ReadFile(filepath.Join(root, "wire"))
			return strings.Count(string(data), "\nsession/prompt\n") >= 2
		}, 10*time.Second, 10*time.Millisecond)
		cancel()
		require.ErrorIs(t, recvACP(t, done, "caller cancel"), context.Canceled)
		var sawCancelDebug, sawCancelWarn bool
		for _, ev := range sink.snapshot() {
			if _, hasErr := ev.Fields["error"]; !hasErr {
				continue
			}
			if _, hasBridge := ev.Fields["bridge_activations"]; !hasBridge {
				continue
			}
			require.NotEmpty(t, ev.Fields["response_id"])
			require.Contains(t, ev.Fields, "corrective_hints")
			if ev.Level == "debug" {
				sawCancelDebug = true
			} else if ev.Level == "warn" {
				sawCancelWarn = true
			}
		}
		require.True(t, sawCancelDebug, "caller context.Canceled must log at debug")
		require.False(t, sawCancelWarn, "caller context.Canceled must not log at warn")
	})

	t.Run("unsolicited cancelled stopReason fails active caller including frozen-batch ordering", func(t *testing.T) {
		svc, _ := newACPGateway(t, nil)
		_, raw, _, err := acpSend(t.Context(), svc, mistralSvcTarget, acpChat("unsolicited-cancel", false))
		require.ErrorIs(t, err, errACPPromptCancelled)
		require.Empty(t, raw)

		// Deterministic frozen-batch ordering check: when prompt closes with stopReason:"cancelled"
		// alongside a frozen batch while caller ctx is active, runTurn MUST fail with errACPPromptCancelled.
		mCtx, mCancel := context.WithCancel(t.Context())
		defer mCancel()
		m := &mistralACPManager{ctx: mCtx, closingCtx: mCtx, availCh: make(chan struct{}), closedDone: make(chan struct{})}
		wCtx, wCancel := context.WithCancel(mCtx)
		defer wCancel()
		sess := &acpSession{
			accountID:  account.ID,
			configHash: "cfg-cancel",
			prefixHash: "pref-1",
			id:         "s-cancel",
			promptSent: true,
			notify:     make(chan struct{}, 1),
			abortCh:    make(chan struct{}),
			prompt:     acpRPCResult{done: make(chan struct{})},
		}
		pending := &acpPendingCall{
			call:  acpToolCall{id: "Ab12Cd34E", name: "lookup", arguments: json.RawMessage(`{"q":1}`)},
			reply: make(chan json.RawMessage, 1),
		}
		sess.frozenBatch = []*acpPendingCall{pending}
		w := &acpWorker{
			ctx:     wCtx,
			cancel:  wCancel,
			stdin:   &acpNopWriteCloser{},
			state:   acpWorkerParked,
			session: sess,
			write:   make(chan acpWrite, 8),
			pending: map[uint64]*acpRPCResult{},
			done:    make(chan struct{}),
		}
		close(w.done)
		m.workers = []*acpWorker{w}
		m.wg.Add(1)
		turn := &acpTurn{
			account:       account,
			configHash:    "cfg-cancel",
			prefixHash:    "pref-2",
			resumePrefix:  "pref-1",
			resumeCalls:   []acpToolCall{pending.call},
			resumeResults: map[string]json.RawMessage{"Ab12Cd34E": json.RawMessage(`"42"`)},
		}
		// Pre-populate a second batch call AND close prompt with unsolicited stopReason:"cancelled".
		sess.pendingBatch = []*acpPendingCall{{call: acpToolCall{id: "Zz99Yy88X", name: "lookup", arguments: json.RawMessage(`{"q":2}`)}, reply: make(chan json.RawMessage, 1)}}
		sess.prompt.reply = acpRPC{JSONRPC: "2.0", Result: json.RawMessage(`{"stopReason":"cancelled"}`)}
		close(sess.prompt.done)
		go func() {
			for frame := range w.write {
				if frame.ack != nil {
					frame.ack <- errACPWorkerStopped
				}
			}
		}()
		emittedTools := false
		res, turnErr := m.runTurn(t.Context(), turn, func(_ context.Context, kind, _ string, _ []acpToolCall) error {
			if kind == "tools" {
				emittedTools = true
			}
			return nil
		})
		w.closeTransport(m, errACPWorkerStopped)
		m.wg.Wait()
		close(w.write)
		require.ErrorIs(t, turnErr, errACPPromptCancelled)
		require.False(t, emittedTools, "frozen batch must not emit when stopReason is unsolicited cancelled")
		require.Nil(t, res.toolCalls)
	})
}

type acpNopWriteCloser struct{}

func (*acpNopWriteCloser) Write(p []byte) (int, error) { return len(p), nil }
func (*acpNopWriteCloser) Close() error                { return nil }

func TestMistralACPResumedRequiredToolChoice(t *testing.T) {
	svc, _ := newACPGateway(t, func(*http.Request) (*http.Response, error) {
		return nil, errors.New("unexpected upstream request")
	})

	runStepRawChoice := func(rawToolChoice, messages string, stream bool) (int, []byte, error) {
		body := fmt.Sprintf(`{"model":"mistral-small-latest","stream":%t,"tool_choice":%s,"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],"messages":[%s]}`, stream, rawToolChoice, messages)
		status, raw, _, err := acpSend(t.Context(), svc, mistralSvcTarget, body)
		return status, raw, err
	}

	// 1. tool_choice="required" and forced-function resumes without a new tool call must fail with
	// errMistralRequiredToolMissing and withhold text.
	for _, choice := range []struct {
		name string
		raw  string
	}{
		{"required", `"required"`},
		{"forced_function", `{"type":"function","function":{"name":"lookup"}}`},
	} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s_missing_stream_%t", choice.name, stream), func(t *testing.T) {
				msgs := `{"role":"user","content":"tool:lookup"}`
				status, raw, err := runStepRawChoice(choice.raw, msgs, false)
				require.NoError(t, err)
				require.Equal(t, http.StatusOK, status)
				assistant := gjson.GetBytes(raw, "choices.0.message")
				id := assistant.Get("tool_calls.0.id").String()
				require.NotEmpty(t, id)
				msgs += "," + assistant.Raw + fmt.Sprintf(`,{"role":"tool","tool_call_id":%q,"content":"42"}`, id)

				status2, raw2, err2 := runStepRawChoice(choice.raw, msgs, stream)
				require.ErrorIs(t, err2, errMistralRequiredToolMissing)
				require.Zero(t, status2)
				require.Empty(t, raw2, "withheld text must not be flushed when required tool is missing")
			})
		}
	}

	// 2. tool_choice="required" resume WITH a new tool call succeeds.
	msgsChain := `{"role":"user","content":"tool-chain:lookup"}`
	status, raw, err := runStepRawChoice(`"required"`, msgsChain, false)
	require.NoError(t, err)
	require.Equal(t, http.StatusOK, status)
	assistant := gjson.GetBytes(raw, "choices.0.message")
	id1 := assistant.Get("tool_calls.0.id").String()
	msgsChain += "," + assistant.Raw + fmt.Sprintf(`,{"role":"tool","tool_call_id":%q,"content":"first"}`, id1)
	status, raw, err = runStepRawChoice(`"required"`, msgsChain, false)
	require.NoError(t, err)
	require.Equal(t, http.StatusOK, status)
	require.Equal(t, "tool_calls", gjson.GetBytes(raw, "choices.0.finish_reason").String())

	// 3. tool_choice="auto" resume streams the first resumed text chunk incrementally BEFORE
	// the fake agent completes the resumed turn.
	endGate := filepath.Join(t.TempDir(), "resume-end-gate")
	releaseEnd := sync.OnceFunc(func() { _ = os.WriteFile(endGate, []byte("done"), 0600) })
	t.Cleanup(releaseEnd)
	autoSvc, _ := newACPGateway(t, func(*http.Request) (*http.Response, error) {
		return nil, errors.New("unexpected upstream request")
	}, "SUB2API_FAKE_RESUME_END_GATE="+acpShellQuote(endGate))
	autoReq1 := `{"model":"mistral-small-latest","stream":false,"tool_choice":"auto","tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"tool:lookup"}]}`
	status, raw, _, err = acpSend(t.Context(), autoSvc, mistralSvcTarget, autoReq1)
	require.NoError(t, err)
	require.Equal(t, http.StatusOK, status)
	assistantAuto := gjson.GetBytes(raw, "choices.0.message")
	idAuto := assistantAuto.Get("tool_calls.0.id").String()
	autoReq2 := fmt.Sprintf(`{"model":"mistral-small-latest","stream":true,"tool_choice":"auto","tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"tool:lookup"},%s,{"role":"tool","tool_call_id":%q,"content":"42"}]}`, assistantAuto.Raw, idAuto)
	account := mistralSvcAccount(mistralModeVibeACP, nil)
	cAuto := mistralSvcContext(autoReq2)
	var autoRes *OpenAIForwardResult
	var autoErr error
	autoCtx, finishAuto := autoSvc.beginMistralForward(t.Context(), cAuto, account, time.Now(), "mistral-small-latest", &autoRes, &autoErr)
	respAuto, err := autoSvc.sendMistralCCUpstreamRequest(autoCtx, cAuto, account, mistralSvcTarget, []byte(autoReq2), true, "account-key", "", nil)
	require.NoError(t, err)
	readerAuto := bufio.NewReader(respAuto.Body)
	// First chunk must arrive while endGate is still absent (proving immediate streaming without withholding).
	firstCh := make(chan string, 1)
	go func() {
		line, rerr := readerAuto.ReadString('\n')
		if rerr != nil {
			firstCh <- "ERR:" + rerr.Error()
			return
		}
		firstCh <- line
	}()
	firstLineAuto := recvACP(t, firstCh, "immediate resumed auto chunk")
	require.Contains(t, firstLineAuto, "tool result 42")
	releaseEnd()
	restAuto, err := io.ReadAll(readerAuto)
	require.NoError(t, err)
	require.NoError(t, respAuto.Body.Close())
	finishAuto()
	require.Contains(t, firstLineAuto+string(restAuto), "data: [DONE]")
}
