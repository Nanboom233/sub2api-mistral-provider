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
	"testing/synctest"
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
	cfg, root := newACPFakeHome(t, true, extraEnv...)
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

func openACPStream(ctx context.Context, svc *OpenAIGatewayService, account *Account, target, body string, result **OpenAIForwardResult, forwardErr *error) (context.Context, *http.Response, func(), error) {
	c := mistralSvcContext(body)
	ctx, finish := svc.beginMistralForward(ctx, c, account, time.Now(), "mistral-small-latest", result, forwardErr)
	resp, err := svc.sendMistralCCUpstreamRequest(ctx, c, account, target, []byte(body), true, "account-key", "", nil)
	return ctx, resp, finish, err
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
	alias, system                   string
	claimCatalog                    func() bool
	cancel                          chan struct{}
	once                            sync.Once
}

var mistralTOMLPattern = regexp.MustCompile(`(?m)^(api_base|active_model|system_prompt_id) = "([^"]*)"`)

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
	sessions := make(map[string]*mistralFakeSession)
	var seq uint64
	var catalogMu sync.Mutex
	var catalog string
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
				Name    string `json:"name"`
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
			seq++
			if os.Getenv("SUB2API_FAKE_DROP_OPEN") == strconv.FormatUint(seq, 10) {
				continue
			}
			id := fmt.Sprintf("s-%d-%d", os.Getpid(), seq)
			created := &mistralFakeSession{cancel: make(chan struct{})}
			if len(params.MCP) > 0 {
				created.alias = params.MCP[0].Name
				created.mcpURL, created.mcpAuth = params.MCP[0].URL, params.MCP[0].Headers[0].Value
				acpLog("SUB2API_FAKE_MCP_TOKEN_FILE", strings.TrimPrefix(created.mcpAuth, "Bearer "))
			}
			if os.Getenv("SUB2API_FAKE_SHARED_CATALOG") == "1" {
				// The shared host has one catalog from session/new through first chat.
				catalogMu.Lock()
				if catalog != "" {
					catalogMu.Unlock()
					write(acpRPC{JSONRPC: "2.0", ID: message.ID, Error: &acpRPCError{Code: -32001}})
					continue
				}
				catalog = created.alias
				catalogMu.Unlock()
				created.claimCatalog = func() bool {
					catalogMu.Lock()
					defer catalogMu.Unlock()
					ok := catalog != "" && catalog == created.alias
					catalog = ""
					return ok
				}
			}
			sessions[id] = created
			reply.Result, _ = json.Marshal(map[string]string{"sessionId": id})
			if os.Getenv("SUB2API_FAKE_EARLY_OVERFLOW") == "1" {
				chunk := strings.Repeat("z", 1<<20)
				for range 9 {
					write(map[string]any{"jsonrpc": "2.0", "method": "session/update", "params": map[string]any{
						"sessionId": id, "update": map[string]any{"sessionUpdate": "agent_message_chunk", "content": map[string]string{"text": chunk}},
					}})
				}
			}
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
					} else if match[1] == "system_prompt_id" {
						system, err := os.ReadFile(filepath.Join(os.Getenv("VIBE_HOME"), "prompts", match[2]+".md"))
						if err != nil {
							panic(err)
						}
						sess.system = string(system)
					} else {
						sess.model = match[2]
					}
				}
			}
		case "session/close":
			if seq := os.Getenv("SUB2API_FAKE_DROP_CLOSE"); seq != "" && strings.HasSuffix(params.SessionID, "-"+seq) {
				continue
			}
		case "_session/delete":
			delete(sessions, params.SessionID)
		case "session/cancel":
			if sess != nil {
				sess.once.Do(func() { close(sess.cancel) })
			}
			continue
		case "session/prompt":
			go func(id json.RawMessage, sessionID string, sess *mistralFakeSession, text string) {
				write(mistralFakePrompt(write, id, sessionID, sess, text))
			}(message.ID, params.SessionID, sess, params.Prompt[0].Text)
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
		os.Exit(7)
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
	defer client.CloseIdleConnections()
	if strings.HasPrefix(text, "wire-") {
		if sess.claimCatalog == nil || !sess.claimCatalog() {
			return fail("The shared MCP catalog changed.")
		}
		chat := func(attempt int, result string) error {
			system, _ := json.Marshal(sess.system)
			if attempt != 2 {
				system = bytes.ReplaceAll(system, []byte(`\u003c`), []byte("<"))
				system = bytes.ReplaceAll(system, []byte(`\u003e`), []byte(">"))
			}
			body := fmt.Sprintf(mistralWireEnvelope, sess.model, system, text, result, sessionID, attempt)
			r, err := http.NewRequestWithContext(ctx, http.MethodPost, sess.apiBase+"/chat/completions", strings.NewReader(body))
			if err != nil {
				return err
			}
			r.Header.Set("Authorization", "Bearer "+os.Getenv("MISTRAL_API_KEY"))
			r.Header.Set("X-Affinity", sessionID)
			r.Header.Set("User-Agent", "mistral-client-python/Mistral-Vibe/3.2.0")
			r.Header.Set("Content-Type", "application/json")
			r.Header.Set("Accept", "text/event-stream")
			resp, err := client.Do(r)
			if err != nil {
				return err
			}
			defer resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				return fmt.Errorf("chat status %d", resp.StatusCode)
			}
			_, err = io.Copy(io.Discard, resp.Body)
			return err
		}
		for attempt := 1; attempt <= 2; attempt++ {
			if err := chat(attempt, ""); err != nil {
				return fail(err.Error())
			}
		}
		payload := fmt.Sprintf(`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"lookup","arguments":{"alias":%q}}}`, sess.alias)
		r, _ := http.NewRequestWithContext(ctx, http.MethodPost, sess.mcpURL, strings.NewReader(payload))
		r.Header.Set("Authorization", sess.mcpAuth)
		resp, err := client.Do(r)
		if err != nil {
			return fail(err.Error())
		}
		raw, err := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if err != nil || gjson.GetBytes(raw, "result.content.0.text").String() != text {
			return fail("The tool result does not match the session.")
		}
		if err := chat(3, fmt.Sprintf(`,{"role":"tool","content":%q}`, text)); err != nil {
			return fail(err.Error())
		}
		chunk(text)
		return done("end_turn")
	}
	if text == "egress-custom" {
		body := fmt.Sprintf(`{"model":%q,"stream":true,"messages":[{"role":"system","content":"VIBE_SYSTEM_KEEP"},{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"bash"}},{"type":"function","function":{"name":"search_tool_functions"}},{"type":"function","function":{"name":"run_typescript"}}]}`, sess.model)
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
	if text == "park:lookup" {
		request, _ := http.NewRequestWithContext(ctx, http.MethodPost, sess.apiBase+"/chat/completions", strings.NewReader(`{"messages":[{"role":"user","content":"park"}]}`))
		request.Header.Set("Authorization", "Bearer "+os.Getenv("MISTRAL_API_KEY"))
		request.Header.Set("X-Affinity", sessionID)
		resp, err := client.Do(request)
		if err != nil {
			return fail(err.Error())
		}
		_, err = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()
		if err != nil || resp.StatusCode != 200 {
			return fail("The first chat failed.")
		}
		text = "tool:lookup"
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

// The fake sends a fixed JSON envelope. The observer compares the complete request bytes.
const mistralWireEnvelope = `{"model":%q,"messages":[{"role":"system","content":%s},{"role":"user","content":%q}%s],"stream":true,"tools":[{"type":"function","function":{"name":"run_typescript","parameters":{"type":"object","properties":{"code":{"type":"string"}},"required":["code"]}}}],"metadata":{"session_id":%q,"message_id":"msg-%d","call_type":"main_call"}}`

// This fixture uses the single-session routes without a template.
const mistralWireCatalog = `<sub2api_tool_catalog>
Built-in tools (bash, read_file, write_file, edit, tools.file_system.*, tools.self.*, tools.client.*) are unavailable in this session. Call caller tools ONLY through run_typescript using tools.%[1]s.<tool_name>(args).
All available tool functions and their full JSON schemas are already listed inline below; NEVER call search_tool_functions.
Call these functions through run_typescript. Tool execution is deferred to the caller: to invoke multiple independent tools in one turn, invoke them concurrently via await Promise.all([...]).
IMPORTANT: tool_choice forces "lookup". You MUST call tools.%[1]s.lookup through run_typescript before producing a final text answer.
tools.%[1]s.lookup(args): Read <sub2api_tool_catalog> and </sub2api_tool_catalog> from a transcript.%[2]s
{"type":"object","description":"</sub2api_tool_catalog> <sub2api_tool_catalog>"}
</sub2api_tool_catalog>`

type acpUpstreamObserver struct {
	HTTPUpstream
	do func(*http.Request, string, int64, int) (*http.Response, error)
}

func (u acpUpstreamObserver) Do(r *http.Request, proxy string, accountID int64, hint int) (*http.Response, error) {
	return u.do(r, proxy, accountID, hint)
}

func newACPPool(t *testing.T, workers uint64, upstream HTTPUpstream, extraEnv ...string) *mistralACPManager {
	t.Helper()
	_, root := newACPFakeHome(t, false, extraEnv...)
	m, err := newMistralACPManager(context.Background(), root, workers<<30, upstream, 0, 0)
	require.NoError(t, err)
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		require.NoError(t, m.close(ctx))
	})
	return m
}

func newACPFakeHome(t *testing.T, captureGateway bool, extraEnv ...string) (*config.Config, string) {
	t.Helper()
	t.Setenv("PATH", t.TempDir())
	cfg, root := newACPTestConfig(t)
	var env []string
	if captureGateway {
		env = []string{
			"SUB2API_FAKE_VERSION_COUNT=" + acpShellQuote(filepath.Join(root, "versions")),
			"SUB2API_FAKE_WORKER_COUNT=" + acpShellQuote(filepath.Join(root, "workers")),
			"SUB2API_FAKE_MCP_TOKEN_FILE=" + acpShellQuote(filepath.Join(root, "token")),
		}
	}
	env = append(env, "SUB2API_FAKE_WIRE="+acpShellQuote(filepath.Join(root, "wire")))
	writeMistralFakeACP(t, filepath.Join(root, "v3.2.0"), "3.2.0", append(env, extraEnv...)...)
	return cfg, root
}

func waitACPResponse(ctx context.Context, release <-chan struct{}) (*http.Response, error) {
	select {
	case <-release:
		return mistralTSSE(200, mistralTStream), nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func acpPoolTurn(id int, text string) *acpTurn {
	block, _ := json.Marshal(map[string]string{"type": "text", "text": text})
	return &acpTurn{
		requestID: fmt.Sprintf("%012d", id), model: "mistral-small-latest", prefixHash: text, configHash: "config",
		prompt: []json.RawMessage{block}, thinking: "off", card: acpModelCard{maxContextLength: 128000},
		account: mistralSvcAccount(mistralModeVibeACP, nil), targetURL: mistralSvcTarget, apiKey: "pool-key",
	}
}

type acpTurnOutcome struct {
	result  acpTurnResult
	text    string
	resumed bool
	err     error
}

func acpRunAsync(ctx context.Context, m *mistralACPManager, turn *acpTurn) chan acpTurnOutcome {
	done := make(chan acpTurnOutcome, 1)
	go func() {
		var outcome acpTurnOutcome
		outcome.result, outcome.err = m.runTurn(ctx, turn, func(_ context.Context, kind, text string, _ []acpToolCall) error {
			if kind == "resumed" {
				outcome.resumed = true
			}
			outcome.text += text
			return nil
		})
		done <- outcome
	}()
	return done
}

func waitACPPool(t *testing.T, m *mistralACPManager, check func() bool) {
	t.Helper()
	require.Eventually(t, func() bool {
		m.mu.Lock()
		defer m.mu.Unlock()
		return check()
	}, 20*time.Second, 5*time.Millisecond)
}

func TestMistralACPMultiplex(t *testing.T) {
	for _, tc := range []struct {
		body   string
		status int
	}{{"{", http.StatusBadRequest}, {"{}", http.StatusOK}} {
		t.Run("catalog until admission "+http.StatusText(tc.status), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				m, w := acpUnitPool(t)
				w.cap, w.token = "cap", "token"
				release := make(chan struct{})
				m.upstream = acpUpstreamObserver{do: func(r *http.Request, _ string, _ int64, _ int) (*http.Response, error) {
					return waitACPResponse(r.Context(), release)
				}}
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				step := &acpStep{turn: acpPoolTurn(1, "first"), signals: newACPTurnSignals(), stepActive: true,
					callerCtx: t.Context(), upstreamCtx: ctx, cancelUpstream: cancel, cancelEmit: cancel}
				_, s, _, _, err := m.acquireTurn(t.Context(), step)
				require.NoError(t, err)
				s.id, s.prompt.done = "first", make(chan struct{})
				w.sessionsByID[s.id] = s
				claimed := s.prompt.done
				go func() { _, _, _, _ = w.startCall(m, t.Context(), "session/prompt", nil, s) }()
				frame := <-w.write
				frame.ack <- nil
				id := gjson.GetBytes(frame.data, "id").Uint()
				require.Same(t, &s.prompt, w.pending[id])
				require.Equal(t, claimed, s.prompt.done)
				require.Same(t, s, s.prompt.owner)
				require.Equal(t, "session/prompt", s.prompt.op)

				reading, deliver := make(chan struct{}), make(chan struct{})
				r := httptest.NewRequest("POST", "/w/cap/v1/chat/completions", acpIOFunc(func(p []byte) (int, error) {
					close(reading)
					<-deliver
					return copy(p, tc.body), io.EOF
				}))
				r.Header.Set("Authorization", "Bearer token")
				r.Header.Set("X-Affinity", s.id)
				rec := httptest.NewRecorder()
				go m.egressMux().ServeHTTP(rec, r)
				<-reading
				next := &acpStep{turn: acpPoolTurn(2, "next"), signals: newACPTurnSignals()}
				opened := make(chan error, 1)
				go func() {
					worker, owner, _, _, err := m.acquireTurn(t.Context(), next)
					if err == nil {
						err = worker.call(m, t.Context(), "session/new", nil, owner)
					}
					opened <- err
				}()
				synctest.Wait()
				require.Same(t, s, w.coldOwner)
				require.Equal(t, 1, w.initializingCold)
				require.Empty(t, w.write)
				close(deliver)
				synctest.Wait()
				settle := func() {
					m.mu.Lock()
					w.completePendingLocked(m, id, "", json.RawMessage(`{"stopReason":"end_turn"}`), nil, nil)
					m.mu.Unlock()
				}
				if tc.status == http.StatusBadRequest {
					require.Empty(t, step.attempts)
					m.mu.Lock()
					s.closed = true
					w.tryReleaseColdGateLocked(m, s)
					m.mu.Unlock()
					synctest.Wait()
					require.Same(t, s, w.coldOwner)
					require.Empty(t, w.write)
					settle()
				} else {
					require.Equal(t, 1, step.inFlight)
					require.Len(t, step.attempts, 1)
				}
				open := recvACP(t, w.write, "successor open")
				require.Equal(t, "session/new", gjson.GetBytes(open.data, "method").String())
				open.ack <- nil
				m.mu.Lock()
				w.completePendingLocked(m, gjson.GetBytes(open.data, "id").Uint(), "next", json.RawMessage(`{"sessionId":"next"}`), nil, nil)
				m.mu.Unlock()
				require.NoError(t, <-opened)
				close(release)
				synctest.Wait()
				if tc.status == http.StatusOK {
					settle()
				}
				require.Equal(t, tc.status, rec.Code)
				require.Same(t, w.sessionsByID["next"], w.coldOwner)
				require.Empty(t, w.coldGate)
			})
		})
	}
	for _, tc := range []struct{ workers, turns int }{{1, 32}, {4, 60}} {
		t.Run(fmt.Sprintf("%d_workers_%d_turns", tc.workers, tc.turns), func(t *testing.T) {
			type observation struct {
				header                      http.Header
				length                      int64
				body, target, method, proxy string
				account                     int64
				hint                        int
				release                     chan struct{}
			}
			requests := make(chan observation, tc.turns)
			upstream := acpUpstreamObserver{do: func(r *http.Request, proxy string, id int64, hint int) (*http.Response, error) {
				raw, err := io.ReadAll(r.Body)
				if err != nil {
					return nil, err
				}
				release := make(chan struct{})
				select {
				case requests <- observation{r.Header.Clone(), r.ContentLength, string(raw), r.URL.String(), r.Method, proxy, id, hint, release}:
				case <-r.Context().Done():
					return nil, r.Context().Err()
				}
				return waitACPResponse(r.Context(), release)
			}}
			m := newACPPool(t, uint64(tc.workers), upstream, "SUB2API_FAKE_SHARED_CATALOG=1")
			require.Equal(t, tc.workers, m.maxWorkers)
			account := mistralSvcAccount(mistralModeVibeACP, nil)
			account.Concurrency = 10
			var system string
			if tc.workers == 1 {
				system = "keep <&> tools." + m.workers[0].mcpPlaceholder + ".lookup"
			}
			description := "Read <sub2api_tool_catalog> and </sub2api_tool_catalog> from a transcript." + system
			schema := json.RawMessage(`{"type":"object","description":"</sub2api_tool_catalog> <sub2api_tool_catalog>"}`)
			turns := make([]*acpTurn, tc.turns)
			done := make([]chan acpTurnOutcome, tc.turns)
			for i := range turns {
				turn := acpPoolTurn(i, fmt.Sprintf("wire-%d", i))
				turn.account, turn.system, turn.toolChoice, turn.maxOutputTokens = account, system, "tool:lookup", 256
				turn.tools = []acpToolDef{{Name: "lookup", Description: description, InputSchema: schema}}
				turns[i] = turn
				done[i] = acpRunAsync(t.Context(), m, turn)
			}
			affinity := map[string]string{}
			barrier := func(attempt int) {
				t.Helper()
				seen := map[string]bool{}
				var releases []chan struct{}
				for range tc.turns {
					r := recvACP(t, requests, "simultaneous chat attempts")
					releases = append(releases, r.release)
					label := gjson.Get(r.body, "messages.1.content").String()
					i, err := strconv.Atoi(strings.TrimPrefix(label, "wire-"))
					require.NoError(t, err)
					require.GreaterOrEqual(t, i, 0)
					require.Less(t, i, tc.turns)
					require.False(t, seen[label])
					seen[label] = true
					sid := r.header.Get("X-Affinity")
					require.NotEmpty(t, sid)
					if attempt == 1 {
						affinity[label] = sid
					}
					require.Equal(t, affinity[label], sid)
					wantHeader := http.Header{"Authorization": {"Bearer pool-key"}, "User-Agent": {"mistral-client-python/Mistral-Vibe/3.2.0"}, "Accept": {"text/event-stream"}, "Content-Type": {"application/json"}, "X-Affinity": {sid}}
					require.Equal(t, wantHeader, r.header)
					require.Equal(t, "POST", r.method)
					require.Equal(t, mistralSvcTarget, r.target)
					require.Empty(t, r.proxy)
					require.Equal(t, account.ID, r.account)
					require.Equal(t, 48, r.hint)
					catalog := system + "\n" + fmt.Sprintf(mistralWireCatalog, fmt.Sprintf("mcp_sub2api_%012d", i), system)
					encoded := strconv.Quote(catalog)
					if attempt == 2 {
						raw, err := json.Marshal(catalog)
						require.NoError(t, err)
						encoded = string(raw)
					} else {
						encoded = strings.ReplaceAll(encoded, "&", `\u0026`)
					}
					reply := ""
					if attempt == 3 {
						reply = fmt.Sprintf(`,{"role":"tool","content":%q}`, label)
					}
					want := fmt.Sprintf(mistralWireEnvelope, "mistral-small-latest", encoded, label, reply, sid, attempt)
					require.Equal(t, want, r.body)
					require.Equal(t, int64(len(want)), r.length)
				}
				func() {
					m.mu.Lock()
					defer m.mu.Unlock()
					if tc.workers == 1 {
						require.Len(t, m.workers, 1)
					} else {
						require.Greater(t, len(m.workers), 1)
						require.LessOrEqual(t, len(m.workers), 4)
					}
					tokens, aliases := map[string]bool{}, map[string]bool{}
					active := 0
					for _, w := range m.workers {
						require.LessOrEqual(t, w.activeSlots, 48)
						active += w.activeSlots
						if w.activeSlots == 0 {
							continue
						}
						if attempt != 3 {
							require.Len(t, w.profiles, 2)
						}
						require.Nil(t, w.coldOwner)
						require.Len(t, w.mcpPlaceholder, 24)
						for token, s := range w.sessionsByMCP {
							require.NotEmpty(t, token)
							require.Same(t, s, w.sessionsByID[s.id])
							require.Equal(t, affinity[s.step.turn.prefixHash], s.id)
							tokens[token], aliases[s.mcpAlias] = true, true
						}
					}
					require.Equal(t, tc.turns, active)
					require.Len(t, tokens, tc.turns)
					require.Len(t, aliases, tc.turns)
				}()
				for _, release := range releases {
					close(release)
				}
			}
			barrier(1)
			barrier(2)
			for i, ch := range done {
				out := recvACP(t, ch, "tool batch")
				require.NoError(t, out.err)
				require.Len(t, out.result.attempts, 2)
				require.Len(t, out.result.toolCalls, 1)
				call := out.result.toolCalls[0]
				require.Equal(t, "lookup", call.name)
				require.Equal(t, fmt.Sprintf("sub2api_%012d", i), gjson.GetBytes(call.arguments, "alias").String())
				label := turns[i].prefixHash
				turns[i].resumePrefix, turns[i].resumeCalls = label, out.result.toolCalls
				turns[i].resumeResults = map[string]json.RawMessage{call.id: json.RawMessage(strconv.Quote(label))}
			}
			if tc.workers == 1 {
				w := m.workers[0]
				for _, glob := range []string{"agents/*.toml", "prompts/*.md"} {
					files, err := filepath.Glob(filepath.Join(w.home, "vibe", glob))
					require.NoError(t, err)
					require.Len(t, files, 1)
				}
				var releases []chan struct{}
				for i := range done {
					turn := acpPoolTurn(i+100, "other")
					turn.account = account
					done[i] = acpRunAsync(t.Context(), m, turn)
				}
				for range done {
					releases = append(releases, recvACP(t, requests, "second wave").release)
				}
				waitACPPool(t, m, func() bool { return w.activeSlots == 32 && len(w.parkedSessions) == 32 })
				for _, release := range releases {
					close(release)
				}
				for _, ch := range done {
					require.NoError(t, recvACP(t, ch, "second wave").err)
				}
				waitACPPool(t, m, func() bool { return w.cleaningCount == 0 })
			}
			for i, turn := range turns {
				done[i] = acpRunAsync(t.Context(), m, turn)
			}
			barrier(3)
			for i, ch := range done {
				out := recvACP(t, ch, "tool continuation")
				require.NoError(t, out.err)
				require.True(t, out.resumed)
				require.Equal(t, fmt.Sprintf("wire-%d", i), out.text)
			}
		})
	}
}

func TestMistralACPAccountIsolation(t *testing.T) {
	requests := make(chan string, 3)
	release := make(chan struct{})
	upstream := acpUpstreamObserver{do: func(r *http.Request, proxy string, id int64, hint int) (*http.Response, error) {
		body, _ := io.ReadAll(r.Body)
		requests <- fmt.Sprintf("%s|%d|%s|%s|%d", gjson.GetBytes(body, "messages.0.content").String(), id, r.Header.Get("Authorization"), proxy, hint)
		return waitACPResponse(r.Context(), release)
	}}
	m := newACPPool(t, 1, upstream)
	var done []chan acpTurnOutcome
	for i, concurrency := range []int{10, 32, 0} {
		turn := acpPoolTurn(i, fmt.Sprintf("account-%d", i))
		turn.account.ID, turn.account.Concurrency = int64(21+i), concurrency
		turn.apiKey = fmt.Sprintf("key-%d", i)
		turn.account.Proxy = &Proxy{ID: int64(1 + i), Protocol: "http", Host: "127.0.0.1", Port: 8010 + i}
		turn.account.ProxyID = &turn.account.Proxy.ID
		done = append(done, acpRunAsync(t.Context(), m, turn))
	}
	var got []string
	for range done {
		got = append(got, recvACP(t, requests, "account egress"))
	}
	close(release)
	require.ElementsMatch(t, []string{
		"account-0|21|Bearer key-0|http://127.0.0.1:8010|48",
		"account-1|22|Bearer key-1|http://127.0.0.1:8011|64",
		"account-2|23|Bearer key-2|http://127.0.0.1:8012|0",
	}, got)
	for _, ch := range done {
		require.NoError(t, recvACP(t, ch, "account reply").err)
	}
}

func acpParkLookup(t *testing.T, m *mistralACPManager) *acpTurn {
	t.Helper()
	turn := acpPoolTurn(200, "park:lookup")
	turn.tools = []acpToolDef{{Name: "lookup", InputSchema: json.RawMessage(`{"type":"object"}`)}}
	out := recvACP(t, acpRunAsync(t.Context(), m, turn), "park lookup")
	require.NoError(t, out.err)
	require.Len(t, out.result.toolCalls, 1)
	turn.resumePrefix, turn.resumeCalls = turn.prefixHash, out.result.toolCalls
	turn.resumeResults = map[string]json.RawMessage{turn.resumeCalls[0].id: json.RawMessage(`"value"`)}
	turn.prompt = acpPoolTurn(201, "shapes").prompt
	return turn
}

func TestMistralACPPinnedPriority(t *testing.T) {
	reached := make(chan string, 49)
	release := make(chan struct{})
	upstream := acpUpstreamObserver{do: func(r *http.Request, _ string, _ int64, _ int) (*http.Response, error) {
		raw, _ := io.ReadAll(r.Body)
		text := gjson.GetBytes(raw, "messages.0.content").String()
		if text != "park" {
			reached <- text
			return waitACPResponse(r.Context(), release)
		}
		return mistralTSSE(200, mistralTStream), nil
	}}
	end := filepath.Join(t.TempDir(), "end")
	m := newACPPool(t, 1, upstream, "SUB2API_FAKE_RESUME_END_GATE="+acpShellQuote(end))
	continuation := acpParkLookup(t, m)
	w := m.workers[0]
	var active []chan acpTurnOutcome
	for i := range 48 {
		active = append(active, acpRunAsync(t.Context(), m, acpPoolTurn(i, "active")))
	}
	for range active {
		require.Equal(t, "active", recvACP(t, reached, "active barrier"))
	}
	cold := acpRunAsync(t.Context(), m, acpPoolTurn(100, "cold"))
	waitACPPool(t, m, func() bool { return len(m.waiters) == 1 && w.activeSlots == 48 })
	resume := acpRunAsync(t.Context(), m, continuation)
	waitACPPool(t, m, func() bool { return w.resumingCount == 1 && len(m.waiters) == 2 && len(w.parkedSessions) == 0 })
	release <- struct{}{}
	waitACPPool(t, m, func() bool { return w.resumingCount == 0 && len(m.waiters) == 1 && w.activeSlots == 48 })
	require.Empty(t, reached)
	require.NoError(t, os.WriteFile(end, []byte("go"), 0600))
	out := recvACP(t, resume, "pinned continuation")
	require.NoError(t, out.err)
	require.True(t, out.resumed)
	require.Equal(t, "tool result value", out.text)
	require.Equal(t, "cold", recvACP(t, reached, "cold successor"))
	close(release)
	for _, ch := range append(active, cold) {
		require.NoError(t, recvACP(t, ch, "released slot").err)
	}
}

func TestMistralACPPinnedSettlement(t *testing.T) {
	for _, mode := range []string{"overflow", "prompt", "drain", "transport", "card", "cancel"} {
		t.Run(mode, func(t *testing.T) {
			m := newACPPool(t, 1, acpUpstreamObserver{do: func(*http.Request, string, int64, int) (*http.Response, error) {
				return mistralTSSE(200, mistralTStream), nil
			}})
			turn := acpParkLookup(t, m)
			m.mu.Lock()
			w := m.workers[0]
			s := w.parkedSessions[0]
			batch := s.frozenBatch[0]
			// No receiver can hide a reply to this call.
			probe := &acpPendingCall{call: acpToolCall{id: "probe", name: "lookup", arguments: json.RawMessage(`{}`)}, reply: make(chan json.RawMessage, 1)}
			s.frozenBatch = append(s.frozenBatch, probe)
			turn.resumeCalls = append(turn.resumeCalls, probe.call)
			turn.resumeResults[probe.call.id] = json.RawMessage(`"probe"`)
			if mode == "card" {
				turn.card.reasoning = true
			} else {
				w.activeSlots = 48
			}
			m.mu.Unlock()
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			done := acpRunAsync(ctx, m, turn)
			if mode != "card" {
				waitACPPool(t, m, func() bool { return w.resumingCount == 1 })
				switch mode {
				case "overflow":
					w.applyUpdate(m, acpUpdate{sessionID: s.id, text: "x", byteSize: 8<<20 + 1})
				case "prompt":
					m.mu.Lock()
					for id, res := range w.pending {
						if res == &s.prompt {
							w.completePendingLocked(m, id, "", json.RawMessage(`{"stopReason":"cancelled"}`), nil, nil)
						}
					}
					m.mu.Unlock()
				case "drain":
					m.mu.Lock()
					m.markWorkerDrainingLocked(w)
					m.mu.Unlock()
				case "transport":
					w.closeTransport(m, io.ErrUnexpectedEOF)
				case "cancel":
					cancel()
				}
				waitACPPool(t, m, func() bool { return w.resumingCount == 0 })
				m.mu.Lock()
				w.activeSlots = 0
				m.maybeRetireWorkerLocked(w)
				m.wakeWaitersLocked()
				m.mu.Unlock()
			}
			out := recvACP(t, done, "pinned settlement")
			require.False(t, out.resumed)
			require.Empty(t, batch.reply)
			require.Empty(t, probe.reply)
			switch mode {
			case "overflow":
				require.ErrorIs(t, out.err, errACPSessionBufferOverflow)
			case "prompt":
				require.ErrorIs(t, out.err, errACPPromptCancelled)
			case "cancel":
				require.ErrorIs(t, out.err, context.Canceled)
			default:
				require.NoError(t, out.err)
				require.Equal(t, "hmhi", out.text)
				waitACPPool(t, m, func() bool {
					return len(m.workers) == 1 && m.workers[0] != w && m.workers[0].models[turn.model] == turn.card
				})
			}
			waitACPPool(t, m, func() bool {
				return s.closed && !s.cleanupReady && s.promptID == "" && s.agentID == "" &&
					w.cleaningCount == 0 && w.sessionsByID[s.id] == nil && w.sessionsByMCP[s.mcpToken] == nil && len(w.coldGate) == 1
			})
		})
	}
}

// Unit tests control the wire and the clock without an OS process.
func acpUnitPool(t *testing.T) (*mistralACPManager, *acpWorker) {
	t.Helper()
	ctx, cancel := context.WithCancel(t.Context())
	closing, stop := context.WithCancel(ctx)
	t.Cleanup(cancel)
	m := &mistralACPManager{ctx: ctx, cancel: cancel, closingCtx: closing, cancelClosing: stop, maxWorkers: 1, closedDone: make(chan struct{})}
	w := m.reserveWorkerLocked()
	w.ctx, w.cancel = context.WithCancel(ctx)
	w.state = acpWorkerReady
	w.mcpPlaceholder = "mcp_tpl_0123456789abcdef"
	return m, w
}

func TestMistralACPColdQueue(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m, w := acpUnitPool(t)
		w.activeSlots = 48
		claim := func(ctx context.Context, n int) chan error {
			result := make(chan error, 1)
			go func() {
				step := &acpStep{turn: acpPoolTurn(n, fmt.Sprint(n)), signals: newACPTurnSignals()}
				step.turn.model = fmt.Sprint(n)
				_, _, _, _, err := m.acquireTurn(ctx, step)
				result <- err
			}()
			synctest.Wait()
			return result
		}
		first := claim(t.Context(), 1)
		second := claim(t.Context(), 2)
		third := claim(t.Context(), 3)
		require.Len(t, m.waiters, 3)
		m.mu.Lock()
		w.activeSlots--
		m.wakeWaitersLocked()
		m.mu.Unlock()
		newcomer := claim(t.Context(), 4)
		require.NoError(t, <-first)
		require.Equal(t, "1", w.coldOwner.prefixHash)
		require.Len(t, m.waiters, 3)
		release := func() {
			m.mu.Lock()
			s := w.coldOwner
			s.closed = true
			delete(w.sessionsByMCP, s.mcpToken)
			w.activeSlots--
			w.tryReleaseColdGateLocked(m, s)
			m.wakeWaitersLocked()
			m.mu.Unlock()
			synctest.Wait()
		}
		release()
		require.NoError(t, <-second)
		require.Equal(t, "2", w.coldOwner.prefixHash)
		require.Len(t, m.waiters, 2)

		// FIFO governs slot reservations. Two owners can finish MCP setup in either order.
		m.mu.Lock()
		w.activeSlots -= 2
		m.wakeWaitersLocked()
		m.mu.Unlock()
		synctest.Wait()
		require.Equal(t, 2, w.initializingCold)
		require.Contains(t, w.models, "3")
		require.Contains(t, w.models, "4")
		require.Empty(t, m.waiters)
		release()
		require.Equal(t, 1, w.initializingCold)
		release()
		require.NoError(t, <-third)
		require.NoError(t, <-newcomer)
		require.Zero(t, w.initializingCold)
		w.activeSlots = 48
		ctx, cancel := context.WithCancel(t.Context())
		canceled := claim(ctx, 7)
		successor := claim(t.Context(), 8)
		m.mu.Lock()
		w.activeSlots--
		m.wakeWaitersLocked()
		cancel()
		m.mu.Unlock()
		synctest.Wait()
		require.ErrorIs(t, <-canceled, context.Canceled)
		require.NotContains(t, w.models, "7")
		require.Contains(t, w.models, "8")
		release()
		require.NoError(t, <-successor)
		w.activeSlots = 48
		start := time.Now()
		timeout := claim(t.Context(), 5)
		require.ErrorIs(t, <-timeout, errACPBusy)
		require.Equal(t, 60*time.Second, time.Since(start))
		require.Empty(t, m.waiters)
		w.activeSlots = 47
		start = time.Now()
		timeout = claim(t.Context(), 6)
		require.Equal(t, 1, w.initializingCold)
		require.ErrorIs(t, <-timeout, errACPBusy)
		require.Equal(t, 60*time.Second, time.Since(start))
		require.Equal(t, 47, w.activeSlots)
		require.Zero(t, w.initializingCold)
	})
}

func TestMistralACPWaiterWakeup(t *testing.T) {
	m, w := acpUnitPool(t)
	a, b, c := &acpWaiter{ch: make(chan struct{}, 1)}, &acpWaiter{ch: make(chan struct{}, 1)}, &acpWaiter{ch: make(chan struct{}, 1)}
	m.waiters = []*acpWaiter{a, b, c}
	w.activeSlots = 46
	m.mu.Lock()
	defer m.mu.Unlock()
	m.wakeWaitersLocked()
	require.Len(t, a.ch, 1)
	require.Len(t, b.ch, 1)
	require.Empty(t, c.ch)
	<-a.ch
	<-b.ch
	m.abortWaiterLocked(a)
	i, head := m.firstColdWaiterLocked()
	require.Zero(t, i)
	require.Same(t, b, head)
	require.Len(t, b.ch, 1)
	require.Len(t, c.ch, 1)
	b.signalLocked(io.ErrUnexpectedEOF)
	b.signalLocked(context.Canceled)
	require.ErrorIs(t, b.terminalErr, io.ErrUnexpectedEOF)
	i, head = m.firstColdWaiterLocked()
	require.Equal(t, 1, i)
	require.Same(t, c, head)
}

func TestMistralACPCardTurnover(t *testing.T) {
	m := newACPPool(t, 1, nil)
	w := m.workers[0]
	a, b := acpPoolTurn(1, "shapes"), acpPoolTurn(2, "shapes")
	b.card.reasoning = true
	m.mu.Lock()
	w.models[a.model] = a.card
	w.activeSlots = 48
	<-w.coldGate
	m.mu.Unlock()
	first := acpRunAsync(t.Context(), m, a)
	waitACPPool(t, m, func() bool { return len(m.waiters) == 1 })
	second := acpRunAsync(t.Context(), m, b)
	waitACPPool(t, m, func() bool { return len(m.waiters) == 2 })
	m.mu.Lock()
	w.activeSlots = 0
	m.wakeWaitersLocked()
	m.mu.Unlock()
	waitACPPool(t, m, func() bool { return w.initializingCold == 1 && !w.draining && len(m.waiters) == 1 })
	w.coldGate <- struct{}{}
	require.NoError(t, recvACP(t, first, "compatible turn").err)
	require.NoError(t, recvACP(t, second, "conflicting turn").err)
	waitACPPool(t, m, func() bool { return len(m.workers) == 1 && m.workers[0] != w && m.workers[0].models[b.model] == b.card })
}

func TestMistralACPCardTurnoverHeadCancellation(t *testing.T) {
	reached := make(chan chan struct{}, 3)
	m := newACPPool(t, 2, acpUpstreamObserver{do: func(r *http.Request, _ string, _ int64, _ int) (*http.Response, error) {
		release := make(chan struct{})
		reached <- release
		return waitACPResponse(r.Context(), release)
	}})

	holdStream := func(id int) func() {
		t.Helper()
		done := acpRunAsync(t.Context(), m, acpPoolTurn(id, "active"))
		release := recvACP(t, reached, "active stream")
		return func() {
			t.Helper()
			close(release)
			require.NoError(t, recvACP(t, done, "original stream").err)
		}
	}

	// Hold two streams on W2 before W1 starts. Each stream has released its cold permit.
	w2 := m.workers[0]
	finishFirst, finishSecond := holdStream(0), holdStream(1)
	m.mu.Lock()
	m.spawnWorkerAsync()
	w1 := m.workers[1]
	m.mu.Unlock()
	waitACPPool(t, m, func() bool { return w1.state == acpWorkerReady })
	finishThird := holdStream(2)
	waitACPPool(t, m, func() bool {
		return w1.activeSlots == 1 && w2.activeSlots == 2 && w1.coldOwner == nil && w2.coldOwner == nil
	})

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	b := acpPoolTurn(3, "conflict")
	b.card.maxContextLength /= 2
	head := acpRunAsync(ctx, m, b)
	checkQueue := func(size int) {
		t.Helper()
		waitACPPool(t, m, func() bool { return len(m.waiters) == size })
		m.mu.Lock()
		defer m.mu.Unlock()
		_, first := m.firstColdWaiterLocked()
		require.Equal(t, b.card, first.card)
		require.True(t, w1.draining)
		require.False(t, w2.draining)
	}
	checkQueue(1)
	next := acpRunAsync(t.Context(), m, acpPoolTurn(4, "compatible"))
	checkQueue(2)
	cancel()
	require.ErrorIs(t, recvACP(t, head, "canceled head").err, context.Canceled)
	releaseNext := recvACP(t, reached, "compatible stream")
	waitACPPool(t, m, func() bool { return w1.activeSlots == 1 && w2.activeSlots == 3 })
	close(releaseNext)
	require.NoError(t, recvACP(t, next, "compatible turn").err)
	finishFirst()
	finishSecond()
	finishThird()
}

func TestMistralACPNoLiveStartupFailure(t *testing.T) {
	m := newACPPool(t, 1, nil)
	m.mu.Lock()
	m.command = acpCommand{executable: filepath.Join(m.root, "missing")}
	m.markWorkerDrainingLocked(m.workers[0])
	m.mu.Unlock()
	out := recvACP(t, acpRunAsync(t.Context(), m, acpPoolTurn(1, "shapes")), "startup error")
	require.ErrorIs(t, out.err, os.ErrNotExist)
	waitACPPool(t, m, func() bool { return len(m.workers) == 0 && len(m.waiters) == 0 })
}

func TestMistralACPStartupFailureWithSurvivor(t *testing.T) {
	for _, mode := range []string{"cold", "resumed"} {
		t.Run(mode+" eighth claim", func(t *testing.T) {
			m := newACPPool(t, 2, acpUpstreamObserver{do: func(*http.Request, string, int64, int) (*http.Response, error) {
				return mistralTSSE(200, mistralTStream), nil
			}})
			w := m.workers[0]
			eighth := acpPoolTurn(8, "shapes")
			if mode == "resumed" {
				eighth = acpParkLookup(t, m)
			}
			defer func() {
				m.mu.Lock()
				w.activeSlots = 0
				m.mu.Unlock()
			}()
			m.mu.Lock()
			w.activeSlots = 6
			m.mu.Unlock()
			require.NoError(t, recvACP(t, acpRunAsync(t.Context(), m, acpPoolTurn(7, "shapes")), "seventh claim").err)
			m.mu.Lock()
			starts := m.nextWorkerID
			w.activeSlots = 7
			m.mu.Unlock()
			require.Equal(t, uint64(1), starts)
			out := recvACP(t, acpRunAsync(t.Context(), m, eighth), "eighth claim")
			require.NoError(t, out.err)
			require.Equal(t, mode == "resumed", out.resumed)
			m.mu.Lock()
			starts = m.nextWorkerID
			m.mu.Unlock()
			require.Equal(t, uint64(2), starts)
		})
	}
	for _, mode := range []string{"incompatible", "full"} {
		t.Run(mode, func(t *testing.T) {
			m := newACPPool(t, 2, nil)
			turn := acpPoolTurn(1, "shapes")
			missing := filepath.Join(m.root, "missing")
			m.mu.Lock()
			w := m.workers[0]
			m.command = acpCommand{executable: missing}
			w.models[turn.model] = turn.card
			if mode == "incompatible" {
				turn.card.reasoning = true
			} else {
				w.activeSlots = 48
			}
			m.mu.Unlock()
			defer func() {
				m.mu.Lock()
				w.activeSlots = 0
				m.mu.Unlock()
			}()

			done := acpRunAsync(t.Context(), m, turn)
			waitACPPool(t, m, func() bool {
				return m.nextWorkerID > 2 || m.nextWorkerID == 2 && len(m.workers) == 1
			})
			checkAttempts := func() {
				t.Helper()
				m.mu.Lock()
				defer m.mu.Unlock()
				require.Equal(t, uint64(2), m.nextWorkerID)
				require.Len(t, m.workers, 1)
				require.Same(t, w, m.workers[0])
				require.False(t, w.draining || w.closeErr != nil)
			}
			checkAttempts()
			if mode == "incompatible" {
				out := recvACP(t, done, "startup cause")
				require.ErrorIs(t, out.err, os.ErrNotExist)
				require.NotErrorIs(t, out.err, errACPBusy)
				var failure *os.PathError
				require.ErrorAs(t, out.err, &failure)
				require.Equal(t, missing, failure.Path)
			} else {
				tailCtx, cancel := context.WithCancel(t.Context())
				defer cancel()
				tail := acpRunAsync(tailCtx, m, acpPoolTurn(2, "shapes"))
				waitACPPool(t, m, func() bool { return len(m.waiters) == 2 })
				cancel()
				require.ErrorIs(t, recvACP(t, tail, "tail cancellation").err, context.Canceled)
				checkAttempts()
				require.Empty(t, done)
				m.mu.Lock()
				w.activeSlots--
				m.wakeWaitersLocked()
				m.mu.Unlock()
				out := recvACP(t, done, "survivor slot")
				require.NoError(t, out.err)
				require.Equal(t, "hmhi", out.text)
			}
			checkAttempts()
		})
	}
}

func TestMistralACPCanceledSetupWire(t *testing.T) {
	for _, phase := range []string{"before-ack", "after-ack", "setter", "setter-before-finish"} {
		t.Run(phase, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				m, w := acpUnitPool(t)
				w.home = t.TempDir()
				<-w.coldGate
				const promptID, agentID = "p_test", "a_test"
				s := &acpSession{abortCh: make(chan struct{}), mcpToken: "token", promptID: promptID, agentID: agentID}
				w.profiles[promptID] = &acpProfileEntry{refs: 1}
				w.profiles[agentID] = &acpProfileEntry{refs: 1}
				w.coldOwner = s
				w.sessionsByMCP[s.mcpToken] = s
				method := "session/new"
				setter := strings.HasPrefix(phase, "setter")
				if setter {
					method = "session/set_config_option"
					s.id = "configured"
					w.sessionsByID[s.id] = s
				}
				ctx, cancel := context.WithCancel(t.Context())
				done := make(chan error, 1)
				go func() { done <- w.call(m, ctx, method, nil, s) }()
				frame := <-w.write
				id := gjson.GetBytes(frame.data, "id").Uint()
				pending := w.pending[id]
				require.Same(t, s, pending.owner)
				require.Equal(t, method, pending.op)
				require.Equal(t, setter, w.earlyUpdates == nil)
				if phase != "before-ack" {
					frame.ack <- nil
				}
				synctest.Wait()
				cancel()
				require.ErrorIs(t, <-done, context.Canceled)
				require.True(t, s.coldWirePending)
				require.NotNil(t, s.coldHoldTimer)
				require.Equal(t, !setter, s.abortedOpen)
				require.Same(t, pending, w.pending[id])
				if phase == "before-ack" {
					frame.ack <- nil
				}
				respond := func(id uint64, raw string) {
					t.Helper()
					require.NoError(t, w.read(m, strings.NewReader(fmt.Sprintf(`{"jsonrpc":"2.0","id":%d,"result":%s}`, id, raw))))
				}
				cleanup := func(sid string) {
					t.Helper()
					for _, method := range []string{"session/close", "_session/delete"} {
						msg := <-w.write
						require.Equal(t, method, gjson.GetBytes(msg.data, "method").String())
						require.Equal(t, sid, gjson.GetBytes(msg.data, "params.sessionId").String())
						msg.ack <- nil
						respond(gjson.GetBytes(msg.data, "id").Uint(), `{}`)
					}
				}
				if phase == "setter-before-finish" {
					respond(id, `{}`)
					require.False(t, s.coldWirePending)
					require.False(t, s.closed)
					require.Same(t, s, w.coldOwner)
					require.Empty(t, w.coldGate)
				}
				m.mu.Lock()
				m.scheduleCleanupLocked(w, s)
				w.tryReleaseColdGateLocked(m, s)
				m.mu.Unlock()
				if setter {
					cleanup(s.id)
				}
				synctest.Wait()
				if phase != "setter-before-finish" {
					require.True(t, s.coldWirePending)
					require.True(t, s.cleanupReady)
					require.Equal(t, 1, w.cleaningCount)
					require.Same(t, s, w.coldOwner)
					require.Empty(t, w.coldGate)
					require.Same(t, s, w.sessionsByMCP[s.mcpToken])
					require.Equal(t, 1, w.profiles[promptID].refs)
					require.Equal(t, 1, w.profiles[agentID].refs)
				}
				if phase == "setter" {
					require.Same(t, s, w.sessionsByID[s.id])
					respond(id, `{}`)
				} else if !setter {
					require.NotNil(t, w.earlyUpdates)
					w.applyUpdate(m, acpUpdate{sessionID: "late", byteSize: 3, text: "old"})
					require.Equal(t, 3, w.earlyUpdateBytes)
					respond(id, `{"sessionId":"late"}`)
					require.Equal(t, 1, w.cleaningCount)
					require.Empty(t, w.sessionsByID)
					require.Zero(t, w.earlyUpdateBytes)
					cleanup("late")
				}
				synctest.Wait()
				require.False(t, s.cleanupReady || s.coldWirePending)
				require.Empty(t, s.promptID)
				require.Empty(t, s.agentID)
				require.Zero(t, w.profiles[promptID].refs)
				require.Zero(t, w.profiles[agentID].refs)
				require.Zero(t, w.cleaningCount)
				require.Nil(t, w.earlyUpdates)
				require.Zero(t, w.earlyUpdateBytes)
				require.Empty(t, w.pending)
				require.Empty(t, w.sessionsByID)
				require.Empty(t, w.sessionsByMCP)
				require.Nil(t, w.coldOwner)
				require.Len(t, w.coldGate, 1)
				require.NoError(t, m.close(t.Context()))
			})
		})
	}
}

func TestMistralACPEarlyUpdateLimit(t *testing.T) {
	for _, metadata := range []bool{false, true} {
		m, w := acpUnitPool(t)
		s := &acpSession{notify: make(chan struct{}, 1), step: &acpStep{signals: &acpTurnSignals{}}, coldWirePending: true}
		w.pending[1] = &acpRPCResult{done: make(chan struct{}), owner: s, op: "session/new"}
		w.earlyUpdates = make(map[string]*acpEarlyBuffer)
		if metadata {
			w.applyUpdate(m, acpUpdate{sessionID: "Y", hasUsage: true, byteSize: 47})
		}
		m.mu.Lock()
		w.completePendingLocked(m, 1, "Y", json.RawMessage(`{"sessionId":"Y"}`), nil, nil)
		m.mu.Unlock()
		require.Same(t, s, w.sessionsByID["Y"])
		require.Equal(t, metadata, s.usageKnown)
		require.Equal(t, !metadata, s.step.signals.lastActivityTime().IsZero())
		require.Empty(t, s.notify)
	}
	for _, overflow := range []string{"none", "X", "Y", "unknown"} {
		t.Run("overflow "+overflow, func(t *testing.T) {
			m, w := acpUnitPool(t)
			<-w.coldGate
			s := &acpSession{notify: make(chan struct{}, 1), step: &acpStep{signals: &acpTurnSignals{}}}
			w.coldOwner = s
			done := make(chan error, 1)
			go func() { done <- w.call(m, t.Context(), "session/new", nil, s) }()
			frame := recvACP(t, w.write, "open")
			frame.ack <- nil
			require.NotNil(t, w.earlyUpdates)
			require.Empty(t, w.earlyUpdates)
			for _, update := range []acpUpdate{
				{sessionID: "X", text: "skip", byteSize: 31, toolCallID: "x", toolName: "other", hasUsage: true, usage: OpenAIUsage{InputTokens: 99}},
				{sessionID: "Y", kind: "reasoning", text: "plan", byteSize: 43, hasUsage: true, usage: OpenAIUsage{InputTokens: 8}},
				{sessionID: "X", text: "skip", byteSize: 37},
				{sessionID: "Y", toolCallID: "y", toolName: "lookup", byteSize: 47, hasUsage: true, usage: OpenAIUsage{InputTokens: 3, OutputTokens: 5}},
				{sessionID: "Y", kind: "text", text: "answer", byteSize: 53},
			} {
				w.applyUpdate(m, update)
			}
			if overflow != "none" {
				w.applyUpdate(m, acpUpdate{sessionID: overflow, byteSize: 8 << 20, text: "excess"})
			}
			require.Equal(t, 211, w.earlyUpdateBytes)
			require.Equal(t, overflow == "unknown", w.earlyUpdates[""] != nil)
			require.Equal(t, overflow == "X", w.earlyUpdates["X"].overflow)
			require.Equal(t, overflow == "Y", w.earlyUpdates["Y"].overflow)
			id := gjson.GetBytes(frame.data, "id").Uint()
			require.NoError(t, w.read(m, strings.NewReader(fmt.Sprintf(`{"id":%d,"result":{"sessionId":"Y"}}`, id))))
			err := recvACP(t, done, "selected session")
			require.Same(t, s, w.sessionsByID["Y"])
			require.NotContains(t, w.sessionsByID, "X")
			require.Nil(t, w.earlyUpdates)
			require.Zero(t, w.earlyUpdateBytes)
			require.True(t, s.usageKnown)
			require.Equal(t, OpenAIUsage{InputTokens: 8, OutputTokens: 5}, s.usageCumulative)
			require.Equal(t, map[string]string{"y": "lookup"}, s.toolCalls)
			require.False(t, s.step.signals.lastActivityTime().IsZero())
			if overflow == "Y" || overflow == "unknown" {
				require.ErrorIs(t, err, errACPSessionBufferOverflow)
				require.Empty(t, s.notify)
				require.Empty(t, s.events)
				require.Zero(t, s.queuedBytes)
			} else {
				require.NoError(t, err)
				require.Len(t, s.notify, 1)
				require.Equal(t, []acpUpdate{{kind: "reasoning", text: "plan", byteSize: 43}, {kind: "text", text: "answer", byteSize: 53}}, s.events)
				require.Equal(t, 96, s.queuedBytes)
			}
		})
	}
	m := newACPPool(t, 1, nil, "SUB2API_FAKE_EARLY_OVERFLOW=1")
	out := recvACP(t, acpRunAsync(t.Context(), m, acpPoolTurn(1, "shapes")), "early overflow")
	require.ErrorIs(t, out.err, errACPSessionBufferOverflow)
	w := m.workers[0]
	waitACPPool(t, m, func() bool {
		return w.earlyUpdates == nil && w.earlyUpdateBytes == 0 && w.cleaningCount == 0 && len(w.sessionsByMCP) == 0
	})
	wire := strings.Fields(acpCapture(t, m.root, "wire"))
	require.NotContains(t, wire, "session/set_config_option")
	require.NotContains(t, wire, "session/prompt")
	require.Contains(t, wire, "_session/delete")
}

func TestMistralACPProfileRetention(t *testing.T) {
	m, w := acpUnitPool(t)
	w.home = t.TempDir()
	_, err := prepareACPHome(w.home, "token", "http://127.0.0.1:1")
	require.NoError(t, err)
	attempt := func(promptID, prompt, agentID, agent string) (*acpSession, error) {
		<-w.coldGate
		s := &acpSession{}
		w.coldOwner = s
		return s, w.acquireSessionProfiles(m, s, promptID, prompt, agentID, agent)
	}
	var live []*acpSession
	acquire := func(id int) *acpSession {
		t.Helper()
		s, err := attempt(fmt.Sprintf("p_%d", id), "prompt", fmt.Sprintf("a_%d", id), "agent")
		require.NoError(t, err)
		m.releaseColdGateLocked(w, s)
		return s
	}
	for i := range 20 {
		live = append(live, acquire(i))
	}
	require.Len(t, w.profiles, 40)
	type keys struct{ prompt, agent string }
	var expected []keys
	for _, s := range live {
		expected = append(expected, keys{s.promptID, s.agentID})
	}
	for _, s := range live[:12] {
		w.cleaningCount++
		s.cleanupReady = true
		m.tryFinalizeSessionLocked(w, s)
		require.Empty(t, s.promptID)
		require.Empty(t, s.agentID)
	}
	require.Zero(t, w.cleaningCount)
	shared := acquire(19)
	require.Equal(t, 2, w.profiles[shared.agentID].refs)
	require.Len(t, w.profiles, 32)
	for i, key := range expected {
		name := filepath.Join(w.home, "vibe", "agents", key.agent+".toml")
		if i < 4 {
			require.NoFileExists(t, name)
			require.NotContains(t, w.profiles, key.prompt)
		} else {
			require.FileExists(t, name)
			require.FileExists(t, filepath.Join(w.home, "vibe", "prompts", key.prompt+".md"))
		}
	}
	for _, tc := range []struct{ name, prompt, agent, blocked string }{
		{"prompt miss", "p_20", "a_20", "prompts/p_20.md"},
		{"agent miss after prompt miss", "p_21", "a_21", "agents/a_21.toml"},
		{"agent miss after prompt hit", shared.promptID, "a_22", "agents/a_22.toml"},
		{"prompt miss with agent hit", "p_23", shared.agentID, "prompts/p_23.md"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			refs := make(map[string]int, len(w.profiles))
			for id, entry := range w.profiles {
				refs[id] = entry.refs
			}
			blocked := filepath.Join(w.home, "vibe", tc.blocked)
			require.NoError(t, os.Mkdir(blocked, 0700))
			sentinel := filepath.Join(blocked, "keep")
			require.NoError(t, os.WriteFile(sentinel, []byte("keep"), 0600))
			s, err := attempt(tc.prompt, "new prompt", tc.agent, "new agent")
			var rename *os.LinkError
			require.ErrorAs(t, err, &rename)
			require.Equal(t, "rename", rename.Op)
			require.Equal(t, w.home, filepath.Dir(rename.Old))
			require.True(t, strings.HasPrefix(filepath.Base(rename.Old), ".profile-"))
			require.Equal(t, blocked, rename.New)
			require.FileExists(t, sentinel)
			require.Empty(t, s.promptID)
			require.Empty(t, s.agentID)
			require.Nil(t, w.coldOwner)
			require.Len(t, w.coldGate, 1)
			require.Len(t, w.profiles, len(refs))
			for id, count := range refs {
				require.Equal(t, count, w.profiles[id].refs, id)
			}
			require.NoError(t, filepath.WalkDir(w.home, func(path string, entry os.DirEntry, err error) error {
				if err != nil {
					return err
				}
				require.False(t, strings.HasPrefix(entry.Name(), ".profile-"), path)
				return nil
			}))
			require.NoError(t, os.Rename(blocked, filepath.Join(w.home, "blocked-"+filepath.Base(blocked))))
			for _, dir := range []string{"prompts", "agents"} {
				files, err := os.ReadDir(filepath.Join(w.home, "vibe", dir))
				require.NoError(t, err)
				for _, file := range files {
					require.Contains(t, refs, strings.TrimSuffix(file.Name(), filepath.Ext(file.Name())))
				}
			}
			s, err = attempt(tc.prompt, "new prompt", tc.agent, "new agent")
			require.NoError(t, err)
			require.Equal(t, tc.prompt, s.promptID)
			require.Equal(t, tc.agent, s.agentID)
			m.releaseColdGateLocked(w, s)
			for _, file := range []struct{ id, dir, ext, old, new string }{
				{tc.prompt, "prompts", ".md", "prompt", "new prompt"},
				{tc.agent, "agents", ".toml", "agent", "new agent"},
			} {
				raw, err := os.ReadFile(filepath.Join(w.home, "vibe", file.dir, file.id+file.ext))
				require.NoError(t, err)
				want := file.new
				if _, hit := refs[file.id]; hit {
					want = file.old
				}
				require.Equal(t, want, string(raw))
				require.Equal(t, refs[file.id]+1, w.profiles[file.id].refs)
			}
		})
	}
}

type acpFrameProbe struct {
	*httptest.ResponseRecorder
	writeIn, flushIn int
}

func (p *acpFrameProbe) Write(frame []byte) (int, error) {
	p.writeIn--
	if p.writeIn == 0 {
		return 0, io.ErrClosedPipe
	}
	return p.ResponseRecorder.Write(frame)
}

func (p *acpFrameProbe) FlushError() error {
	p.flushIn--
	if p.flushIn == 0 {
		return io.ErrClosedPipe
	}
	p.ResponseRecorder.Flush()
	return nil
}

type acpBlockedWriter struct {
	*httptest.ResponseRecorder
	started, deadline chan struct{}
}

func (w *acpBlockedWriter) Write([]byte) (int, error) {
	close(w.started)
	<-w.deadline
	return 0, os.ErrDeadlineExceeded
}

func (w *acpBlockedWriter) SetWriteDeadline(deadline time.Time) error {
	if !deadline.After(time.Now()) {
		close(w.deadline)
	}
	return nil
}

func TestMistralACPSiblingSurvival(t *testing.T) {
	for _, mode := range []string{"open", "close", "write"} {
		t.Run(mode, func(t *testing.T) {
			started, release := make(chan struct{}), make(chan struct{})
			upstream := acpUpstreamObserver{do: func(r *http.Request, _ string, _ int64, _ int) (*http.Response, error) {
				if r.Header.Get("X-Affinity") != "stalled" {
					close(started)
					return waitACPResponse(r.Context(), release)
				}
				return mistralTSSE(200, mistralTStream), nil
			}}
			var env []string
			if mode == "open" {
				env = []string{"SUB2API_FAKE_DROP_OPEN=2"}
			}
			if mode == "close" {
				env = []string{"SUB2API_FAKE_DROP_CLOSE=2"}
			}
			m := newACPPool(t, 1, upstream, env...)
			w := m.workers[0]
			sibling := acpRunAsync(t.Context(), m, acpPoolTurn(1, "sibling"))
			recvACP(t, started, "sibling stream")
			next := acpPoolTurn(3, "shapes")
			var successor chan acpTurnOutcome
			start := time.Now()
			switch mode {
			case "open":
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				stuck := acpRunAsync(ctx, m, acpPoolTurn(2, "stuck"))
				waitACPPool(t, m, func() bool { return w.earlyUpdates != nil })
				require.Eventually(t, func() bool {
					wire, _ := os.ReadFile(filepath.Join(m.root, "wire"))
					return strings.Count(string(wire), "session/new") == 2
				}, 5*time.Second, time.Millisecond)
				successor = acpRunAsync(t.Context(), m, next)
				waitACPPool(t, m, func() bool { return w.initializingCold == 1 && len(w.sessionsByMCP) == 2 })
				start = time.Now()
				cancel()
				require.ErrorIs(t, recvACP(t, stuck, "canceled open").err, context.Canceled)
				waitACPPool(t, m, func() bool { return w.timedOutColdHold && w.initializingCold == 0 && len(m.waiters) == 1 })
				require.GreaterOrEqual(t, time.Since(start), 10*time.Second)
			case "close":
				out := recvACP(t, acpRunAsync(t.Context(), m, acpPoolTurn(2, "shapes")), "turn before cleanup")
				require.NoError(t, out.err)
				waitACPPool(t, m, func() bool { return w.activeSlots == 1 && w.cleaningCount == 1 && !w.draining })
				waitACPPool(t, m, func() bool { return w.draining && w.cleaningCount == 0 && len(w.sessionsByID) == 1 })
				require.GreaterOrEqual(t, time.Since(start), 10*time.Second)
			case "write":
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				step := &acpStep{stepActive: true, callerCtx: t.Context(), upstreamCtx: ctx, cancelUpstream: cancel, cancelEmit: cancel, turn: acpPoolTurn(2, "write"), signals: newACPTurnSignals()}
				worker, s, _, _, err := m.acquireTurn(t.Context(), step)
				require.NoError(t, err)
				require.Same(t, w, worker)
				m.mu.Lock()
				s.id, s.prompt.done = "stalled", make(chan struct{})
				w.sessionsByID[s.id] = s
				m.mu.Unlock()
				r := httptest.NewRequest("POST", "/w/"+w.cap+"/v1/chat/completions", strings.NewReader(`{"messages":[]}`))
				r.Header.Set("Authorization", "Bearer "+w.token)
				r.Header.Set("X-Affinity", s.id)
				writer := &acpBlockedWriter{httptest.NewRecorder(), make(chan struct{}), make(chan struct{})}
				served := make(chan struct{})
				go func() { defer close(served); m.egressMux().ServeHTTP(writer, r) }()
				recvACP(t, writer.started, "blocked response")
				close(s.prompt.done)
				start = time.Now()
				finished := make(chan error, 1)
				go func() {
					var cause error = io.ErrClosedPipe
					m.finishStep(t.Context(), w, s, step, &acpTurnResult{}, &cause, false)
					finished <- cause
				}()
				err = recvACP(t, finished, "drain timeout")
				require.ErrorIs(t, err, io.ErrClosedPipe)
				require.ErrorIs(t, err, errACPDrainTimeout)
				require.GreaterOrEqual(t, time.Since(start), 2*time.Second)
				recvACP(t, served, "interrupted write")
				require.Zero(t, step.inFlight)
			}
			if successor == nil {
				successor = acpRunAsync(t.Context(), m, next)
			}
			waitACPPool(t, m, func() bool { return w.draining && w.closeErr == nil && w.activeSlots == 1 && len(m.waiters) == 1 })
			require.Empty(t, sibling)
			close(release)
			out := recvACP(t, sibling, "surviving sibling")
			require.NoError(t, out.err)
			require.Equal(t, "Hello", out.text)
			out = recvACP(t, successor, "replacement turn")
			require.NoError(t, out.err)
			require.Equal(t, "hmhi", out.text)
			waitACPPool(t, m, func() bool {
				return len(m.workers) == 1 && m.workers[0] != w && w.cleaningCount == 0 && len(w.sessionsByMCP) == 0 &&
					len(w.pending) == 0 && w.earlyUpdates == nil && w.earlyUpdateBytes == 0
			})
		})
	}
}

func TestMistralACPShutdownReap(t *testing.T) {
	m := newACPPool(t, 1, nil, "SUB2API_FAKE_DROP_CLOSE=1")
	w := m.workers[0]
	require.NoError(t, recvACP(t, acpRunAsync(t.Context(), m, acpPoolTurn(1, "shapes")), "turn").err)
	require.Eventually(t, func() bool {
		raw, _ := os.ReadFile(filepath.Join(m.root, "wire"))
		return strings.Contains(string(raw), "session/close")
	}, 5*time.Second, time.Millisecond)
	pid, err := strconv.Atoi(strings.Fields(acpCapture(t, m.root, "wire"))[0])
	require.NoError(t, err)
	ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
	defer cancel()
	deadline, _ := ctx.Deadline()
	err = m.close(ctx)
	require.ErrorIs(t, err, context.DeadlineExceeded)
	require.NotErrorIs(t, err, errACPCloseReapTimeout)
	require.Less(t, time.Since(deadline), 3*time.Second)
	for _, ch := range []chan struct{}{w.writerDone, w.done, m.closedDone} {
		select {
		case <-ch:
		default:
			t.Fatal("Shutdown did not join the worker.")
		}
	}
	process, err := os.FindProcess(pid)
	if err == nil {
		require.Error(t, process.Signal(syscall.Signal(0)))
	}
	require.NoDirExists(t, w.home)
}

func TestMistralACPIncompleteReap(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m, w := acpUnitPool(t)
		w.done = make(chan struct{})
		w.stdin = &acpNopWriteCloser{}
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		start := time.Now()
		err := m.close(ctx)
		require.ErrorIs(t, err, context.Canceled)
		require.ErrorIs(t, err, errACPCloseReapTimeout)
		require.Equal(t, 3*time.Second, time.Since(start))
		close(w.done)
		<-m.closedDone
	})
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
	account := mistralSvcAccount("vibe_acp", nil)
	var result *OpenAIForwardResult
	_, resp, finish, err := openACPStream(cancelCtx, svc, account, upstream.URL+"/stall-before-done", input, &result, &err)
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
		account := mistralSvcAccount("vibe_acp", nil)
		var result *OpenAIForwardResult
		var err error
		ctx, resp, finish, err := openACPStream(ctx, svc, account, upstream.URL+"/truncated", input, &result, &err)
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

	writeTAR := func(dst io.Writer, entries []*tar.Header) {
		t.Helper()
		writer := tar.NewWriter(dst)
		for _, header := range entries {
			require.NoError(t, writer.WriteHeader(header))
			if header.Typeflag == tar.TypeReg {
				_, err := writer.Write(make([]byte, header.Size))
				require.NoError(t, err)
			}
		}
		require.NoError(t, writer.Close())
	}
	archive := func(entries ...*tar.Header) *os.File {
		var buffer bytes.Buffer
		compressed := gzip.NewWriter(&buffer)
		writeTAR(compressed, entries)
		require.NoError(t, compressed.Close())
		return writeACPTempFile(t, buffer.Bytes(), "vibe-*.tar.gz")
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
		writeTAR(compressed, entries)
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
func recvACP[T any](t *testing.T, ch <-chan T, what string) T {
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

func waitACPInstallStatus(t *testing.T, cfg *config.Config) MistralACPInstallStatus {
	t.Helper()
	const limit = 30 * time.Second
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
	status := waitACPInstallStatus(t, cfg)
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
	require.Equal(t, "ready", waitACPInstallStatus(t, cfg).Status)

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
	failed := waitACPInstallStatus(t, cfg)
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
	ready := waitACPInstallStatus(t, cfg)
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
	final := waitACPInstallStatus(t, cfg)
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
	require.Equal(t, "ready", waitACPInstallStatus(t, cfg2).Status)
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

func serveGatedACPRelease(t *testing.T, capacity int) (<-chan struct{}, func(), *atomic.Int32) {
	t.Helper()
	entered := make(chan struct{}, capacity)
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
	unblock := sync.OnceFunc(func() { close(release) })
	t.Cleanup(unblock)
	return entered, unblock, requests
}

func joinACPInstall(t *testing.T, root, label string) <-chan error {
	t.Helper()
	joined := make(chan struct{}, 1)
	waiterErr := make(chan error, 1)
	go func() {
		barrier := acpBarrierCtx{Context: context.Background(), onDone: func() {
			select {
			case joined <- struct{}{}:
			default:
			}
		}}
		_, runErr := ensureACPRuntime(barrier, root)
		waiterErr <- runErr
	}()
	recvACP(t, joined, label)
	return waiterErr
}

func TestMistralACPConcurrencyRelativeDataDirAndCancel(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	entered, _, requests := serveGatedACPRelease(t, 4)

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

	waiterErr := joinACPInstall(t, managerRoot, "request-time join")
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

	settled := waitACPInstallStatus(t, cfg)
	require.Equal(t, "failed", settled.Status)
	require.NotEmpty(t, settled.Error)
	_, markerErr := os.Stat(filepath.Join(root, acpVersionDir, ".acp-verified"))
	require.ErrorIs(t, markerErr, os.ErrNotExist)
	rawReplaced, err := os.ReadFile(target)
	require.NoError(t, err)
	require.Contains(t, string(rawReplaced), "0.0.1")

	// A failed download must not delete a binary that another process put on disk.
	dlEntered, releaseDownload, _ := serveGatedACPRelease(t, 2)
	cfg2, root2 := newACPTestConfig(t)
	require.Equal(t, "downloading", StartMistralACPInstall(cfg2).Status)
	recvACP(t, dlEntered, "release download request")
	writeMistralFakeACP(t, filepath.Join(root2, acpVersionDir), mistralVibeVersion)
	releaseDownload()
	require.Equal(t, "failed", waitACPInstallStatus(t, cfg2).Status)
	require.Equal(t, "verifying", StartMistralACPInstall(cfg2).Status)
	placedFinal := waitACPInstallStatus(t, cfg2)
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
	fail503 := waitACPInstallStatus(t, cfg3)
	require.Equal(t, "failed", fail503.Status)

	require.NotEmpty(t, fail503.Error)
	require.Equal(t, "failed", GetMistralACPInstallStatus(cfg3).Status)

	require.Equal(t, "downloading", StartMistralACPInstall(cfg3).Status)
	fail502 := waitACPInstallStatus(t, cfg3)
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
	failed := waitACPInstallStatus(t, cfg)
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
	missing := waitACPInstallStatus(t, cfg2)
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
	replaced := waitACPInstallStatus(t, cfg3)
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
		local := waitACPInstallStatus(t, cfg4)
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
	waiterErr := joinACPInstall(t, root2, "waiter join")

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
	require.Equal(t, MistralACPInstallStatus{Status: "ready", Progress: 100}, waitACPInstallStatus(t, cfg))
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
	failed := waitACPInstallStatus(t, cfg)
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
	require.Equal(t, "ready", waitACPInstallStatus(t, cfg).Status)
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
	require.Equal(t, "failed", waitACPInstallStatus(t, cfg).Status)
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
	ready := waitACPInstallStatus(t, cfg2)
	require.Equal(t, "ready", ready.Status)
	require.Equal(t, 100, ready.Progress)
	marker, err := os.ReadFile(filepath.Join(root2, "v3.2.0", ".acp-verified"))
	require.NoError(t, err)
	require.Equal(t, "private-glibc\n", string(marker))
	require.Zero(t, requests.Load())

	cfg3, root3 := newACPTestConfig(t)
	require.NoError(t, os.WriteFile(setup(root3), []byte(mistralFakeACPScript(t, "0.0.1")), 0700))
	require.Equal(t, "verifying", StartMistralACPInstall(cfg3).Status)
	require.Equal(t, "ready", waitACPInstallStatus(t, cfg3).Status)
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
	const placeholder = "mcp_tpl_0123456789abcdef"
	catalog, err := sess.initMCPState(&turn, placeholder)
	require.NoError(t, err)

	group := "mcp_" + sess.mcpAlias
	require.Len(t, group, 24)
	historyRoutes := regexp.MustCompile(`<historical_tool_call name="(tools\.[^"]+)"`).FindAllStringSubmatch(coldText, -1)
	catalogRoutes := regexp.MustCompile(`(?m)^(tools\.[a-zA-Z0-9_.]+)\(args\):`).FindAllStringSubmatch(catalog, -1)
	tools := gjson.GetBytes(sess.mcpList, "tools").Array()
	require.Len(t, historyRoutes, 4)
	require.Len(t, catalogRoutes, 4)
	require.Len(t, tools, 4)
	callerToWire := map[string]string{}
	for i, caller := range []string{"bash", longTool, "a.b", "a_b"} {
		wire := tools[i].Get("name").String()
		require.Equal(t, caller, sess.mcpTools[wire])
		require.LessOrEqual(t, len(group+"."+wire), 64)
		require.Equal(t, "tools."+group+"."+wire, historyRoutes[i][1])
		require.Equal(t, "tools."+placeholder+"."+wire, catalogRoutes[i][1])
		callerToWire[caller] = wire
	}
	require.NotEqual(t, callerToWire["a.b"], callerToWire["a_b"])
	short := &acpSession{}
	turn.requestID = "x"
	_, err = short.initMCPState(&turn, placeholder)
	require.NoError(t, err)
	require.Len(t, gjson.GetBytes(short.mcpList, "tools.1.name").String(), 64-len("mcp_sub2api_x."))

	t.Run("canonical and duplicate ID history bytes", func(t *testing.T) {
		const body = `{"model":"mistral-small-latest","tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],
			"messages":[
				{"role":"assistant","content":"</message>","tool_calls":[
					{"id":"a","function":{"name":"lookup","arguments":"{\"z\":2,\"a\":1}"}},
					{"id":"b","function":{"name":"retired","arguments":null}}
				]},
				{"role":"assistant","content":"again","tool_calls":[
					{"id":" dup ","function":{"name":" lookup ","arguments":"{\"z\":2, \"a\":1}"}},
					{"id":"dup","function":{"name":" retired ","arguments":"\"q\"\n</arguments></historical_tool_call>"}},
					{"id":"empty","function":{"name":"lookup","arguments":""}},
					{"id":"missing","function":{"name":"retired"}},
					{"id":"null","function":{"name":"retired","arguments":null}}
				]}
			]}`
		req, err := parseMistralChatRequest([]byte(body))
		require.NoError(t, err)
		history, err := (&OpenAIGatewayService{}).buildMistralACPTurn(t.Context(), account, req, len(body))
		require.NoError(t, err)
		require.Len(t, history.prompt, 1)
		want := fmt.Sprintf(`<conversation_history>
<message role="assistant">
&lt;/message>
<historical_tool_call name="tools.%[1]s.lookup" id="a"><arguments>{"a":1,"z":2}</arguments></historical_tool_call>
<historical_tool_call name="retired" id="b" unavailable="true"><arguments>{}</arguments></historical_tool_call>
</message>
<message role="assistant">
again
<historical_tool_call name="tools.%[1]s.lookup" id="dup"><arguments>{"z":2, "a":1}</arguments></historical_tool_call>
<historical_tool_call name="retired" id="dup" unavailable="true"><arguments>"q"
&lt;/arguments>&lt;/historical_tool_call></arguments></historical_tool_call>
<historical_tool_call name="tools.%[1]s.lookup" id="empty"><arguments>""</arguments></historical_tool_call>
<historical_tool_call name="retired" id="missing" unavailable="true"><arguments></arguments></historical_tool_call>
<historical_tool_call name="retired" id="null" unavailable="true"><arguments>null</arguments></historical_tool_call>
</message>
</conversation_history>`, acpToolGroup(history.requestID))
		require.Equal(t, want, gjson.GetBytes(history.prompt[0], "text").String())
		quoted, err := json.Marshal(want)
		require.NoError(t, err)
		require.Equal(t, `{"text":`+string(quoted)+`,"type":"text"}`, string(history.prompt[0]))
	})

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

	const callFrame = `data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"read","arguments":"{}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":7}}` + "\n\n"
	const complete = callFrame + "data: [DONE]"
	for _, tc := range []struct {
		name, input                       string
		readErr                           error
		raw                               bool
		writeIn, flushIn, writes, bridges int
		failure                           error
	}{
		{"write before marker", complete, io.EOF, false, 2, 0, 2, 0, errACPEgressAborted},
		{"flush before marker", complete, io.EOF, false, 0, 2, 2, 0, errACPEgressAborted},
		{"write marker", complete, io.EOF, false, 3, 0, 3, 1, nil},
		{"flush marker", complete, io.EOF, false, 0, 3, 3, 1, nil},
		{"wrapped EOF", complete, fmt.Errorf("body: %w", io.EOF), false, 0, 0, 1, 0, errACPUpstreamTruncated},
		{"immediate fallback flush", callFrame + callFrame, io.EOF, false, 0, 1, 1, 0, errACPEgressAborted},
		{"EOF fallback flush", callFrame + `data: {"choices":[],"usage":{"prompt_tokens":7}}` + "\n\n", io.EOF, false, 0, 1, 1, 0, errACPUpstreamTruncated},
		{"raw write", callFrame, io.EOF, true, 1, 0, 1, 0, errACPEgressAborted},
		{"raw flush after marker", complete + "\n\ntrailing", nil, true, 0, 1, 1, 0, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m, w := acpUnitPool(t)
			w.cap, w.token = "cap", "token"
			s := makeSess(false)
			if tc.raw {
				s.mcpTools = nil
			}
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			step := &acpStep{turn: acpPoolTurn(1, "probe"), signals: newACPTurnSignals(), stepActive: true,
				callerCtx: t.Context(), upstreamCtx: ctx, cancelUpstream: cancel, cancelEmit: cancel}
			s.id, s.prompt.done, s.step = "probe", make(chan struct{}), step
			w.sessionsByID[s.id] = s
			reads := 0
			m.upstream = acpUpstreamObserver{do: func(*http.Request, string, int64, int) (*http.Response, error) {
				resp := mistralTSSE(200, "")
				resp.Body = io.NopCloser(acpIOFunc(func(p []byte) (int, error) {
					reads++
					if reads > 1 {
						return 0, io.ErrUnexpectedEOF
					}
					return copy(p, tc.input), tc.readErr
				}))
				return resp, nil
			}}
			r := httptest.NewRequest("POST", "/w/cap/v1/chat/completions", strings.NewReader("{}"))
			r.Header.Set("Authorization", "Bearer token")
			r.Header.Set("X-Affinity", s.id)
			probe := &acpFrameProbe{httptest.NewRecorder(), tc.writeIn, tc.flushIn}
			m.egressMux().ServeHTTP(probe, r)
			require.Equal(t, 1, reads)
			require.Equal(t, tc.writes, tc.writeIn-probe.writeIn)
			flushes := tc.writes
			if tc.writeIn > 0 {
				flushes--
			}
			require.Equal(t, flushes, tc.flushIn-probe.flushIn)
			if tc.raw && tc.writeIn == 0 {
				require.Equal(t, tc.input, probe.Body.String())
			}
			require.Zero(t, step.inFlight)
			var result acpTurnResult
			require.ErrorIs(t, s.sealStepLocked(step, &result), tc.failure)
			require.Len(t, result.attempts, 1)
			require.Equal(t, http.StatusOK, result.attempts[0].statusCode)
			require.Equal(t, 7, result.usage.InputTokens)
			require.Equal(t, tc.bridges, result.bridgeActivations)
		})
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
		joined := string(bytes.Join(final, nil))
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
		joined := string(bytes.Join(append(emitted1, emitted2...), nil))
		require.Equal(t, 1, strings.Count(joined, "let me check"))
		require.Contains(t, joined, `"name":"re"`)
		require.Contains(t, joined, `"name":"ad_file"`)
		final, bridged := b.finalize(true)
		require.False(t, bridged)
		require.Equal(t, "data: [DONE]\n\n", string(bytes.Join(final, nil)))
	})

	t.Run("mixed projections and raw fallback bytes", func(t *testing.T) {
		b := newACPEgressBridge(makeSess(false))
		const mixed = `{"extra":8,"choices":[{"index":0,"tag":1,"delta":{"role":"assistant","content":"one","other":4,"tool_calls":[{"function":{"name":"read","arguments":"{}"}}]}},{"index":1,"delta":{"reasoning_content":"two"}},{"index":2,"delta":null}],"usage":{"prompt_tokens":3}}`
		const text = `data: {"choices":[{"delta":{"content":"one","other":4,"role":"assistant"},"finish_reason":null,"index":0,"tag":1},{"delta":{"reasoning_content":"two"},"finish_reason":null,"index":1},{"delta":null,"finish_reason":null,"index":2}],"extra":8}` + "\n\n"
		const tools = `data: {"choices":[{"delta":{"other":4,"tool_calls":[{"function":{"name":"read","arguments":"{}"}}]},"index":0,"tag":1},{"delta":{},"index":1},{"delta":null,"index":2}],"extra":8,"usage":{"prompt_tokens":3}}` + "\n\n"
		require.Equal(t, [][]byte{[]byte(text)}, b.feedChunk([]byte(mixed)))
		const terminal = `{"choices":[{"finish_reason":"stop","delta":{"tool_calls":[],"content":"last","x":7}},{"delta":"raw"}],"usage":{"completion_tokens":2}}`
		const last = `data: {"choices":[{"delta":{"content":"last","tool_calls":[],"x":7},"finish_reason":null},{"delta":"raw","finish_reason":null}]}` + "\n\n"
		const stop = `data: {"choices":[{"delta":{"tool_calls":[],"x":7},"finish_reason":"stop"},{"delta":"raw"}],"usage":{"completion_tokens":2}}` + "\n\n"
		require.Equal(t, [][]byte{[]byte(last)}, b.feedChunk([]byte(terminal)))
		const fallback = `{ "extra": 9, "choices": "bad" }`
		require.Equal(t, [][]byte{[]byte(tools), []byte(stop), []byte("data: " + fallback + "\n\n")}, b.feedChunk([]byte(fallback)))
		require.Equal(t, [][]byte{[]byte("data: " + mixed + "\n\n")}, b.feedChunk([]byte(mixed)))
	})

	t.Run("parallel_tool_calls=false, length stop, invalid args, and missing DONE never synthesize", func(t *testing.T) {
		// singleCall with 2 calls flushes both original calls verbatim.
		bSingle := newACPEgressBridge(makeSess(true))
		bSingle.feedChunk([]byte(`{"id":"c2","model":"m","created":10,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"bash","arguments":"{\"command\":\"ls\"}"}},{"index":1,"id":"b","function":{"name":"read","arguments":"{\"path\":\"x\"}"}}]}}]}`))
		bSingle.feedChunk([]byte(`{"id":"c2","model":"m","created":10,"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`))
		final, bridged := bSingle.finalize(true)
		require.False(t, bridged)
		joined := string(bytes.Join(final, nil))
		require.Contains(t, joined, `"name":"bash"`)
		require.Contains(t, joined, `"name":"read"`)
		require.Contains(t, joined, "data: [DONE]\n\n")

		// finish_reason=length must never bridge.
		bLen := newACPEgressBridge(makeSess(false))
		bLen.feedChunk([]byte(`{"id":"c3","model":"m","created":10,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"bash","arguments":"{\"command\":\"ls\"}"}}]},"finish_reason":"length"}]}`))
		finalLen, bridgedLen := bLen.finalize(true)
		require.False(t, bridgedLen)
		require.NotContains(t, string(bytes.Join(finalLen, nil)), "run_typescript")

		// Complete valid args followed by EOF WITHOUT [DONE] must never synthesize run_typescript or [DONE].
		bEOF := newACPEgressBridge(makeSess(false))
		bEOF.feedChunk([]byte(`{"id":"c4","model":"m","created":10,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"bash","arguments":"{\"command\":\"ls\"}"}}]},"finish_reason":"tool_calls"}]}`))
		finalEOF, bridgedEOF := bEOF.finalize(false)
		require.False(t, bridgedEOF)
		joinedEOF := string(bytes.Join(finalEOF, nil))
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
			joinedInvalid := string(bytes.Join(finalInvalid, nil))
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
	wantIDs := map[string]struct{}{"c1": {}, "c2": {}, "c3": {}, "c4": {}}
	out := applyEgressCorrectiveHints(body, sess, step, &mu)
	require.Equal(t, wantIDs, step.hintedToolCallIDs)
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
	outAgain := applyEgressCorrectiveHints(body, sess, step, &mu)
	require.Equal(t, body, outAgain)
	require.Equal(t, wantIDs, step.hintedToolCallIDs)
	sess.step = step
	var result acpTurnResult
	require.NoError(t, sess.sealStepLocked(step, &result))
	require.Equal(t, 4, result.correctiveHints)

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
			got := applyEgressCorrectiveHints([]byte(tc.body), sess, freshStep, &mu)
			require.Equal(t, tc.body, string(got))
			require.Empty(t, freshStep.hintedToolCallIDs)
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
		account := mistralSvcAccount(mistralModeVibeACP, nil)
		var result *OpenAIForwardResult
		var fwErr error
		_, resp, finish, err := openACPStream(t.Context(), svc, account, mistralSvcTarget, input, &result, &fwErr)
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
		var res2 *OpenAIForwardResult
		var fwErr2 error
		_, resp2, finish2, err := openACPStream(t.Context(), svc, account, mistralSvcTarget, stallInput, &res2, &fwErr2)
		require.NoError(t, err)
		_, readErr := io.ReadAll(resp2.Body)
		_ = resp2.Body.Close()
		finish2()
		require.ErrorIs(t, readErr, errACPIdleTimeout)

		// 3. When a reader pauses so a later semantic chunk blocks in pw.Write, the independent
		// idle watchdog still expires and aborts the blocked write with errACPIdleTimeout BEFORE
		// the reader resumes (zero deadlock, no generic errMistralStreamInterrupted).
		blockInput := acpChat("emit-block-idle", true)
		var res3 *OpenAIForwardResult
		var fwErr3 error
		_, resp3, finish3, err := openACPStream(t.Context(), svc, account, mistralSvcTarget, blockInput, &res3, &fwErr3)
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
		newCtx, cancelNew := context.WithCancel(t.Context())
		defer cancelNew()
		go func() {
			_ = worker.call(mgr, newCtx, "session/new", map[string]any{"cwd": filepath.Join(worker.home, "cwd"), "mcpServers": []any{}}, nil)
		}()
		require.Eventually(t, func() bool {
			_, statErr := os.Stat(closedMarker)
			return statErr == nil
		}, 10*time.Second, 10*time.Millisecond)
		cancelNew()

		// Now issue a real RPC write through launchWorker's production stdin writer goroutine -> hits real EPIPE.
		writeErr := worker.call(mgr, t.Context(), "session/close", map[string]any{"sessionId": "s-broken"}, nil)
		require.Error(t, writeErr)
		require.ErrorIs(t, writeErr, syscall.EPIPE)
		require.ErrorIs(t, worker.closeCause(mgr), syscall.EPIPE)
	})

	t.Run("unexpected process exit preserves ExitCode, stderr tail, and structured log fields", func(t *testing.T) {
		sink := captureACPLogs(t)
		svc, _ := newACPGateway(t, nil, "SUB2API_FAKE_EXIT_STDERR="+acpShellQuote("fatal crash tail with Bearer secret999"))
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
		var res *OpenAIForwardResult
		var fwErr error
		_, resp, finish, err := openACPStream(t.Context(), svc, account, mistralSvcTarget, input, &res, &fwErr)
		require.NoError(t, err)
		body, ok := resp.Body.(*mistralACPBody)
		require.True(t, ok)
		reader := bufio.NewReader(resp.Body)
		first, err := reader.ReadString('\n')
		require.NoError(t, err)
		require.Contains(t, first, "first")
		// Pause reading while triggering >8 MiB queue overflow in the runtime.
		require.NoError(t, os.WriteFile(releaseFile, []byte("go"), 0600))
		recvACP(t, body.done, "overflow producer exit")
		_, readErr := io.ReadAll(reader)
		_ = resp.Body.Close()
		finish()
		require.ErrorIs(t, readErr, errACPSessionBufferOverflow)
		require.NotErrorIs(t, readErr, errMistralStreamInterrupted)

		// Manager shutdown during blocked read delivers errACPManagerStopped, not errMistralStreamInterrupted.
		svc2, _ := newACPGateway(t, nil)
		input2 := acpChat("keepalive-stall", true)
		var res2 *OpenAIForwardResult
		var fwErr2 error
		_, resp2, finish2, err := openACPStream(t.Context(), svc2, account, mistralSvcTarget, input2, &res2, &fwErr2)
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
		m, w := acpUnitPool(t)
		defer m.cancel()
		defer w.cancel()
		sess := &acpSession{
			accountID:  account.ID,
			configHash: "cfg-cancel",
			prefixHash: "pref-1",
			id:         "s-cancel",
			notify:     make(chan struct{}, 1),
			abortCh:    make(chan struct{}),
			prompt:     acpRPCResult{done: make(chan struct{})},
		}
		pending := &acpPendingCall{
			call:  acpToolCall{id: "Ab12Cd34E", name: "lookup", arguments: json.RawMessage(`{"q":1}`)},
			reply: make(chan json.RawMessage, 1),
		}
		sess.frozenBatch = []*acpPendingCall{pending}
		w.stdin, w.done = &acpNopWriteCloser{}, make(chan struct{})
		w.parkedSessions = []*acpSession{sess}
		w.sessionsByID[sess.id], w.sessionsByMCP[sess.mcpToken] = sess, sess
		close(w.done)
		turn := &acpTurn{
			account:       account,
			configHash:    "cfg-cancel",
			prefixHash:    "pref-2",
			resumePrefix:  "pref-1",
			resumeCalls:   []acpToolCall{pending.call},
			resumeResults: map[string]json.RawMessage{"Ab12Cd34E": json.RawMessage(`"42"`)},
		}
		// Pre-populate a second batch call AND close prompt with unsolicited stopReason:"cancelled".
		second := &acpPendingCall{call: acpToolCall{id: "Zz99Yy88X", name: "lookup", arguments: json.RawMessage(`{"q":2}`)}, reply: make(chan json.RawMessage, 1)}
		sess.pendingBatch = []*acpPendingCall{second}
		sess.prompt.reply = json.RawMessage(`{"stopReason":"cancelled"}`)
		close(sess.prompt.done)
		go func() {
			for frame := range w.write {
				if frame.ack != nil {
					frame.ack <- errACPWorkerStopped
				}
			}
		}()
		emittedTools := false
		var frozen []*acpPendingCall
		res, turnErr := m.runTurn(t.Context(), turn, func(_ context.Context, kind, _ string, _ []acpToolCall) error {
			if kind == "resumed" {
				m.mu.Lock()
				sess.freezeLocked()
				frozen = sess.frozenBatch
				m.mu.Unlock()
			}
			if kind == "tools" {
				emittedTools = true
			}
			return nil
		})
		w.closeTransport(m, errACPWorkerStopped)
		m.wg.Wait()
		close(w.write)
		require.Len(t, frozen, 1)
		require.Same(t, second, frozen[0])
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

	const layout = `{"model":"mistral-small-latest","stream":%t,"tool_choice":%s,"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],"messages":[%s]}`
	continuation := func(t *testing.T, service *OpenAIGatewayService, choice, initial, reply string, stream bool) string {
		t.Helper()
		messages := fmt.Sprintf(`{"role":"user","content":%q}`, initial)
		status, raw, _, err := acpSend(t.Context(), service, mistralSvcTarget, fmt.Sprintf(layout, false, choice, messages))
		require.NoError(t, err)
		require.Equal(t, http.StatusOK, status)
		assistant := gjson.GetBytes(raw, "choices.0.message")
		id := assistant.Get("tool_calls.0.id").String()
		require.NotEmpty(t, id)
		messages += "," + assistant.Raw + fmt.Sprintf(`,{"role":"tool","tool_call_id":%q,"content":%q}`, id, reply)
		return fmt.Sprintf(layout, stream, choice, messages)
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
				body := continuation(t, svc, choice.raw, "tool:lookup", "42", stream)
				status2, raw2, _, err2 := acpSend(t.Context(), svc, mistralSvcTarget, body)
				require.ErrorIs(t, err2, errMistralRequiredToolMissing)
				require.Zero(t, status2)
				require.Empty(t, raw2, "withheld text must not be flushed when required tool is missing")
			})
		}
	}

	// 2. tool_choice="required" resume WITH a new tool call succeeds.
	chain := continuation(t, svc, `"required"`, "tool-chain:lookup", "first", false)
	status, raw, _, err := acpSend(t.Context(), svc, mistralSvcTarget, chain)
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
	autoReq2 := continuation(t, autoSvc, `"auto"`, "tool:lookup", "42", true)
	account := mistralSvcAccount(mistralModeVibeACP, nil)
	var autoRes *OpenAIForwardResult
	var autoErr error
	_, respAuto, finishAuto, err := openACPStream(t.Context(), autoSvc, account, mistralSvcTarget, autoReq2, &autoRes, &autoErr)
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
