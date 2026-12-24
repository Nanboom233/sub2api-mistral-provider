//go:build unit

// sub2api-package: backend/internal/service
package service

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/iotest"
	"testing/synctest"
	"time"

	"github.com/Wei-Shaw/sub2api/ent/channelmonitor"
	"github.com/Wei-Shaw/sub2api/ent/channelmonitorrequesttemplate"
	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/Wei-Shaw/sub2api/internal/pkg/apicompat"
	infraerrors "github.com/Wei-Shaw/sub2api/internal/pkg/errors"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

type mistralSvcUpstream struct {
	HTTPUpstream
	mu       sync.Mutex
	requests []*http.Request
	bodies   []string
	respond  func(int, *http.Request) (*http.Response, error)
}

func (u *mistralSvcUpstream) Do(r *http.Request, _ string, _ int64, _ int) (*http.Response, error) {
	var body []byte
	if r.Body != nil {
		body, _ = io.ReadAll(r.Body)
		_ = r.Body.Close()
		r.Body = io.NopCloser(bytes.NewReader(body))
	}
	u.mu.Lock()
	u.requests, u.bodies = append(u.requests, r), append(u.bodies, string(body))
	count := len(u.requests)
	u.mu.Unlock()
	return u.respond(count, r)
}

func mistralSvcReply(status int, body string, header ...string) *http.Response {
	h := http.Header{"Content-Type": {"application/json"}}
	for i := 0; i+1 < len(header); i += 2 {
		h.Set(header[i], header[i+1])
	}
	return &http.Response{StatusCode: status, Header: h, Body: io.NopCloser(strings.NewReader(body))}
}

type mistralSvcRepo struct {
	AccountRepository
	mu               sync.Mutex
	holds            map[string]time.Time
	limited          time.Time
	snapshot         MistralQuotaSnapshot
	persistedWrites  int
	resets           int
	quotaWipe        int
	accounts         map[int64]*Account
	listByPlatform   map[string][]Account
	onUpdateSnapshot func(*Account, MistralQuotaSnapshot) (map[string]any, error)
}

func (r *mistralSvcRepo) GetByID(_ context.Context, id int64) (*Account, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	account := r.accounts[id]
	if account == nil {
		return nil, ErrAccountNotFound
	}
	cloned := *account
	cloned.Credentials = maps.Clone(account.Credentials)
	cloned.Extra = maps.Clone(account.Extra)
	return &cloned, nil
}

func (r *mistralSvcRepo) ListByPlatform(_ context.Context, platform string) ([]Account, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.listByPlatform == nil {
		return nil, nil
	}
	items := r.listByPlatform[platform]
	out := make([]Account, len(items))
	copy(out, items)
	return out, nil
}

func (r *mistralSvcRepo) SetModelRateLimit(_ context.Context, _ int64, key string, until time.Time, _ ...string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.holds == nil {
		r.holds = map[string]time.Time{}
	}
	r.holds[key] = until
	return nil
}

func (r *mistralSvcRepo) SetRateLimited(_ context.Context, _ int64, until time.Time) error {
	r.limited = until
	return nil
}

func (r *mistralSvcRepo) UpdateMistralQuotaSnapshot(_ context.Context, account *Account, snapshot MistralQuotaSnapshot) (map[string]any, error) {
	r.mu.Lock()
	fn := r.onUpdateSnapshot
	current := account
	if r.accounts != nil && account != nil && r.accounts[account.ID] != nil {
		current = r.accounts[account.ID]
	}
	currentKey := MistralQuotaConnectionKey(current)
	r.mu.Unlock()
	if fn != nil {
		return fn(account, snapshot)
	}
	if snapshot.ConnectionKey != currentKey {
		return nil, ErrMistralQuotaSnapshotStale
	}
	r.mu.Lock()
	r.snapshot = snapshot
	r.persistedWrites++
	r.mu.Unlock()
	saved := map[string]any{"updated_at": snapshot.ObservedAt.UTC().Format(time.RFC3339Nano)}
	for wallet, fields := range snapshot.Updates {
		next := maps.Clone(fields)
		maps.DeleteFunc(next, func(_ string, v any) bool { return v == nil })
		saved[wallet] = next
	}
	return saved, nil
}

func (r *mistralSvcRepo) ResetQuotaUsedAndClearRateLimitCooldown(context.Context, int64) error {
	r.resets++
	return nil
}

func (r *mistralSvcRepo) ClearMistralQuotaState(context.Context, int64) error {
	r.quotaWipe++
	return nil
}

func mistralSvcAccount(mode string, extra map[string]any) *Account {
	if extra == nil {
		extra = map[string]any{}
	}
	return &Account{ID: 41, Name: "Mistral", Platform: PlatformMistral, Type: AccountTypeAPIKey, Concurrency: 1, Status: StatusActive, Schedulable: true,
		Credentials: map[string]any{"api_key": "sk-mistral-secret", "account_mode": mode}, Extra: extra}
}

func mistralSvcGateway(respond func(int, *http.Request) (*http.Response, error)) (*OpenAIGatewayService, *mistralSvcUpstream, *mistralSvcRepo) {
	cfg := &config.Config{}
	upstream, repo := &mistralSvcUpstream{respond: respond}, &mistralSvcRepo{}
	return &OpenAIGatewayService{cfg: cfg, httpUpstream: upstream, rateLimitService: NewRateLimitService(repo, nil, cfg, nil, nil)}, upstream, repo
}

func mistralSvcContext(body string) *gin.Context {
	gin.SetMode(gin.TestMode)
	c, _ := gin.CreateTestContext(httptest.NewRecorder())
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	return c
}

const mistralSvcTarget = "https://api.mistral.ai/v1/chat/completions"

func TestMistralHTTPLanePayloadAndNormalizer(t *testing.T) {
	body := `{"model":"Mistral/Mistral-Small-Latest","stream":false,"seed":7,"stream_options":{"include_usage":true},"user":"u","foo":"kept",
		"reasoning_effort":"high","messages":[{"role":"system","content":"S1"},{"role":"developer","content":"S2"},
		{"role":"user","content":"Q"},{"role":"assistant","content":null,"tool_calls":[{"id":"call_abc","type":"function","function":{"name":"f","arguments":"{}"}}]},
		{"role":"tool","tool_call_id":"call_abc","content":"R"}],
		"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]}`
	var mapped string
	svc, upstream, _ := mistralSvcGateway(nil)
	upstream.respond = func(n int, _ *http.Request) (*http.Response, error) {
		mapped = gjson.Get(upstream.bodies[n-1], "messages.2.tool_calls.0.id").String()
		return mistralSvcReply(http.StatusOK, `{"choices":[{"index":0,"message":{"role":"assistant","content":[{"type":"thinking","thinking":[{"type":"text","text":"plan"}]},{"type":"text","text":"done"}],`+
			`"tool_calls":[{"id":"`+mapped+`","type":"function","function":{"name":"f","arguments":"{}"}}]},"finish_reason":"stop"}]}`, "Mistral-Correlation-Id", "corr-1"), nil
	}
	account := mistralSvcAccount(mistralModeVibeHTTP, nil)
	resp, err := svc.sendMistralCCUpstreamRequest(context.Background(), mistralSvcContext(body), account, mistralSvcTarget, []byte(body), false, "sk-mistral-secret", "", nil)
	require.NoError(t, err)
	raw, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.Equal(t, "corr-1", resp.Header.Get("X-Request-Id"))

	sent := upstream.bodies[0]
	require.Equal(t, "mistral-small-latest", gjson.Get(sent, "model").String())
	require.Equal(t, "S1\n\nS2", gjson.Get(sent, "messages.0.content").String())
	require.Len(t, mapped, 9, "tool ids use the Vibe 9-character form")
	require.Equal(t, mapped, gjson.Get(sent, "messages.3.tool_call_id").String())
	require.Equal(t, int64(7), gjson.Get(sent, "random_seed").Int())
	require.Equal(t, "kept", gjson.Get(sent, "foo").String())
	require.Equal(t, "high", gjson.Get(sent, "reasoning_effort").String(), "without metadata the effort passes through")
	for _, dropped := range []string{"seed", "stream_options", "user"} {
		require.False(t, gjson.Get(sent, dropped).Exists(), dropped)
	}
	require.Equal(t, "secondary_call", gjson.Get(sent, "metadata.call_type").String())
	require.Equal(t, "mistral-client-python/Mistral-Vibe/3.2.0", upstream.requests[0].Header.Get("User-Agent"))
	require.Equal(t, "Bearer sk-mistral-secret", upstream.requests[0].Header.Get("Authorization"))
	require.NotEmpty(t, upstream.requests[0].Header.Get("X-Affinity"))

	require.Equal(t, "call_abc", gjson.GetBytes(raw, "choices.0.message.tool_calls.0.id").String(), "mapped ids are restored")
	require.Equal(t, "plan", gjson.GetBytes(raw, "choices.0.message.reasoning_content").String())
	require.Equal(t, "done", gjson.GetBytes(raw, "choices.0.message.content").String())
	require.Equal(t, "tool_calls", gjson.GetBytes(raw, "choices.0.finish_reason").String())

	norm := newMistralCCResponseNormalizer(io.NopCloser(strings.NewReader(`{"choices":[{"index":0,"message":{"role":"assistant","tool_calls":[null,{"id":"`+mapped+`","type":"function","function":{"name":"f","arguments":"{}"}}]},"finish_reason":"stop"}]}`)), false, map[string]string{mapped: "call_abc"}, nil)
	rawNullCall, err := io.ReadAll(norm)
	require.NoError(t, err)
	require.Equal(t, "call_abc", gjson.GetBytes(rawNullCall, "choices.0.message.tool_calls.1.id").String())
	require.Equal(t, "tool_calls", gjson.GetBytes(rawNullCall, "choices.0.finish_reason").String())

	canceledNorm := newMistralCCResponseNormalizer(io.NopCloser(io.MultiReader(strings.NewReader("data: {\"id\":"), iotest.ErrReader(context.Canceled))), true, nil, nil)
	_, err = io.ReadAll(canceledNorm)
	require.ErrorIs(t, err, context.Canceled)

	// PayG uses the API lane: no Vibe attribution.
	upstream.respond = func(int, *http.Request) (*http.Response, error) {
		return mistralSvcReply(http.StatusOK, `{"choices":[]}`), nil
	}
	c := mistralSvcContext(body)
	c.Request.Header.Set("User-Agent", "mistral-client-python/mistral-vibe/3.2.0")
	_, err = svc.sendMistralCCUpstreamRequest(context.Background(), c, mistralSvcAccount(AccountModePayG, nil), mistralSvcTarget, []byte(body), false, "sk-mistral-secret", "", nil)
	require.NoError(t, err)
	require.Empty(t, upstream.requests[1].Header.Get("User-Agent"))
	require.False(t, gjson.Get(upstream.bodies[1], "metadata.call_type").Exists())

	invalid, err := svc.sendMistralCCUpstreamRequest(context.Background(), mistralSvcContext(""), account, mistralSvcTarget, []byte(`{"messages":"x"}`), false, "k", "", nil)
	require.NoError(t, err)
	require.Equal(t, http.StatusBadRequest, invalid.StatusCode)

	// Valid 9-character IDs pass through unchanged; invalid and duplicate IDs map deterministically.
	multiTurn := `{"model":"mistral-small-latest","messages":[
		{"role":"user","content":"Q1"},
		{"role":"assistant","content":null,"tool_calls":[{"id":"Ab12Cd34E","type":"function","function":{"name":"f","arguments":"{}"}},{"id":"call_abc","type":"function","function":{"name":"f","arguments":"{}"}}]},
		{"role":"tool","tool_call_id":"Ab12Cd34E","content":"R1"},
		{"role":"tool","tool_call_id":"call_abc","content":"R2"},
		{"role":"user","content":"Q2"},
		{"role":"assistant","content":null,"tool_calls":[{"id":"Ab12Cd34E","type":"function","function":{"name":"f","arguments":"{}"}},{"id":"call_abc","type":"function","function":{"name":"f","arguments":"{}"}}]},
		{"role":"tool","tool_call_id":"Ab12Cd34E","content":"R3"},
		{"role":"tool","tool_call_id":"call_abc","content":"R4"}
	]}`
	parsedReq, err := parseMistralChatRequest([]byte(multiTurn))
	require.NoError(t, err)
	payload1, rev1, err := buildMistralHTTPPayload(parsedReq, account, mistralModeVibeHTTP, "sess-1", false)
	require.NoError(t, err)
	payload2, rev2, err := buildMistralHTTPPayload(parsedReq, account, mistralModeVibeHTTP, "sess-1", false)
	require.NoError(t, err)
	require.Equal(t, string(payload1), string(payload2))
	require.Equal(t, rev1, rev2)
	// Turn 1 preserves valid Ab12Cd34E verbatim and hashes call_abc deterministically.
	require.Equal(t, "Ab12Cd34E", gjson.GetBytes(payload1, "messages.1.tool_calls.0.id").String())
	require.Equal(t, "Ab12Cd34E", gjson.GetBytes(payload1, "messages.2.tool_call_id").String())
	require.NotContains(t, rev1, "Ab12Cd34E")
	callAbc1 := gjson.GetBytes(payload1, "messages.1.tool_calls.1.id").String()
	require.Equal(t, mapped, callAbc1, "call_abc maps to the same deterministic ID across calls")
	require.Equal(t, callAbc1, gjson.GetBytes(payload1, "messages.3.tool_call_id").String())
	require.Equal(t, "call_abc", rev1[callAbc1])
	// Turn 2 duplicates receive distinct deterministic 9-char IDs without mutating turn 1.
	dupValid := gjson.GetBytes(payload1, "messages.6.tool_calls.0.id").String()
	dupInvalid := gjson.GetBytes(payload1, "messages.6.tool_calls.1.id").String()
	require.Len(t, dupValid, 9)
	require.Len(t, dupInvalid, 9)
	require.NotEqual(t, "Ab12Cd34E", dupValid)
	require.NotEqual(t, callAbc1, dupInvalid)
	require.NotEqual(t, dupValid, dupInvalid)
	require.Equal(t, dupValid, gjson.GetBytes(payload1, "messages.7.tool_call_id").String())
	require.Equal(t, dupInvalid, gjson.GetBytes(payload1, "messages.8.tool_call_id").String())
	require.Equal(t, "Ab12Cd34E", rev1[dupValid])
	require.Equal(t, "call_abc", rev1[dupInvalid])
	// Confirm normalizer restores remapped IDs from deterministic reverse map.
	normDet := newMistralCCResponseNormalizer(io.NopCloser(strings.NewReader(`{"choices":[{"index":0,"message":{"role":"assistant","tool_calls":[{"id":"`+callAbc1+`","type":"function","function":{"name":"f","arguments":"{}"}}]},"finish_reason":"stop"}]}`)), false, rev1, nil)
	rawDet, err := io.ReadAll(normDet)
	require.NoError(t, err)
	require.Equal(t, "call_abc", gjson.GetBytes(rawDet, "choices.0.message.tool_calls.0.id").String())
}

func TestMistralWalletFallbackAndRateLimits(t *testing.T) {
	body := `{"model":"mistral-small-latest","messages":[{"role":"user","content":"hi"}]}`
	svc, upstream, repo := mistralSvcGateway(func(n int, _ *http.Request) (*http.Response, error) {
		if n == 1 {
			return mistralSvcReply(http.StatusPaymentRequired, `{"message":"Vibe budget exhausted for sk-mistral-secret","code":"2304"}`), nil
		}
		return mistralSvcReply(http.StatusOK, `{"choices":[{"index":0,"message":{"content":"ok"},"finish_reason":"stop"}]}`), nil
	})
	account := mistralSvcAccount(mistralModeVibeHTTP, map[string]any{"allow_api_fallback": true})
	resp, err := svc.sendMistralCCUpstreamRequest(context.Background(), mistralSvcContext(body), account, mistralSvcTarget, []byte(body), false, "sk-mistral-secret", "", nil)
	require.NoError(t, err)
	require.Equal(t, http.StatusOK, resp.StatusCode)
	require.Len(t, upstream.requests, 2)
	require.NotEqual(t, "mistral-client-python/Mistral-Vibe/3.2.0", upstream.requests[1].Header.Get("User-Agent"))
	require.Contains(t, repo.holds, "mistral:vibe")

	// Without the fallback switch the 402 reaches the caller.
	svc, upstream, _ = mistralSvcGateway(func(int, *http.Request) (*http.Response, error) {
		return mistralSvcReply(http.StatusPaymentRequired, `{"code":2304,"message":"exhausted"}`), nil
	})
	resp, err = svc.sendMistralCCUpstreamRequest(context.Background(), mistralSvcContext(body), mistralSvcAccount(mistralModeVibeHTTP, nil), mistralSvcTarget, []byte(body), false, "k", "", nil)
	require.NoError(t, err)
	require.Equal(t, http.StatusPaymentRequired, resp.StatusCode)
	require.Len(t, upstream.requests, 1)

	parsed := parseMistralError(http.StatusPaymentRequired, []byte(`{"error":{"code":"2303","message":"key sk-mistral-secret"}}`), account)
	repo = &mistralSvcRepo{}

	rate := NewRateLimitService(repo, nil, &config.Config{}, nil, nil)
	require.True(t, rate.handleMistralUpstreamError(context.Background(), account, parseMistralError(http.StatusTooManyRequests, []byte(`{"code":3505}`), nil), nil))
	require.True(t, repo.limited.IsZero())
	require.Empty(t, repo.holds)
	require.True(t, rate.handleMistralUpstreamError(context.Background(), account, parseMistralError(http.StatusTooManyRequests, nil, nil), http.Header{"Retry-After": {"30"}}))
	require.WithinDuration(t, time.Now().Add(30*time.Second), repo.limited, 5*time.Second)
	require.True(t, rate.handleMistralUpstreamError(context.Background(), account, parsed, nil))
	require.Contains(t, repo.holds, "mistral:api")
	require.True(t, rate.handleMistralUpstreamError(t.Context(), account, parseMistralError(403, []byte(`{"code":2306}`), account), nil))
	require.Contains(t, repo.holds, "mistral:shared")
	require.NotContains(t, repo.holds, "mistral:vibe")
}

func TestMistralErrorSlotAndRetryAfter(t *testing.T) {
	body := `{"model":"m","messages":[{"role":"user","content":"hello"}]}`
	until := time.Now().UTC().Truncate(time.Second).Add(time.Hour)
	svc, up, repo := mistralSvcGateway(func(int, *http.Request) (*http.Response, error) {
		return mistralSvcReply(402, `{"code":2303}`, "Retry-After", until.Format(http.TimeFormat)), nil
	})
	c := mistralSvcContext(body)
	original := c.Request
	var out *OpenAIForwardResult
	var failure error
	a := mistralSvcAccount(mistralModeVibeHTTP, map[string]any{"allow_api_fallback": true})
	ctx, finish := svc.beginMistralForward(context.Background(), c, a, time.Now(), "m", &out, &failure)
	resp, err := svc.sendMistralCCUpstreamRequest(ctx, c, a, mistralSvcTarget, []byte(body), false, "k", "", nil)
	require.NoError(t, err)
	defer resp.Body.Close()
	require.Len(t, up.requests, 1)
	rate := NewRateLimitService(repo, nil, &config.Config{}, nil, nil)
	require.False(t, rate.HandleUpstreamError(c.Request.Context(), a, 402, resp.Header, []byte(`{"code":2304}`)))
	require.Equal(t, until.Unix(), repo.holds["mistral:api"].Unix())
	require.NotContains(t, repo.holds, "mistral:vibe")
	finish()
	require.Same(t, original, c.Request)
	state := ctx.Value((*mistralRequestState)(nil)).(*mistralRequestState)
	require.True(t, state.claimRetry())
	require.False(t, state.claimRetry())
}

func TestMistralLaneStateAndModelLimits(t *testing.T) {
	now := time.Now()
	future := now.Add(time.Hour).UTC().Format(time.RFC3339)
	exhausted := func(extra map[string]any) map[string]any {
		extra[MistralUsageSnapshotKey] = map[string]any{"vibe": map[string]any{"used_percent": 100.0, "initial_budget": 10.0, "reset_at": future, "payg_enabled": extra["payg"]}}
		delete(extra, "payg")
		return extra
	}
	for name, tc := range map[string]struct {
		account *Account
		mode    string
	}{
		"vibe http":         {mistralSvcAccount(mistralModeVibeHTTP, nil), mistralModeVibeHTTP},
		"vibe acp":          {mistralSvcAccount(mistralModeVibeACP, nil), mistralModeVibeACP},
		"payg":              {mistralSvcAccount(AccountModePayG, nil), AccountModePayG},
		"exhausted":         {mistralSvcAccount(mistralModeVibeHTTP, exhausted(map[string]any{})), ""},
		"exhausted+fallbk":  {mistralSvcAccount(mistralModeVibeHTTP, exhausted(map[string]any{"allow_api_fallback": true})), AccountModePayG},
		"exhausted+payg on": {mistralSvcAccount(mistralModeVibeHTTP, exhausted(map[string]any{"payg": true})), mistralModeVibeHTTP},
	} {
		mode, _, _, _, err := tc.account.mistralLane(now)
		require.NoError(t, err, name)
		require.Equal(t, tc.mode, mode, name)
	}

	held := mistralSvcAccount(AccountModePayG, nil)
	setAccountModelRateLimitSnapshot(held, "mistral:api", now.Add(time.Hour), "test", now)
	mode, _, _, scope, err := held.mistralLane(now)
	require.NoError(t, err)
	require.Equal(t, "", mode)
	require.Equal(t, "mistral:api", scope)
	require.True(t, held.isModelRateLimitedWithContext(context.Background(), "mistral-small-latest"))
	require.Greater(t, held.GetModelRateLimitRemainingTimeWithContext(context.Background(), "mistral-small-latest"), 50*time.Minute)

	// Unknown rate-limit reasons normalize to "other" in scheduler diagnostics.
	diag, ok := held.activeModelRateLimitDiagnostic(context.Background(), "mistral-small-latest")
	require.True(t, ok)
	require.Equal(t, "mistral:api", diag.Scope)
	require.Equal(t, "other", diag.Reason)

	// Known Mistral upstream limits keep their structured reason.
	setAccountModelRateLimitSnapshot(held, "mistral:api", now.Add(time.Hour), mistralUpstreamLimitReason, now)
	diag, ok = held.activeModelRateLimitDiagnostic(context.Background(), "mistral-small-latest")
	require.True(t, ok)
	require.Equal(t, "mistral:api", diag.Scope)
	require.Equal(t, "mistral_upstream_limit", diag.Reason)

	// A longer per-model hold beats the shorter wallet hold.
	setAccountModelRateLimitSnapshot(held, "mistral-small-latest", now.Add(3*time.Hour), upstreamModelNotFoundReason, now)
	diag, ok = held.activeModelRateLimitDiagnostic(context.Background(), "mistral-small-latest")
	require.True(t, ok)
	require.Equal(t, "mistral-small-latest", diag.Scope)
	require.Equal(t, "upstream_404_model_not_found", diag.Reason)

	// Snapshot budget exhaustion reports the budget scope unless fallback keeps the account eligible.
	budgetBlocked := mistralSvcAccount(mistralModeVibeHTTP, exhausted(map[string]any{}))
	diag, ok = budgetBlocked.activeModelRateLimitDiagnostic(context.Background(), "mistral-small-latest")
	require.True(t, ok)
	require.Equal(t, "mistral:budget", diag.Scope)
	require.Equal(t, "mistral_budget_exhausted", diag.Reason)
	budgetFallback := mistralSvcAccount(mistralModeVibeHTTP, exhausted(map[string]any{"allow_api_fallback": true}))
	_, ok = budgetFallback.activeModelRateLimitDiagnostic(context.Background(), "mistral-small-latest")
	require.False(t, ok)

	// PayG reports API budget exhaustion even if a stale Vibe hold shares reset_at.
	paygExhausted := mistralSvcAccount(AccountModePayG, map[string]any{
		MistralUsageSnapshotKey: map[string]any{"api": map[string]any{"used_percent": 100.0, "initial_budget": 10.0, "reset_at": future}},
	})
	setAccountModelRateLimitSnapshot(paygExhausted, "mistral:vibe", now.Add(time.Hour), mistralUpstreamLimitReason, now)
	diag, ok = paygExhausted.activeModelRateLimitDiagnostic(context.Background(), "mistral-small-latest")
	require.True(t, ok)
	require.Equal(t, mistralBudgetScopeKey, diag.Scope)
	require.Equal(t, mistralBudgetExhaustedReason, diag.Reason)

	for _, bad := range []*Account{
		mistralSvcAccount("zen", nil),
		mistralSvcAccount(mistralModeVibeHTTP, map[string]any{"allow_api_fallback": "yes"}),
		{Platform: PlatformMistral, Type: AccountTypeOAuth},
	} {
		_, _, _, _, err := bad.mistralLane(now)
		require.Error(t, err)
	}
	other := &Account{Platform: PlatformOpenAI, Type: AccountTypeAPIKey}
	require.NoError(t, validateMistralPolicyUpdate(other, map[string]any{"account_mode": "zen"}, nil), "other platforms are not validated")
	require.Error(t, validateMistralPolicyUpdate(mistralSvcAccount(mistralModeVibeHTTP, nil), map[string]any{"account_mode": "zen"}, nil))
	require.NoError(t, validateMistralPolicyUpdate(mistralSvcAccount(mistralModeVibeHTTP, nil), nil, map[string]any{"allow_api_fallback": true}))
}

func TestMistralCatalogPricingAndMetadata(t *testing.T) {
	for _, official := range []string{
		"devstral-small-2512", "ft:mistral-small-latest:abc",
		"mistral-large-3", "mistral-large-3-latest", "mistral-large-3-2512", "ft:mistral-large-3:org:id",
	} {
		require.True(t, isMistralModel(official), official)
	}
	for _, nonMistral := range []string{
		"deepseek-v4-1-flash-1017", "gpt-5",
		"mistral-large-3:675b", "mistral-large-3:675b-cloud",
		"devstral:24b", "codestral:22b", "mixtral:8x7b",
		"mistral-nemo:12b", "mistral-small3.2:24b", "ministral-3:8b",
		"ollama/mistral-large-3:675b",
	} {
		require.False(t, isMistralModel(nonMistral), nonMistral)
		if nonMistral != "deepseek-v4-1-flash-1017" && nonMistral != "gpt-5" {
			platform, ok := DetectModelPlatform(nonMistral)
			require.False(t, ok, nonMistral)
			require.Empty(t, platform, nonMistral)
		}
	}
	require.Equal(t, PlatformMistral, mustDetectPlatform(t, "codestral-latest"))

	static := &BillingService{}
	price := static.mistralFallbackPricing("devstral-small-2512")
	require.NotNil(t, price)
	require.InDelta(t, 0.1e-6, price.InputPricePerToken, 1e-12)
	require.InDelta(t, 0.01e-6, price.CacheReadPricePerToken, 1e-12)
	require.Nil(t, static.mistralFallbackPricing("gpt-5"))
	require.Nil(t, static.mistralFallbackPricing("deepseek-v4-1-flash-1017"))

	// Offline billing separates Ollama Cloud colon-tagged models from official Mistral models.
	billing := NewBillingService(&config.Config{}, nil)
	for _, ollamaModel := range []string{"mistral-large-3:675b", "mistral-large-3:675b-cloud"} {
		for _, got := range []*ModelPricing{billing.getFallbackPricing(ollamaModel)} {
			require.NotNil(t, got, ollamaModel)
			require.InDelta(t, 0.50e-6, got.InputPricePerToken, 1e-12, ollamaModel)
			require.InDelta(t, 1.50e-6, got.OutputPricePerToken, 1e-12, ollamaModel)
			require.InDelta(t, 0.50e-6, got.CacheReadPricePerToken, 1e-12, ollamaModel)
		}
		got, err := billing.GetModelPricing(ollamaModel)
		require.NoError(t, err, ollamaModel)
		require.InDelta(t, 0.50e-6, got.InputPricePerToken, 1e-12, ollamaModel)
		require.InDelta(t, 1.50e-6, got.OutputPricePerToken, 1e-12, ollamaModel)
		require.InDelta(t, 0.50e-6, got.CacheReadPricePerToken, 1e-12, ollamaModel)
	}
	for _, mistralModel := range []string{"mistral-large-3", "mistral-large-3-latest", "ft:mistral-large-3:org:id", "mistral-large-latest"} {
		got, err := billing.GetModelPricing(mistralModel)
		require.NoError(t, err, mistralModel)
		require.InDelta(t, 0.70e-6, got.InputPricePerToken, 1e-12, mistralModel)
		require.InDelta(t, 2.10e-6, got.OutputPricePerToken, 1e-12, mistralModel)
		require.InDelta(t, 0.07e-6, got.CacheReadPricePerToken, 1e-12, mistralModel)
	}
	for _, unpriced := range []string{"devstral:24b", "codestral:22b", "mixtral:8x7b", "mistral-nemo:12b"} {
		_, err := billing.GetModelPricing(unpriced)
		require.ErrorIs(t, err, ErrModelPricingUnavailable, unpriced)
	}
	require.False(t, billing.HasIdentifiedTokenPricing("mistral-small-latest"))

	// Live LiteLLM pricing uses "mistral/<model>" for identified checks without breaking Ollama Cloud tags.
	live := NewBillingService(&config.Config{}, &PricingService{cfg: &config.Config{}, pricingData: map[string]*LiteLLMModelPricing{
		"mistral/mistral-large-3":      {InputCostPerToken: 2e-6, OutputCostPerToken: 6e-6, CacheReadInputTokenCost: 2e-7},
		"mistral/mistral-small-latest": {InputCostPerToken: 1e-6, OutputCostPerToken: 2e-6, CacheReadInputTokenCost: 1e-7},
		"mistral/mistral-zero-exp":     {InputCostPerToken: 0, OutputCostPerToken: 0},
	}})
	price = live.mistralFallbackPricing("mistral/mistral-small-latest")
	require.NotNil(t, price)
	require.InDelta(t, 2e-6, price.OutputPricePerToken, 1e-12)
	liveLarge3, err := live.GetModelPricing("mistral-large-3")
	require.NoError(t, err)
	require.InDelta(t, 2e-6, liveLarge3.InputPricePerToken, 1e-12)
	require.InDelta(t, 6e-6, liveLarge3.OutputPricePerToken, 1e-12)
	liveOllamaCloud, err := live.GetModelPricing("mistral-large-3:675b-cloud")
	require.NoError(t, err)
	require.InDelta(t, 0.50e-6, liveOllamaCloud.InputPricePerToken, 1e-12)
	require.InDelta(t, 1.50e-6, liveOllamaCloud.OutputPricePerToken, 1e-12)
	require.True(t, live.HasIdentifiedTokenPricing("mistral-small-latest"))
	require.True(t, live.HasIdentifiedPositiveTokenPricing("mistral-small-latest"))
	require.True(t, live.HasIdentifiedTokenPricing("mistral-zero-exp"))
	require.False(t, live.HasIdentifiedPositiveTokenPricing("mistral-zero-exp"))
	require.False(t, live.HasIdentifiedTokenPricing("mistral-made-up-v99"))
	require.False(t, live.HasIdentifiedPositiveTokenPricing("mistral-made-up-v99"))
	require.False(t, live.HasIdentifiedTokenPricing("devstral:24b"))
	require.False(t, live.HasIdentifiedPositiveTokenPricing("devstral:24b"))
	require.True(t, live.HasIdentifiedTokenPricing("mistral-large-3:675b"))
	require.True(t, live.HasIdentifiedPositiveTokenPricing("mistral-large-3:675b"))

	reasoning, noReasoning := true, false
	meta := UpstreamModelMetadata{Reasoning: &reasoning, SupportedReasoningLevels: []string{"low", "high"}, InputModalities: []string{"text"}, ContextWindow: 32000}
	for _, tc := range []struct {
		meta   UpstreamModelMetadata
		known  bool
		effort string
		want   string
		keep   bool
	}{
		{UpstreamModelMetadata{}, false, "xhigh", "xhigh", true},
		{meta, true, "high", "high", true},
		{meta, true, "medium", "low", true},
		{meta, true, "max", "high", true},
		{UpstreamModelMetadata{Reasoning: &noReasoning}, true, "high", "", false},
	} {
		got, keep := mistralCoerceEffort(tc.meta, tc.known, tc.effort)
		require.Equal(t, tc.want, got, tc.effort)
		require.Equal(t, tc.keep, keep, tc.effort)
	}
	require.Equal(t, acpModelCard{maxContextLength: 32000, supportsImages: false, reasoning: true}, mistralModelCard(meta))
	require.Equal(t, acpModelCard{maxContextLength: 262144, supportsImages: true, reasoning: true}, mistralModelCard(UpstreamModelMetadata{}))
	require.Contains(t, DefaultMistralModelIDs(), "mistral-large-latest")
	require.NotContains(t, DefaultMistralModelIDs(), "deepseek-v4-1-flash-1017")
}

func mustDetectPlatform(t *testing.T, model string) string {
	t.Helper()
	platform, ok := DetectModelPlatform(model)
	require.True(t, ok, model)
	return platform
}

func TestMistralGatewayACPAndResponsesBridge(t *testing.T) {
	svc, _ := newACPGateway(t, func(*http.Request) (*http.Response, error) {
		return mistralTSSE(http.StatusOK, mistralTStream), nil
	})
	account := mistralSvcAccount("vibe_acp", nil)

	// Multi-attempt ACP turns report the last measured 2xx attempt to client SSE while billing keeps the sum.
	var twoAttemptMu sync.Mutex
	twoAttemptCount := 0
	twoSvc, _ := newACPGateway(t, func(*http.Request) (*http.Response, error) {
		twoAttemptMu.Lock()
		twoAttemptCount++
		n := twoAttemptCount
		twoAttemptMu.Unlock()
		if n == 1 {
			return mistralTSSE(http.StatusOK,
				"data: {\"id\":\"cmpl-a\",\"model\":\"mistral-small-2603\",\"choices\":[{\"delta\":{\"content\":\"A\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":160,\"completion_tokens\":10,\"prompt_tokens_details\":{\"cached_tokens\":0}}}\n\n"+
					"data: [DONE]\n\n"), nil
		}
		return mistralTSSE(http.StatusOK,
			"data: {\"id\":\"cmpl-b\",\"model\":\"mistral-small-2603\",\"choices\":[{\"delta\":{\"content\":\"B\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":162,\"completion_tokens\":12,\"prompt_tokens_details\":{\"cached_tokens\":160}}}\n\n"+
				"data: [DONE]\n\n"), nil
	})
	twoBody := `{"model":"mistral-small-latest","stream":true,"messages":[{"role":"user","content":"two-attempts"}]}`
	twoCtxGin := mistralSvcContext(twoBody)
	var twoResult *OpenAIForwardResult
	var twoErr error
	twoCtx, twoFinish := twoSvc.beginMistralForward(context.Background(), twoCtxGin, account, time.Now(), "mistral-small-latest", &twoResult, &twoErr)
	twoResp, err := twoSvc.sendMistralCCUpstreamRequest(twoCtx, twoCtxGin, account, mistralSvcTarget, []byte(twoBody), true, "sk-mistral-secret", "", nil)
	require.NoError(t, err)
	twoRaw, err := io.ReadAll(twoResp.Body)
	require.NoError(t, err)
	require.NoError(t, twoResp.Body.Close())
	var usageChunk string
	for _, line := range strings.Split(string(twoRaw), "\n") {
		if payload, ok := strings.CutPrefix(line, "data: "); ok && payload != "[DONE]" && gjson.Get(payload, "usage").Exists() {
			usageChunk = payload
		}
	}
	require.NotEmpty(t, usageChunk)
	require.Equal(t, int64(162), gjson.Get(usageChunk, "usage.prompt_tokens").Int())
	require.Equal(t, int64(12), gjson.Get(usageChunk, "usage.completion_tokens").Int())
	require.Equal(t, int64(174), gjson.Get(usageChunk, "usage.total_tokens").Int())
	require.Equal(t, int64(160), gjson.Get(usageChunk, "usage.prompt_tokens_details.cached_tokens").Int())
	twoResult = &OpenAIForwardResult{}
	twoFinish()
	require.Equal(t, OpenAIUsage{InputTokens: 322, OutputTokens: 22, CacheReadInputTokens: 160}, twoResult.Usage)

	// The WebSocket HTTP bridge must keep the emitted response ID on vibe_acp turns.
	wsPayload := []byte(`{"type":"response.create","model":"mistral-small-latest","input":[{"role":"user","content":"hello"}]}`)
	var emittedResponseID string
	wsResult, err := svc.proxyOpenAIWSHTTPBridgeTurn(context.Background(), mistralSvcContext(""), account, "sk-mistral-secret", wsPayload, len(wsPayload), "mistral-small-latest", "", "", "", "", 1, nil, func(frame []byte) error {
		if id := gjson.GetBytes(frame, "response.id").String(); id != "" && emittedResponseID == "" {
			emittedResponseID = id
		}
		return nil
	})
	require.NoError(t, err)
	require.NotNil(t, wsResult)
	require.True(t, wsResult.OpenAIWSMode)
	require.Equal(t, "response.completed", wsResult.UpstreamTerminalEvent)
	require.NotEmpty(t, emittedResponseID)
	require.NotEqual(t, "req-1", emittedResponseID)
	require.Equal(t, emittedResponseID, wsResult.RequestID)
	require.Equal(t, OpenAIUsage{InputTokens: 7, OutputTokens: 3, CacheReadInputTokens: 2}, wsResult.Usage)

	// A turn-1 bridge error from doMistralWSBridgeRequest returns directly without failover wrapping.
	_, err = svc.proxyOpenAIWSHTTPBridgeTurn(context.Background(), mistralSvcContext(""), mistralSvcAccount("zen", nil), "sk-mistral-secret", wsPayload, len(wsPayload), "mistral-small-latest", "", "", "", "", 1, nil, func([]byte) error { return nil })
	require.Error(t, err)
	require.False(t, errors.As(err, new(*UpstreamFailoverError)))

	// Empty WebSocket RequestID and nil measured results still fall back to the upstream request ID.
	wsEmpty := &OpenAIForwardResult{OpenAIWSMode: true}
	var wsEmptyErr error
	svc.finalizeMistralForward(&mistralRequestState{usedACP: true, started: time.Now(), turn: acpTurnResult{requestID: "req-1"}}, mistralSvcContext(""), account, &wsEmpty, &wsEmptyErr)
	require.Equal(t, "req-1", wsEmpty.RequestID)
	var measuredNil *OpenAIForwardResult
	var measuredErr error
	svc.finalizeMistralForward(&mistralRequestState{usedACP: true, started: time.Now(), model: "mistral-small-latest", turn: acpTurnResult{requestID: "req-1", usageKnown: true, usage: OpenAIUsage{InputTokens: 1}}}, mistralSvcContext(""), account, &measuredNil, &measuredErr)
	require.NotNil(t, measuredNil)
	require.Equal(t, "req-1", measuredNil.RequestID)

	invalid, err := svc.sendMistralCCUpstreamRequest(context.Background(), mistralSvcContext(""), account, mistralSvcTarget, []byte(`{"model":"m","messages":[],"tool_choice":{"type":"function","function":{"name":"missing"}}}`), false, "k", "", nil)
	require.NoError(t, err)
	require.Equal(t, http.StatusBadRequest, invalid.StatusCode)

	require.Equal(t, "length", mistralACPFinishReason(acpTurnResult{stopReason: "max_tokens"}))
	require.Equal(t, "content_filter", mistralACPFinishReason(acpTurnResult{attempts: []acpAttempt{{statusCode: 200, finishReason: "content_filter"}}}))
	require.Equal(t, "tool_calls", mistralACPFinishReason(acpTurnResult{toolCalls: []acpToolCall{}}))
	_, _, _, err = acpSend(t.Context(), svc, mistralSvcTarget, acpChat("secret", false))
	require.Error(t, err)
	require.NotContains(t, err.Error(), "sk-mistral-secret")

	stream := "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n" +
		"data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
	bridge, _, _ := mistralSvcGateway(func(n int, _ *http.Request) (*http.Response, error) {
		if n == 1 {
			return mistralSvcReply(http.StatusOK, stream+"data: [DONE]\n\n", "Content-Type", "text/event-stream"), nil
		}
		return mistralSvcReply(http.StatusOK, stream, "Content-Type", "text/event-stream"), nil
	})
	httpAccount := mistralSvcAccount(mistralModeVibeHTTP, nil)
	request := []byte(`{"model":"mistral-small-latest","stream":true,"input":[{"role":"user","content":"hi"}]}`)
	require.Error(t, validateMistralResponsesHistory([]byte(`{"previous_response_id":"resp_1"}`)))
	require.NoError(t, validateMistralResponsesHistory(request))
	resp, err := bridge.doMistralWSBridgeRequest(context.Background(), mistralSvcContext(""), httpAccount, request, "mistral-small-latest", "k")
	require.NoError(t, err)
	raw, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.Contains(t, string(raw), "response.completed")
	resp, err = bridge.doMistralWSBridgeRequest(context.Background(), mistralSvcContext(""), httpAccount, request, "mistral-small-latest", "k")
	require.NoError(t, err)
	raw, err = io.ReadAll(resp.Body)
	require.Error(t, err)
	require.NotErrorIs(t, err, io.EOF)
	require.NotErrorIs(t, err, context.Canceled)
	require.NotContains(t, string(raw), "response.completed", "a cut stream must not look complete")
}

func TestMistralQuotaProbeAndAdminHooks(t *testing.T) {
	repo := &mistralSvcRepo{}
	budget := `{"vibe_budget":{"usage_percentage":40,"initial_budget":15,"reset_at":"2027-01-01T00:00:00Z"},"api_budget":{"usage_percentage":100,"initial_budget":0}}`
	status := http.StatusOK
	upstream := &mistralSvcUpstream{respond: func(_ int, r *http.Request) (*http.Response, error) {
		if strings.HasSuffix(r.URL.Path, "/budget") {
			return mistralSvcReply(status, budget), nil
		}
		return mistralSvcReply(status, `{"payg_enabled":false,"vibe_payg_enabled":false}`), nil
	}}
	quota := &CNProviderQuotaService{accountRepo: repo, httpUpstream: upstream, cfg: &config.Config{}}
	account := mistralSvcAccount(mistralModeVibeHTTP, nil)
	const key = "2710084419fe109cb2fe9183b5c662ba7e15c97e1e2684c16a362e9a6d2767e1"
	probe := func(t *testing.T, connectionKey string) *CNProviderQuotaProbeResult {
		t.Helper()
		result, err := quota.queryMistralQuota(context.Background(), account, "", "https://api.mistral.ai/v1/billing/budget", "https://api.mistral.ai/v1/billing/subscription", connectionKey)
		require.NoError(t, err)
		return result
	}
	setAccountModelRateLimitSnapshot(account, "mistral:vibe", time.Now().Add(time.Hour), "test", time.Now())
	setAccountModelRateLimitSnapshot(account, "gpt-5", time.Now().Add(time.Hour), "other", time.Now())
	result, err := quota.QueryUsageForAccount(t.Context(), account)
	require.NoError(t, err)
	require.True(t, result.Success)
	require.True(t, result.Persisted)
	require.Equal(t, []CNQuotaTier{{Window: "vibe", UsedPercent: 40, ResetAt: "2027-01-01T00:00:00Z"}}, result.Tiers)
	require.Equal(t, key, repo.snapshot.ConnectionKey)
	require.Equal(t, []string{"vibe"}, repo.snapshot.RecoveredWallets)
	require.Equal(t, false, repo.snapshot.Updates["api"]["payg_enabled"])
	require.Equal(t, 40.0, account.Extra[MistralUsageSnapshotKey].(map[string]any)["vibe"].(map[string]any)["used_percent"])
	holds, _ := account.Extra[modelRateLimitsKey].(map[string]any)
	require.NotContains(t, holds, "mistral:vibe", "a recovered wallet drops its local hold")
	require.Contains(t, holds, "gpt-5")
	require.NotContains(t, account.Extra, "mistral_vibe_used_percent")
	require.Equal(t, 0.0, repo.snapshot.Updates["api"]["initial_budget"])

	t.Run("invalid API usage keeps the valid Vibe budget", func(t *testing.T) {
		budget = `{"vibe_budget":{"usage_percentage":5,"initial_budget":10},"api_budget":{"usage_percentage":-1,"initial_budget":10}}`
		result := probe(t, key)
		require.True(t, result.Persisted)
		require.Equal(t, []CNQuotaTier{{Window: "vibe", UsedPercent: 5}}, result.Tiers)
		require.Equal(t, map[string]any{"payg_enabled": false}, repo.snapshot.Updates["api"])
	})
	t.Run("missing API wallet keeps subscription PayG", func(t *testing.T) {
		budget = `{"vibe_budget":{"usage_percentage":6,"initial_budget":10}}`
		require.True(t, probe(t, key).Persisted)
		require.Equal(t, map[string]any{"used_percent": nil, "initial_budget": nil, "reset_at": nil, "payg_enabled": false}, repo.snapshot.Updates["api"])
	})
	t.Run("stale write leaves local quota and holds unchanged", func(t *testing.T) {
		budget = `{"vibe_budget":{"usage_percentage":7,"initial_budget":10}}`
		setAccountModelRateLimitSnapshot(account, "mistral:vibe", time.Now().Add(time.Hour), "test", time.Now())
		before, err := json.Marshal(account.Extra)
		require.NoError(t, err)
		result := probe(t, "stale")
		require.True(t, result.Success)
		require.False(t, result.Persisted)
		after, err := json.Marshal(account.Extra)
		require.NoError(t, err)
		require.Equal(t, before, after)
	})

	observed := repo.snapshot.ObservedAt
	budget = `{"vibe_budget":{"usage_percentage":5,"initial_budget":10},"api_budget":false}`
	result = probe(t, key)
	require.False(t, result.Success)
	require.Equal(t, observed, repo.snapshot.ObservedAt)

	status = http.StatusUnauthorized
	result = probe(t, key)
	require.False(t, result.CredentialValid)
	require.False(t, result.Success)

	for _, base := range []string{"http://api.mistral.ai/v1", "https://api.mistral.ai.evil.example/v1", "https://user:pw@api.mistral.ai/v1", "https://api.mistral.ai:8443/v1"} {
		custom := mistralSvcAccount(mistralModeVibeHTTP, nil)
		custom.Credentials["base_url"] = base
		_, _, err := mistralValidatedBillingTargets(&config.Config{}, custom)
		require.Error(t, err, base)
	}

	extra := map[string]any{MistralUsageSnapshotKey: map[string]any{"vibe": map[string]any{"used_percent": 1.0}}, "note": "kept", modelRateLimitsKey: map[string]any{"mistral:api": map[string]any{}, "gpt-5": map[string]any{}}}
	delete(extra, MistralUsageSnapshotKey)
	StripMistralModelRateLimits(extra)
	require.Equal(t, map[string]any{"note": "kept", modelRateLimitsKey: map[string]any{"gpt-5": map[string]any{}}}, extra)
	before := mistralSvcAccount(mistralModeVibeHTTP, nil)
	after := mistralSvcAccount(mistralModeVibeHTTP, nil)
	after.Name = "renamed"
	require.True(t, mistralAccountIdentitySame(before, after))
	after.Credentials["api_key"] = "rotated"
	require.False(t, mistralAccountIdentitySame(before, after))

	admin := &adminServiceImpl{accountRepo: repo}
	require.NoError(t, admin.resetMistralQuota(context.Background(), 41))
	require.Equal(t, 1, repo.resets)
	require.Equal(t, 1, repo.quotaWipe)
}

func TestMistralOfficialEligibilityAndSubscription403(t *testing.T) {
	for _, mode := range []string{"", mistralModeVibeHTTP, mistralModeVibeACP, AccountModePayG} {
		acc := mistralSvcAccount(mode, nil)
		require.True(t, mistralOfficialAccountEligible(acc), mode)
		_, _, err := mistralValidatedBillingTargets(&config.Config{}, acc)
		require.NoError(t, err, mode)
	}
	port443 := mistralSvcAccount(mistralModeVibeHTTP, nil)
	port443.Credentials["base_url"] = "https://api.mistral.ai:443/v1"
	require.True(t, mistralOfficialAccountEligible(port443))

	for name, acc := range map[string]*Account{
		"nil":              nil,
		"wrong platform":   {Platform: PlatformOpenAI, Type: AccountTypeAPIKey, Credentials: map[string]any{"api_key": "k"}},
		"oauth":            {Platform: PlatformMistral, Type: AccountTypeOAuth, Credentials: map[string]any{"api_key": "k"}},
		"blank key":        {Platform: PlatformMistral, Type: AccountTypeAPIKey, Credentials: map[string]any{"api_key": "   "}},
		"invalid mode":     mistralSvcAccount("bogus", nil),
		"invalid fallback": mistralSvcAccount(mistralModeVibeHTTP, map[string]any{"allow_api_fallback": "yes"}),
		"relay host": func() *Account {
			a := mistralSvcAccount(mistralModeVibeHTTP, nil)
			a.Credentials["base_url"] = "https://relay.example.com/v1"
			return a
		}(),
	} {
		require.False(t, mistralOfficialAccountEligible(acc), name)
		_, _, err := mistralValidatedBillingTargets(&config.Config{}, acc)
		require.Error(t, err, name)
	}

	restrictedCfg := &config.Config{}
	restrictedCfg.Security.URLAllowlist.Enabled = true
	restrictedCfg.Security.URLAllowlist.UpstreamHosts = []string{"api.openai.com"}
	official := mistralSvcAccount(mistralModeVibeHTTP, nil)
	require.True(t, mistralOfficialAccountEligible(official), "pure account eligibility stays independent of outbound allowlist config")
	_, _, allowErr := mistralValidatedBillingTargets(restrictedCfg, official)
	require.Error(t, allowErr)
	require.Equal(t, "CN_QUOTA_URL_REJECTED", infraerrors.Reason(allowErr))

	// Subscription 403 must never be masked as Success=true even when /budget returns 200.
	repo := &mistralSvcRepo{accounts: map[int64]*Account{official.ID: official}}
	subStatus := http.StatusForbidden
	budgetStatus := http.StatusOK
	upstream := &mistralSvcUpstream{respond: func(_ int, r *http.Request) (*http.Response, error) {
		if strings.HasSuffix(r.URL.Path, "/budget") {
			return mistralSvcReply(budgetStatus, `{"vibe_budget":{"usage_percentage":15,"initial_budget":20}}`), nil
		}
		return mistralSvcReply(subStatus, `{"message":"forbidden"}`), nil
	}}
	quota := NewCNProviderQuotaService(repo, nil, upstream, &config.Config{})
	res, err := quota.QueryUsageForAccount(context.Background(), official)
	require.NoError(t, err)
	require.False(t, res.Success)
	require.False(t, res.CredentialValid)
	require.False(t, res.Persisted)
	require.Equal(t, http.StatusForbidden, res.StatusCode)
	require.Len(t, upstream.requests, 2)
	require.Zero(t, repo.persistedWrites)

	subStatus = http.StatusUnauthorized
	res, err = quota.QueryUsageForAccount(context.Background(), official)
	require.NoError(t, err)
	require.False(t, res.Success)
	require.False(t, res.CredentialValid)
	require.Equal(t, http.StatusUnauthorized, res.StatusCode)
	require.Len(t, upstream.requests, 4)
	require.Zero(t, repo.persistedWrites)
}

func TestMistralBackgroundBalanceCheckWorker(t *testing.T) {
	vibeHTTP := mistralSvcAccount(mistralModeVibeHTTP, nil)
	vibeHTTP.ID = 101
	vibeHTTP.Schedulable = false // Paused accounts must still be refreshed for recovery.
	pausedUntil := time.Now().Add(time.Hour)
	vibeHTTP.TempUnschedulableUntil = &pausedUntil

	vibeACP := mistralSvcAccount(mistralModeVibeACP, nil)
	vibeACP.ID = 102

	payg := mistralSvcAccount(AccountModePayG, nil)
	payg.ID = 103

	relay := mistralSvcAccount(mistralModeVibeHTTP, nil)
	relay.ID = 104
	relay.Credentials["base_url"] = "https://relay.example.com/v1"

	repo := &mistralSvcRepo{
		accounts: map[int64]*Account{
			101: vibeHTTP,
			102: vibeACP,
			103: payg,
			104: relay,
		},
		listByPlatform: map[string][]Account{
			PlatformMistral: {*vibeHTTP, *vibeACP, *payg, *relay},
		},
	}

	var (
		statusByID = map[int64][2]int{
			101: {http.StatusOK, http.StatusOK},
			102: {http.StatusOK, http.StatusOK},
			103: {http.StatusOK, http.StatusOK},
		}
		mu          sync.Mutex
		probedCount = map[int64]int{}
	)
	upstream := &mistralSvcUpstream{respond: func(_ int, r *http.Request) (*http.Response, error) {
		id, ok := map[string]int64{
			"Bearer key-101": 101, "Bearer key-102": 102, "Bearer key-103": 103,
			"Bearer key-relay-secret": 104, "Bearer key-101-rotated": 101,
		}[r.Header.Get("Authorization")]
		if !ok {
			t.Error("Unexpected probe authorization")
			return nil, errors.New("unexpected account")
		}
		mu.Lock()
		defer mu.Unlock()
		codes := statusByID[id]
		if strings.HasSuffix(r.URL.Path, "/budget") {
			probedCount[id]++
			return mistralSvcReply(codes[0], `{"vibe_budget":{"usage_percentage":20,"initial_budget":20},"api_budget":{"usage_percentage":10,"initial_budget":50}}`), nil
		}
		return mistralSvcReply(codes[1], `{"payg_enabled":true,"vibe_payg_enabled":false}`), nil
	}}
	vibeHTTP.Credentials["api_key"] = "key-101"
	vibeACP.Credentials["api_key"] = "key-102"
	payg.Credentials["api_key"] = "key-103"
	relay.Credentials["api_key"] = "key-relay-secret"
	repo.listByPlatform[PlatformMistral] = []Account{*vibeHTTP, *vibeACP, *payg, *relay}

	cfg := &config.Config{}
	cfg.Gateway.CNProviders.BalanceCheckEnabled = true
	quotaSvc := NewCNProviderQuotaService(repo, nil, upstream, cfg)
	worker := NewCNProviderBalanceCheckService(repo, &CNProviderBalanceService{}, quotaSvc, cfg, 0)
	// Nonpositive interval Start() is a safe no-op.
	worker.Start()
	worker.Stop()

	targets := worker.collectAccountProbeTargets()
	require.Len(t, targets, 3, "all 3 official modes incl. paused are collected; relay is skipped silently")
	worker.runOnce()
	require.Equal(t, 3, repo.persistedWrites)
	require.Equal(t, map[int64]int{101: 1, 102: 1, 103: 1}, probedCount)
	require.Equal(t, 0, probedCount[104], "relay account must never be probed")

	// A stale snapshot must not change the saved data.
	repo.onUpdateSnapshot = func(_ *Account, _ MistralQuotaSnapshot) (map[string]any, error) {
		return nil, ErrMistralQuotaSnapshotStale
	}
	worker.runOnce()
	require.Equal(t, 3, repo.persistedWrites)
	repo.onUpdateSnapshot = nil

	// Either billing endpoint can trigger the backoff.
	mu.Lock()
	statusByID[101] = [2]int{http.StatusOK, http.StatusForbidden}
	statusByID[102] = [2]int{http.StatusUnauthorized, http.StatusOK}
	statusByID[103] = [2]int{http.StatusOK, http.StatusTooManyRequests}
	mu.Unlock()
	worker.runOnce()
	require.Equal(t, 4, repo.persistedWrites)
	require.Equal(t, map[int64]int{101: 3, 102: 3, 103: 3}, probedCount)
	worker.runOnce()
	require.Equal(t, map[int64]int{101: 3, 102: 3, 103: 3}, probedCount)

	// Next collection skips all 3 backed-off accounts, while manual QueryUsage bypasses worker backoff.
	require.Empty(t, worker.collectAccountProbeTargets())
	beforeManual := probedCount[101]
	_, err := quotaSvc.QueryUsage(context.Background(), 101)
	require.NoError(t, err)
	require.Equal(t, beforeManual+1, probedCount[101], "manual probe bypasses background backoff")

	// A new key or a return to the active list permits another probe.
	vibeHTTP.Credentials["api_key"] = "key-101-rotated"
	mu.Lock()
	statusByID[101] = [2]int{http.StatusOK, http.StatusOK}
	mu.Unlock()
	repo.listByPlatform[PlatformMistral] = []Account{*vibeHTTP, *vibeACP}
	require.Len(t, worker.collectAccountProbeTargets(), 1)
	worker.runOnce()
	require.Equal(t, beforeManual+2, probedCount[101])
	require.Equal(t, 3, probedCount[102])
	repo.listByPlatform[PlatformMistral] = []Account{*vibeACP, *payg}
	worker.runOnce()
	require.Equal(t, 4, probedCount[103])
	require.Equal(t, 3, probedCount[102])

	// Outbound allowlist block skips official Mistral accounts silently without probing.
	allowCfg := &config.Config{}
	allowCfg.Gateway.CNProviders.BalanceCheckEnabled = true
	allowCfg.Security.URLAllowlist.Enabled = true
	allowCfg.Security.URLAllowlist.UpstreamHosts = []string{"api.openai.com"}
	blockedWorker := NewCNProviderBalanceCheckService(repo, &CNProviderBalanceService{}, NewCNProviderQuotaService(repo, nil, upstream, allowCfg), allowCfg, time.Minute)
	require.Empty(t, blockedWorker.collectAccountProbeTargets())

	// Verify 4-worker concurrency bound during runOnce using a deterministic barrier.
	manyAccounts := make([]Account, 6)
	manyMap := make(map[int64]*Account, 6)
	for i := 0; i < 6; i++ {
		acc := mistralSvcAccount(mistralModeVibeHTTP, nil)
		acc.ID = int64(200 + i)
		manyAccounts[i] = *acc
		manyMap[acc.ID] = acc
	}
	concRepo := &mistralSvcRepo{accounts: manyMap, listByPlatform: map[string][]Account{PlatformMistral: manyAccounts}}
	var (
		inFlight int
		maxSeen  int
		fourFull = make(chan struct{})
		release  = make(chan struct{})
		onceFull sync.Once
	)
	concQuota := &CNProviderQuotaService{
		accountRepo: concRepo,
		cfg:         cfg,
		httpUpstream: &mistralSvcUpstream{respond: func(_ int, r *http.Request) (*http.Response, error) {
			if strings.HasSuffix(r.URL.Path, "/budget") {
				mu.Lock()
				inFlight++
				if inFlight > maxSeen {
					maxSeen = inFlight
				}
				if inFlight == 4 {
					onceFull.Do(func() { close(fourFull) })
				}
				mu.Unlock()
				select {
				case <-release:
				case <-time.After(5 * time.Second):
					t.Error("The worker barrier timed out")
				}
				mu.Lock()
				inFlight--
				mu.Unlock()
			}
			return mistralSvcReply(http.StatusOK, `{"vibe_budget":{"usage_percentage":10,"initial_budget":10}}`), nil
		}},
	}
	concWorker := NewCNProviderBalanceCheckService(concRepo, &CNProviderBalanceService{}, concQuota, cfg, time.Minute)
	unblock := sync.OnceFunc(func() { close(release) })
	t.Cleanup(unblock)
	doneRun := make(chan struct{})
	go func() {
		defer close(doneRun)
		concWorker.runOnce()
	}()
	select {
	case <-fourFull:
	case <-time.After(5 * time.Second):
		t.Fatal("The worker pool did not fill")
	}
	unblock()
	select {
	case <-doneRun:
	case <-time.After(5 * time.Second):
		t.Fatal("The workers did not finish")
	}
	require.Equal(t, 4, maxSeen)
}

func TestMistralChannelMonitorValidationAndQuotaFetcher(t *testing.T) {
	require.NoError(t, channelmonitor.ProviderValidator(channelmonitor.ProviderMistral))
	require.NoError(t, channelmonitorrequesttemplate.ProviderValidator(channelmonitorrequesttemplate.ProviderMistral))

	// Service provider/mode matrix: quota-only in V1.
	require.NoError(t, validateProvider(MonitorProviderMistral))
	require.False(t, providerSupportsProbe(MonitorProviderMistral))
	require.NoError(t, validateCheckMode(MonitorProviderMistral, MonitorCheckModeQuota))
	require.ErrorIs(t, validateCheckMode(MonitorProviderMistral, MonitorCheckModeProbe), ErrChannelMonitorInvalidCheckMode)
	require.ErrorIs(t, validateCheckMode(MonitorProviderMistral, MonitorCheckModeQuotaProbe), ErrChannelMonitorInvalidCheckMode)
	require.Equal(t, MonitorDefaultQuotaModel, normalizeMonitorPrimaryModel(MonitorProviderMistral, MonitorCheckModeQuota, ""))

	official := mistralSvcAccount(mistralModeVibeHTTP, nil)
	relay := mistralSvcAccount(mistralModeVibeHTTP, nil)
	relay.Credentials["base_url"] = "https://relay.example.com/v1"
	require.NoError(t, monitorAccountQuotaCapability(official))
	require.ErrorIs(t, monitorAccountQuotaCapability(relay), ErrChannelMonitorAccountNotSupportable)

	repo := &mistralSvcRepo{accounts: map[int64]*Account{41: official, 42: relay}}
	var (
		budgetCode = http.StatusOK
		subCode    = http.StatusOK
		budgetBody = `{"vibe_budget":{"usage_percentage":35,"initial_budget":20,"reset_at":"2027-01-01T00:00:00Z"},"api_budget":{"usage_percentage":100,"initial_budget":0}}`
		subBody    = `{"payg_enabled":false,"vibe_payg_enabled":false}`
		httpCalls  int
		callMu     sync.Mutex
	)
	upstream := &mistralSvcUpstream{respond: func(_ int, r *http.Request) (*http.Response, error) {
		callMu.Lock()
		code, payload := subCode, subBody
		if strings.HasSuffix(r.URL.Path, "/budget") {
			httpCalls++
			code, payload = budgetCode, budgetBody
		}
		callMu.Unlock()
		if code == 0 {
			return nil, errors.New("connection reset")
		}
		return mistralSvcReply(code, payload), nil
	}}
	quotaSvc := NewCNProviderQuotaService(repo, nil, upstream, &config.Config{})
	fetcher := NewChannelMonitorQuotaFetcher(nil, quotaSvc, nil, repo, nil)
	monSvc := NewChannelMonitorService(nil, nil)
	monSvc.SetQuotaFetcher(fetcher)
	id41, id42 := int64(41), int64(42)
	require.NoError(t, monSvc.validateLinkedAccount(context.Background(), MonitorProviderMistral, &id41))
	require.ErrorIs(t, monSvc.validateLinkedAccount(context.Background(), MonitorProviderMistral, &id42), ErrChannelMonitorAccountNotSupportable)

	// 1. Healthy Vibe primary (< 90%) -> operational; unpermitted inactive API wallet does not degrade it.
	snap := fetcher.Fetch(context.Background(), 41)
	require.True(t, snap.Success)
	require.Equal(t, "mistral_quota", snap.Source)
	require.Len(t, snap.Tiers, 1)
	require.Equal(t, "vibe", snap.Tiers[0].Window)
	require.Equal(t, MonitorStatusOperational, deriveQuotaCheckResult(snap, "quota", time.Now()).Status)
	// Cached hit with unchanged identity does not hit upstream again.
	_ = fetcher.Fetch(context.Background(), 41)
	require.Equal(t, 1, httpCalls)

	// Toggling allow_api_fallback invalidates cache immediately and emits both vibe + api tiers while keeping operational when primary vibe is healthy.
	official.Extra["allow_api_fallback"] = true
	snap = fetcher.Fetch(context.Background(), 41)
	require.Equal(t, 2, httpCalls)
	require.Len(t, snap.Tiers, 2)
	require.True(t, snap.Tiers[1].NoBudget)
	require.NotNil(t, snap.Tiers[1].PaygEnabled)
	require.False(t, *snap.Tiers[1].PaygEnabled)
	require.Equal(t, MonitorStatusOperational, deriveQuotaCheckResult(snap, "quota", time.Now()).Status, "inactive fallback tier must not degrade healthy primary Vibe")

	// 2. Active zero budget + explicit payg_enabled == true (even with usage_percentage: 100) -> operational.
	paygAcc := mistralSvcAccount(AccountModePayG, nil)
	paygAcc.ID = 43
	repo.accounts[43] = paygAcc
	subBody = `{"payg_enabled":true,"vibe_payg_enabled":false}`
	snap = fetcher.Fetch(context.Background(), 43)
	require.True(t, snap.Success)
	require.Len(t, snap.Tiers, 1)
	require.True(t, snap.Tiers[0].NoBudget)
	require.NotNil(t, snap.Tiers[0].PaygEnabled)
	require.True(t, *snap.Tiers[0].PaygEnabled)
	require.Equal(t, MonitorStatusOperational, deriveQuotaCheckResult(snap, "quota", time.Now()).Status)

	// 3. Zero budget with absent PayG vs explicit false: monitor conservatively degrades both, whereas scheduler blocks only explicit false.
	paygAcc.Credentials["api_key"] = "rotated-nil-payg"
	subBody = `{}`
	budgetBody = `{"api_budget":{"usage_percentage":0,"initial_budget":0}}`
	snap = fetcher.Fetch(context.Background(), 43)
	require.True(t, snap.Success)
	require.Nil(t, snap.Tiers[0].PaygEnabled)
	require.Equal(t, MonitorStatusDegraded, deriveQuotaCheckResult(snap, "quota", time.Now()).Status)
	schedAcc := mistralSvcAccount(AccountModePayG, map[string]any{
		MistralUsageSnapshotKey: map[string]any{"api": map[string]any{"used_percent": 0.0, "initial_budget": 0.0}},
	})
	lane, _, _, _, laneErr := schedAcc.mistralLane(time.Now())
	require.NoError(t, laneErr)
	require.Equal(t, AccountModePayG, lane, "scheduler allows unknown PayG on zero budget while monitor conservatively reports degraded")
	schedAcc.Extra[MistralUsageSnapshotKey].(map[string]any)["api"].(map[string]any)["payg_enabled"] = false
	lane, _, _, _, laneErr = schedAcc.mistralLane(time.Now())
	require.NoError(t, laneErr)
	require.Empty(t, lane)

	// 4. Primary Vibe >= 90% -> degraded; primary Vibe unavailable with available permitted API fallback -> degraded; all lanes exhausted -> degraded.
	official.Credentials["api_key"] = "rotated-high"
	budgetBody = `{"vibe_budget":{"usage_percentage":92.5,"initial_budget":20},"api_budget":{"usage_percentage":10,"initial_budget":50}}`
	subBody = `{"payg_enabled":false,"vibe_payg_enabled":false}`
	snap = fetcher.Fetch(t.Context(), 41)
	require.True(t, snap.Success)
	require.Len(t, snap.Tiers, 2)
	require.Equal(t, 92.5, snap.Tiers[0].UsedPercent)
	res := deriveQuotaCheckResult(snap, "quota", time.Now())
	require.Equal(t, MonitorStatusDegraded, res.Status)

	official.Credentials["api_key"] = "rotated-fallback"
	budgetBody = `{"vibe_budget":{"usage_percentage":100,"initial_budget":20},"api_budget":{"usage_percentage":10,"initial_budget":50}}`
	snap = fetcher.Fetch(t.Context(), 41)
	require.True(t, snap.Success)
	require.Len(t, snap.Tiers, 2)
	require.Equal(t, 100.0, snap.Tiers[0].UsedPercent)
	require.Equal(t, 10.0, snap.Tiers[1].UsedPercent)
	res2 := deriveQuotaCheckResult(snap, "quota", time.Now())
	require.Equal(t, MonitorStatusDegraded, res2.Status)

	official.Extra["allow_api_fallback"] = false
	snap = fetcher.Fetch(t.Context(), 41)
	require.True(t, snap.Success)
	require.Len(t, snap.Tiers, 1)
	res3 := deriveQuotaCheckResult(snap, "quota", time.Now())
	require.Equal(t, MonitorStatusDegraded, res3.Status)
	require.NotEqual(t, res2.Message, res3.Message)

	// 5. Credential 401/403 (including sub 403) -> failed; 429, transport, malformed JSON, missing required wallet, stale write, and outbound allowlist -> error.
	official.Credentials["api_key"] = "rotated-sub403"
	subCode = http.StatusForbidden
	res = deriveQuotaCheckResult(fetcher.Fetch(context.Background(), 41), "quota", time.Now())
	require.Equal(t, MonitorStatusFailed, res.Status)

	const validBudget = `{"vibe_budget":{"usage_percentage":10,"initial_budget":20}}`
	for _, tc := range []struct {
		name                 string
		budget, subscription int
		body, sub            string
		writes               int
	}{
		{"429", 429, 200, "", "{}", 0},
		{"transport", 0, 200, "", "{}", 0},
		{"malformed subscription", 200, 200, validBudget, "not-json", 1},
		{"missing wallet", 200, 200, `{"api_budget":{"usage_percentage":10,"initial_budget":50}}`, "{}", 1},
		{"stale write", 200, 200, validBudget, "{}", 0},
	} {
		name := tc.name
		budgetCode, subCode = tc.budget, tc.subscription
		budgetBody, subBody = tc.body, tc.sub
		beforeWrites, staleCalls := repo.persistedWrites, 0
		repo.onUpdateSnapshot = nil
		if name == "stale write" {
			repo.onUpdateSnapshot = func(_ *Account, _ MistralQuotaSnapshot) (map[string]any, error) {
				staleCalls++
				return nil, ErrMistralQuotaSnapshotStale
			}
		}
		official.Credentials["api_key"] = "key-" + name
		snap := fetcher.Fetch(context.Background(), 41)
		require.NotEmpty(t, snap.Error, name)
		require.Equal(t, tc.writes, repo.persistedWrites-beforeWrites, name)
		if name == "stale write" {
			require.Equal(t, 1, staleCalls)
		}
		require.False(t, snap.Success, name)
		require.False(t, snap.CredentialInvalid, name)
		require.Equal(t, MonitorStatusError, deriveQuotaCheckResult(snap, "quota", time.Now()).Status, name)
	}
	repo.onUpdateSnapshot = nil

	// Outbound allowlist rejection inside CNProviderQuotaService must map to error (NOT failed).
	allowCfg := &config.Config{}
	allowCfg.Security.URLAllowlist.Enabled = true
	allowCfg.Security.URLAllowlist.UpstreamHosts = []string{"api.openai.com"}
	blockedFetcher := NewChannelMonitorQuotaFetcher(nil, NewCNProviderQuotaService(repo, nil, upstream, allowCfg), nil, repo, allowCfg)
	official.Credentials["api_key"] = "key-allowlist"
	writes, hits := repo.persistedWrites, len(upstream.requests)
	blockedSnap := blockedFetcher.Fetch(context.Background(), 41)
	require.Equal(t, writes, repo.persistedWrites)
	require.Len(t, upstream.requests, hits)
	require.False(t, blockedSnap.Success)
	require.False(t, blockedSnap.CredentialInvalid)
	require.Equal(t, MonitorStatusError, deriveQuotaCheckResult(blockedSnap, "quota", time.Now()).Status)

	for _, change := range []string{"fallback only", "credential", "ineligible", "missing"} {
		t.Run(change, func(t *testing.T) {
			budgetCode, subCode = 200, 200
			budgetBody, subBody = validBudget, "{}"
			current := mistralSvcAccount(mistralModeVibeHTTP, nil)
			repo.accounts[41] = current
			saved := false
			repo.onUpdateSnapshot = func(_ *Account, snapshot MistralQuotaSnapshot) (map[string]any, error) {
				switch change {
				case "fallback only":
					current.Extra["allow_api_fallback"] = true
				case "credential":
					current.Credentials["api_key"] = "new"
					return nil, ErrMistralQuotaSnapshotStale
				case "ineligible":
					current.Credentials["base_url"] = "https://relay.example/v1"
				case "missing":
					delete(repo.accounts, 41)
				}
				saved = true
				return map[string]any{"vibe": snapshot.Updates["vibe"]}, nil
			}
			flight := NewChannelMonitorQuotaFetcher(nil, quotaSvc, nil, repo, nil)
			stale := flight.Fetch(context.Background(), 41)
			require.Equal(t, change != "credential", saved)
			require.False(t, stale.Success)
			require.Equal(t, "mistral_quota", stale.Source)
			require.NotEmpty(t, stale.Error)
			require.Equal(t, MonitorStatusError, deriveQuotaCheckResult(stale, "quota", time.Now()).Status)
			repo.onUpdateSnapshot = nil
			repo.accounts[41] = mistralSvcAccount("vibe_http", nil)
			before := httpCalls
			require.True(t, flight.Fetch(t.Context(), 41).Success)
			require.Equal(t, before+1, httpCalls)
			require.True(t, flight.Fetch(t.Context(), 41).Success)
			require.Equal(t, before+1, httpCalls)
		})
	}
}

func TestMistralBackoffExpiry(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		account := mistralSvcAccount("vibe_http", nil)
		repo := &mistralSvcRepo{accounts: map[int64]*Account{account.ID: account}, listByPlatform: map[string][]Account{PlatformMistral: {*account}}}
		cfg := &config.Config{}
		cfg.Gateway.CNProviders.BalanceCheckEnabled = true
		upstream := &mistralSvcUpstream{respond: func(int, *http.Request) (*http.Response, error) {
			return mistralSvcReply(429, `{}`), nil
		}}
		quota := NewCNProviderQuotaService(repo, nil, upstream, cfg)
		worker := NewCNProviderBalanceCheckService(repo, &CNProviderBalanceService{}, quota, cfg, time.Minute)
		require.Len(t, worker.collectAccountProbeTargets(), 1)
		worker.runOnce()
		require.Len(t, upstream.requests, 2)
		time.Sleep(15*time.Minute - time.Second)
		require.Empty(t, worker.collectAccountProbeTargets())
		time.Sleep(time.Second)
		worker.runOnce()
		require.Len(t, upstream.requests, 4)
	})
}

func TestMistralPartialBillingObservations(t *testing.T) {
	ctx := context.Background()
	account := mistralSvcAccount(mistralModeVibeHTTP, nil)
	cfg := &config.Config{}
	repo := &mistralSvcRepo{accounts: map[int64]*Account{account.ID: account}, listByPlatform: map[string][]Account{PlatformMistral: {*account}}}
	budget, sub := 200, 200
	var budgetBody, subBody string
	upstream := &mistralSvcUpstream{respond: func(_ int, req *http.Request) (*http.Response, error) {
		code, body := sub, subBody
		if strings.HasSuffix(req.URL.Path, "/budget") {
			code, body = budget, budgetBody
		}
		if code == 0 {
			return nil, context.DeadlineExceeded
		}
		return mistralSvcReply(code, body), nil
	}}
	svc := NewCNProviderQuotaService(repo, nil, upstream, cfg)
	for _, body := range []string{"{}", "null", "[]", "{", ""} {
		budget, sub, budgetBody, subBody = 200, 200, body, body
		result, err := svc.QueryUsage(ctx, account.ID)
		require.NoError(t, err)
		require.False(t, result.Success, body)
		require.Empty(t, result.Tiers, body)
		require.False(t, result.Persisted)
	}
	for _, codes := range [][2]int{{401, 0}, {0, 401}, {403, 0}, {0, 403}, {429, 0}, {0, 429}, {200, 429}} {
		t.Run(fmt.Sprint(codes), func(t *testing.T) {
			budget, sub = codes[0], codes[1]
			budgetBody, subBody = `{"vibe_budget":{"usage_percentage":10,"initial_budget":20}}`, "{}"
			writeBoom := errors.New("write failed")
			repo.onUpdateSnapshot = nil
			if budget == 200 {
				repo.onUpdateSnapshot = func(*Account, MistralQuotaSnapshot) (map[string]any, error) {
					return nil, writeBoom
				}
			}
			result, err := svc.QueryUsage(ctx, account.ID)
			require.Error(t, err)
			if budget == 200 {
				require.ErrorIs(t, err, writeBoom)
			} else {
				require.ErrorIs(t, err, context.DeadlineExceeded)
			}
			require.NotNil(t, result)
			require.False(t, result.Persisted)
			worker := NewCNProviderBalanceCheckService(repo, nil, svc, cfg, time.Minute)
			require.Len(t, worker.collectAccountProbeTargets(), 1)
			before := len(upstream.requests)
			worker.runOnce()
			require.Len(t, upstream.requests, before+2)
			require.Empty(t, worker.collectAccountProbeTargets())
			worker.runOnce()
			require.Len(t, upstream.requests, before+2)
			fetcher := NewChannelMonitorQuotaFetcher(nil, svc, nil, repo, cfg)
			snap := fetcher.Fetch(ctx, account.ID)
			require.False(t, snap.Success)
			want := MonitorStatusError
			if budget == 401 || budget == 403 || sub == 401 || sub == 403 {
				want = MonitorStatusFailed
			}
			require.Equal(t, want == MonitorStatusFailed, snap.CredentialInvalid)
			require.Equal(t, want, deriveQuotaCheckResult(snap, "quota", time.Now()).Status)
		})
	}
}

type mistralOpenAfterDoneReader struct {
	chunks         []string
	idx            int
	readsAfterDone atomic.Int32
	closes         atomic.Int32
}

func (r *mistralOpenAfterDoneReader) Read(p []byte) (int, error) {
	if r.idx >= len(r.chunks) {
		r.readsAfterDone.Add(1)
		return 0, errors.New("unexpected upstream read after [DONE]")
	}
	n := copy(p, r.chunks[r.idx])
	r.chunks[r.idx] = r.chunks[r.idx][n:]
	if len(r.chunks[r.idx]) == 0 {
		r.idx++
	}
	return n, nil
}

func (r *mistralOpenAfterDoneReader) Close() error {
	r.closes.Add(1)
	return nil
}

func TestMistralNormalizerDoneImmediateSettlement(t *testing.T) {
	src := &mistralOpenAfterDoneReader{
		chunks: []string{
			"data: {\"id\":\"cmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":[{\"type\":\"thinking\",\"thinking\":[{\"type\":\"text\",\"text\":\"hmm\"}]},{\"type\":\"text\",\"text\":\"hi\"}]}}]}\n\n",
			"data: {\"id\":\"cmpl-1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":4}}\n\n",
			"data: [DONE]\n\n",
		},
	}
	norm := newMistralCCResponseNormalizer(src, true, nil, nil)
	var out bytes.Buffer
	small := make([]byte, 7)
	for {
		n, err := norm.Read(small)
		if n > 0 {
			out.Write(small[:n])
		}
		if err == io.EOF {
			break
		}
		require.NoError(t, err)
	}
	require.Zero(t, src.readsAfterDone.Load(), "must settle on [DONE] without reading an open socket again")
	require.Contains(t, out.String(), `"reasoning_content":"hmm"`)
	require.Contains(t, out.String(), `"content":"hi"`)
	require.Contains(t, out.String(), `"prompt_tokens":12`)
	require.Contains(t, out.String(), `"completion_tokens":4`)
	require.True(t, strings.HasSuffix(out.String(), "data: [DONE]\n\n"))

	// Idempotent Close closes the underlying source exactly once.
	require.NoError(t, norm.Close())
	require.NoError(t, norm.Close())
	require.Equal(t, int32(1), src.closes.Load())

	// Pre-marker cancellation preserves errors.Is(err, context.Canceled) without swallowing it as EOF.
	canceled := newMistralCCResponseNormalizer(io.NopCloser(io.MultiReader(
		strings.NewReader("data: {\"id\":\"cmpl-2\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"part\"}}]}\n\n"),
		iotest.ErrReader(context.Canceled),
	)), true, nil, nil)
	_, err := io.ReadAll(canceled)
	require.ErrorIs(t, err, context.Canceled)
}

func TestMistralDownstreamConsumersKeepaliveSafety(t *testing.T) {
	cfg := &config.Config{}
	cfg.Gateway.StreamDataIntervalTimeout = 1
	svc := &OpenAIGatewayService{cfg: cfg}
	account := mistralSvcAccount(mistralModeVibeACP, nil)

	newKeepaliveStream := func() *http.Response {
		pr, pw := io.Pipe()
		go func() {
			defer pw.Close()
			_, _ = io.WriteString(pw, "data: {\"id\":\"cmpl-ka\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"mistral-small-latest\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hel\"},\"finish_reason\":null}]}\n\n")
			for range 3 {
				time.Sleep(400 * time.Millisecond)
				_, _ = io.WriteString(pw, ": keepalive\n\n")
			}
			_, _ = io.WriteString(pw, "data: {\"id\":\"cmpl-ka\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"mistral-small-latest\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"},\"finish_reason\":null}]}\n\n")
			_, _ = io.WriteString(pw, "data: {\"id\":\"cmpl-ka\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"mistral-small-latest\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":5,\"total_tokens\":14}}\n\n")
			_, _ = io.WriteString(pw, "data: [DONE]\n\n")
		}()
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": {"text/event-stream"}, "X-Request-Id": {"req-ka"}},
			Body:       pr,
		}
	}

	// 1. Raw Chat path with silent-refusal detector enabled stays alive across >1s gap via keepalives.
	gin.SetMode(gin.TestMode)
	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	rawRes, err := svc.streamRawChatCompletions(c, newKeepaliveStream(), account, "mistral-small-latest", "mistral-small-latest", "mistral-small-latest", nil, nil, time.Now(), openAISilentRefusalMinRequestBodyBytes+1)
	require.NoError(t, err)
	require.NotNil(t, rawRes)
	require.Equal(t, OpenAIUsage{InputTokens: 9, OutputTokens: 5}, rawRes.Usage)
	require.Contains(t, rec.Body.String(), ": keepalive")
	require.Contains(t, rec.Body.String(), "data: [DONE]")

	// 2. Responses and Messages fallback paths share scanCCStream: keepalives reset pump and are dropped cleanly.
	var textBuf strings.Builder
	cScan := mistralSvcContext("")
	st := svc.scanCCStream(cScan, newKeepaliveStream(), account, "mistral-small-latest", "test-keepalive", "req-ka", time.Now(), func(chunk *apicompat.ChatCompletionsChunk) {
		for _, ch := range chunk.Choices {
			if ch.Delta.Content != nil {
				textBuf.WriteString(*ch.Delta.Content)
			}
		}
	})
	require.NoError(t, st.Err)
	require.True(t, st.SawDone)
	require.Equal(t, "Hello", textBuf.String())
	require.Equal(t, OpenAIUsage{InputTokens: 9, OutputTokens: 5}, st.Usage)

	// 3. Mistral WebSocket HTTP bridge drops keepalive comments without emitting bogus events.
	wsStream := "data: {\"id\":\"cmpl-ws\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"mistral-small-latest\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hel\"},\"finish_reason\":null}]}\n\n" +
		": keepalive\n\n" +
		": keepalive\n\n" +
		"data: {\"id\":\"cmpl-ws\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"mistral-small-latest\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"},\"finish_reason\":null}]}\n\n" +
		"data: {\"id\":\"cmpl-ws\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"mistral-small-latest\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":5,\"total_tokens\":14}}\n\n" +
		"data: [DONE]\n\n"
	wsBody := &mistralChatResponsesBody{
		source:  io.NopCloser(strings.NewReader(wsStream)),
		reader:  newBoundedSSELineReader(strings.NewReader(wsStream), cfg),
		state:   apicompat.NewChatCompletionsToResponsesStreamState("mistral-small-latest"),
		account: account,
	}
	wsOut, err := io.ReadAll(wsBody)
	require.NoError(t, err)
	require.Contains(t, string(wsOut), "response.output_text.delta")
	require.Contains(t, string(wsOut), "response.completed")
	require.NotContains(t, string(wsOut), ": keepalive")
}
