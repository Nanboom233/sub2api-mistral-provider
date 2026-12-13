//go:build unit

// sub2api-package: backend/internal/service
package service

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"testing/iotest"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

type mistralSvcUpstream struct {
	HTTPUpstream
	mu       sync.Mutex
	requests []*http.Request
	bodies   []string
	respond  func(int, *http.Request) *http.Response
}

func (u *mistralSvcUpstream) Do(r *http.Request, _ string, _ int64, _ int) (*http.Response, error) {
	var body []byte
	if r.Body != nil {
		body, _ = io.ReadAll(r.Body)
	}
	u.mu.Lock()
	u.requests, u.bodies = append(u.requests, r), append(u.bodies, string(body))
	count := len(u.requests)
	u.mu.Unlock()
	return u.respond(count, r), nil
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
	mu        sync.Mutex
	holds     map[string]time.Time
	limited   time.Time
	snapshot  MistralQuotaSnapshot
	resets    int
	quotaWipe int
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

func (r *mistralSvcRepo) UpdateMistralQuotaSnapshot(_ context.Context, _ *Account, snapshot MistralQuotaSnapshot) error {
	r.snapshot = snapshot
	return nil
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

func mistralSvcGateway(respond func(int, *http.Request) *http.Response) (*OpenAIGatewayService, *mistralSvcUpstream, *mistralSvcRepo) {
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
	upstream.respond = func(n int, _ *http.Request) *http.Response {
		mapped = gjson.Get(upstream.bodies[n-1], "messages.2.tool_calls.0.id").String()
		return mistralSvcReply(http.StatusOK, `{"choices":[{"index":0,"message":{"role":"assistant","content":[{"type":"thinking","thinking":[{"type":"text","text":"plan"}]},{"type":"text","text":"done"}],`+
			`"tool_calls":[{"id":"`+mapped+`","type":"function","function":{"name":"f","arguments":"{}"}}]},"finish_reason":"stop"}]}`, "Mistral-Correlation-Id", "corr-1")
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
	require.Equal(t, mistralVibeUserAgent, upstream.requests[0].Header.Get("User-Agent"))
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
	upstream.respond = func(int, *http.Request) *http.Response { return mistralSvcReply(http.StatusOK, `{"choices":[]}`) }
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
	payload1, rev1, err := buildMistralHTTPPayload(parsedReq, account, mistralModeVibeHTTP, "sess-1")
	require.NoError(t, err)
	payload2, rev2, err := buildMistralHTTPPayload(parsedReq, account, mistralModeVibeHTTP, "sess-1")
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
	svc, upstream, repo := mistralSvcGateway(func(n int, _ *http.Request) *http.Response {
		if n == 1 {
			return mistralSvcReply(http.StatusPaymentRequired, `{"message":"Vibe budget exhausted for sk-mistral-secret","code":"2304"}`)
		}
		return mistralSvcReply(http.StatusOK, `{"choices":[{"index":0,"message":{"content":"ok"},"finish_reason":"stop"}]}`)
	})
	account := mistralSvcAccount(mistralModeVibeHTTP, map[string]any{"allow_api_fallback": true})
	resp, err := svc.sendMistralCCUpstreamRequest(context.Background(), mistralSvcContext(body), account, mistralSvcTarget, []byte(body), false, "sk-mistral-secret", "", nil)
	require.NoError(t, err)
	require.Equal(t, http.StatusOK, resp.StatusCode)
	require.Len(t, upstream.requests, 2)
	require.NotEqual(t, mistralVibeUserAgent, upstream.requests[1].Header.Get("User-Agent"), "the fallback uses the API lane")
	require.Contains(t, repo.holds, "mistral:vibe")

	// Without the fallback switch the 402 reaches the caller.
	svc, upstream, _ = mistralSvcGateway(func(int, *http.Request) *http.Response {
		return mistralSvcReply(http.StatusPaymentRequired, `{"code":2304,"message":"exhausted"}`)
	})
	resp, err = svc.sendMistralCCUpstreamRequest(context.Background(), mistralSvcContext(body), mistralSvcAccount(mistralModeVibeHTTP, nil), mistralSvcTarget, []byte(body), false, "k", "", nil)
	require.NoError(t, err)
	require.Equal(t, http.StatusPaymentRequired, resp.StatusCode)
	require.Len(t, upstream.requests, 1)

	parsed := parseMistralError(http.StatusPaymentRequired, nil, []byte(`{"error":{"code":"2303","message":"key sk-mistral-secret"}}`), account)
	require.Equal(t, "api", parsed.Scope)
	require.NotContains(t, parsed.Message, "sk-mistral-secret")
	require.Equal(t, "capacity", parseMistralError(http.StatusTooManyRequests, nil, []byte(`{"code":3505}`), nil).Scope)
	require.Equal(t, "shared", parseMistralError(http.StatusForbidden, nil, []byte(`{"code":2306}`), nil).Scope)

	rate := NewRateLimitService(repo, nil, &config.Config{}, nil, nil)
	require.True(t, rate.handleMistralUpstreamError(context.Background(), account, parseMistralError(http.StatusTooManyRequests, nil, []byte(`{"code":3505}`), nil)))
	require.True(t, repo.limited.IsZero(), "capacity pressure stores nothing")
	require.True(t, rate.handleMistralUpstreamError(context.Background(), account, parseMistralError(http.StatusTooManyRequests, http.Header{"Retry-After": {"30"}}, nil, nil)))
	require.WithinDuration(t, time.Now().Add(30*time.Second), repo.limited, 5*time.Second)
	require.True(t, rate.handleMistralUpstreamError(context.Background(), account, parsed))
	require.Contains(t, repo.holds, "mistral:api")
}

func TestMistralLaneStateAndModelLimits(t *testing.T) {
	now := time.Now()
	future := now.Add(time.Hour).UTC().Format(time.RFC3339)
	exhausted := func(extra map[string]any) map[string]any {
		extra["mistral_vibe_used_percent"], extra["mistral_vibe_initial_budget"], extra["mistral_vibe_reset_at"] = 100.0, 10.0, future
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
		"exhausted+payg on": {mistralSvcAccount(mistralModeVibeHTTP, exhausted(map[string]any{"mistral_vibe_payg_enabled": true})), mistralModeVibeHTTP},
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
	require.Equal(t, modelRateLimitDiagnosticOtherReason, diag.Reason)

	// Known Mistral upstream limits keep their structured reason.
	setAccountModelRateLimitSnapshot(held, "mistral:api", now.Add(time.Hour), mistralUpstreamLimitReason, now)
	diag, ok = held.activeModelRateLimitDiagnostic(context.Background(), "mistral-small-latest")
	require.True(t, ok)
	require.Equal(t, "mistral:api", diag.Scope)
	require.Equal(t, mistralUpstreamLimitReason, diag.Reason)

	// A longer per-model hold beats the shorter wallet hold.
	setAccountModelRateLimitSnapshot(held, "mistral-small-latest", now.Add(3*time.Hour), upstreamModelNotFoundReason, now)
	diag, ok = held.activeModelRateLimitDiagnostic(context.Background(), "mistral-small-latest")
	require.True(t, ok)
	require.Equal(t, "mistral-small-latest", diag.Scope)
	require.Equal(t, upstreamModelNotFoundReason, diag.Reason)

	// Snapshot budget exhaustion reports the budget scope unless fallback keeps the account eligible.
	budgetBlocked := mistralSvcAccount(mistralModeVibeHTTP, exhausted(map[string]any{}))
	diag, ok = budgetBlocked.activeModelRateLimitDiagnostic(context.Background(), "mistral-small-latest")
	require.True(t, ok)
	require.Equal(t, mistralBudgetScopeKey, diag.Scope)
	require.Equal(t, mistralBudgetExhaustedReason, diag.Reason)
	budgetFallback := mistralSvcAccount(mistralModeVibeHTTP, exhausted(map[string]any{"allow_api_fallback": true}))
	_, ok = budgetFallback.activeModelRateLimitDiagnostic(context.Background(), "mistral-small-latest")
	require.False(t, ok)

	// PayG reports API budget exhaustion even if a stale Vibe hold shares reset_at.
	paygExhausted := mistralSvcAccount(AccountModePayG, map[string]any{
		"mistral_api_used_percent": 100.0, "mistral_api_initial_budget": 10.0, "mistral_api_reset_at": future,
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
	require.Equal(t, acpModelCard{MaxContextLength: 32000, SupportsImages: false, Reasoning: true}, mistralModelCard(meta))
	require.Equal(t, acpModelCard{MaxContextLength: 262144, SupportsImages: true, Reasoning: true}, mistralModelCard(UpstreamModelMetadata{}))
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
	manager := newMistralTManager(t, func(*http.Request) (*http.Response, error) {
		return mistralTSSE(http.StatusOK, mistralTStream), nil
	})
	svc, _, _ := mistralSvcGateway(nil)
	svc.mistral.manager = manager
	account := mistralSvcAccount(mistralModeVibeACP, nil)
	body := `{"model":"mistral-small-latest","messages":[{"role":"user","content":"hello"}]}`
	c := mistralSvcContext(body)
	var result *OpenAIForwardResult
	var forwardErr error
	ctx, finish := svc.beginMistralForward(context.Background(), c, account, time.Now(), "mistral-small-latest", &result, &forwardErr)
	resp, err := svc.sendMistralCCUpstreamRequest(ctx, c, account, mistralSvcTarget, []byte(body), false, "sk-mistral-secret", "", nil)
	require.NoError(t, err)
	raw, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.NoError(t, resp.Body.Close())
	require.Equal(t, "Hello", gjson.GetBytes(raw, "choices.0.message.content").String())
	require.Equal(t, "stop", gjson.GetBytes(raw, "choices.0.finish_reason").String())
	require.Equal(t, int64(7), gjson.GetBytes(raw, "usage.prompt_tokens").Int())
	result = &OpenAIForwardResult{}
	finish()
	require.Equal(t, OpenAIUsage{InputTokens: 7, OutputTokens: 3, CacheReadInputTokens: 2}, result.Usage)
	require.Equal(t, "req-1", result.RequestID)

	// Multi-attempt ACP turns report the last measured 2xx attempt to client SSE while billing keeps the sum.
	var twoAttemptMu sync.Mutex
	twoAttemptCount := 0
	twoManager := newMistralTManager(t, func(*http.Request) (*http.Response, error) {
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
	twoSvc, _, _ := mistralSvcGateway(nil)
	twoSvc.mistral.manager = twoManager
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
	require.ErrorContains(t, err, "invalid Mistral account mode")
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
	require.Equal(t, "content_filter", mistralACPFinishReason(acpTurnResult{attempts: []acpAttempt{{StatusCode: 200, FinishReason: "content_filter"}}}))
	require.Equal(t, "tool_calls", mistralACPFinishReason(acpTurnResult{toolCalls: []acpToolCall{}}))
	require.ErrorIs(t, mistralSafeTurnError(account, errACPUpstreamTruncated), errACPUpstreamTruncated)
	require.ErrorIs(t, mistralSafeTurnError(account, errACPEgressAborted), errACPEgressAborted)
	require.ErrorIs(t, mistralSafeTurnError(account, fmt.Errorf("wrap: %w", context.Canceled)), context.Canceled)
	require.NotContains(t, mistralSafeTurnError(account, errors.New("boom sk-mistral-secret")).Error(), "sk-mistral-secret")

	stream := "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n" +
		"data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
	bridge, _, _ := mistralSvcGateway(func(n int, _ *http.Request) *http.Response {
		if n == 1 {
			return mistralSvcReply(http.StatusOK, stream+"data: [DONE]\n\n", "Content-Type", "text/event-stream")
		}
		return mistralSvcReply(http.StatusOK, stream, "Content-Type", "text/event-stream")
	})
	httpAccount := mistralSvcAccount(mistralModeVibeHTTP, nil)
	request := []byte(`{"model":"mistral-small-latest","stream":true,"input":[{"role":"user","content":"hi"}]}`)
	require.ErrorContains(t, validateMistralResponsesHistory([]byte(`{"previous_response_id":"resp_1"}`)), "complete response history")
	require.NoError(t, validateMistralResponsesHistory(request))
	resp, err = bridge.doMistralWSBridgeRequest(context.Background(), mistralSvcContext(""), httpAccount, request, "mistral-small-latest", "k")
	require.NoError(t, err)
	raw, err = io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.Contains(t, string(raw), "response.completed")
	resp, err = bridge.doMistralWSBridgeRequest(context.Background(), mistralSvcContext(""), httpAccount, request, "mistral-small-latest", "k")
	require.NoError(t, err)
	raw, err = io.ReadAll(resp.Body)
	require.True(t, errors.Is(err, errMistralChatStreamTruncated))
	require.NotContains(t, string(raw), "response.completed", "a cut stream must not look complete")
}

func TestMistralQuotaProbeAndAdminHooks(t *testing.T) {
	repo := &mistralSvcRepo{}
	budget := `{"vibe_budget":{"usage_percentage":40,"initial_budget":15,"reset_at":"2027-01-01T00:00:00Z"},"api_budget":{"usage_percentage":100,"initial_budget":0}}`
	status := http.StatusOK
	upstream := &mistralSvcUpstream{respond: func(_ int, r *http.Request) *http.Response {
		if strings.HasSuffix(r.URL.Path, "/budget") {
			return mistralSvcReply(status, budget)
		}
		return mistralSvcReply(status, `{"payg_enabled":false,"vibe_payg_enabled":false}`)
	}}
	quota := &CNProviderQuotaService{accountRepo: repo, httpUpstream: upstream, cfg: &config.Config{}}
	account := mistralSvcAccount(mistralModeVibeHTTP, nil)
	setAccountModelRateLimitSnapshot(account, "mistral:vibe", time.Now().Add(time.Hour), "test", time.Now())
	result, err := quota.queryMistralQuota(context.Background(), account, "", "https://api.mistral.ai/v1/billing/budget", "https://api.mistral.ai/v1/billing/subscription", "conn")
	require.NoError(t, err)
	require.True(t, result.Success)
	require.True(t, result.Persisted)
	require.Equal(t, []CNQuotaTier{{Window: "vibe", UsedPercent: 40, ResetAt: "2027-01-01T00:00:00Z"}}, result.Tiers)
	require.Equal(t, "conn", repo.snapshot.ConnectionKey)
	require.Equal(t, []string{"vibe"}, repo.snapshot.RecoveredWallets)
	require.Equal(t, false, repo.snapshot.Updates["mistral_api_payg_enabled"])
	require.Equal(t, 40.0, account.Extra["mistral_vibe_used_percent"])
	holds, _ := account.Extra[modelRateLimitsKey].(map[string]any)
	require.NotContains(t, holds, "mistral:vibe", "a recovered wallet drops its local hold")
	for _, key := range MistralManagedExtraKeys {
		require.True(t, strings.HasPrefix(key, "mistral_"), key)
	}

	status = http.StatusUnauthorized
	result, err = quota.queryMistralQuota(context.Background(), account, "", "https://api.mistral.ai/v1/billing/budget", "https://api.mistral.ai/v1/billing/subscription", "conn")
	require.NoError(t, err)
	require.False(t, result.CredentialValid)
	require.False(t, result.Success)

	for _, base := range []string{"http://api.mistral.ai/v1", "https://api.mistral.ai.evil.example/v1", "https://user:pw@api.mistral.ai/v1", "https://api.mistral.ai:8443/v1"} {
		custom := mistralSvcAccount(mistralModeVibeHTTP, nil)
		custom.Credentials["base_url"] = base
		_, _, err := mistralValidatedBillingTargets(&config.Config{}, custom)
		require.Error(t, err, base)
	}

	extra := map[string]any{"mistral_vibe_used_percent": 1.0, "note": "kept", modelRateLimitsKey: map[string]any{"mistral:api": map[string]any{}, "gpt-5": map[string]any{}}}
	StripMistralManagedExtra(extra, true)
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
