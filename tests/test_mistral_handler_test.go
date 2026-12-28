//go:build unit

// sub2api-package: backend/internal/handler
package handler

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/Wei-Shaw/sub2api/internal/handler/admin"

	middleware2 "github.com/Wei-Shaw/sub2api/internal/server/middleware"
	"github.com/Wei-Shaw/sub2api/internal/service"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

func TestMistralGatewayModelsAndRetrieve(t *testing.T) {
	gin.SetMode(gin.TestMode)
	const groupID int64 = 9101
	repo := &gatewayModelsAccountRepoStub{byGroup: map[int64][]service.Account{
		groupID: {{
			ID:          1,
			Platform:    service.PlatformMistral,
			Type:        service.AccountTypeAPIKey,
			Status:      service.StatusActive,
			Schedulable: true,
			Credentials: map[string]any{"account_mode": "payg"},
		}},
	}}
	h := newGatewayModelsHandlerForTest(repo)
	callModels := func(platform, model string, allowlist []string) *httptest.ResponseRecorder {
		rec := httptest.NewRecorder()
		ctx, _ := gin.CreateTestContext(rec)
		path := "/v1/models"
		if model != "" {
			path += "/" + model
			ctx.Params = gin.Params{{Key: "model", Value: model}}
		}
		ctx.Request = httptest.NewRequest(http.MethodGet, path, nil)
		ctx.Set(string(middleware2.ContextKeyAPIKey), &service.APIKey{Group: &service.Group{
			ID:             groupID,
			Platform:       platform,
			ModelAllowlist: service.GroupModelAllowlist{Enabled: allowlist != nil, Models: allowlist},
		}})
		h.Models(ctx)
		return rec
	}
	listIDs := func(rec *httptest.ResponseRecorder) []string {
		require.Equal(t, http.StatusOK, rec.Code)
		var resp gatewayModelsResponseForTest
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
		return modelIDsForTest(resp.Data)
	}

	want := []string{
		"mistral-small-latest", "mistral-large-latest", "mistral-medium-latest", "devstral-latest", "codestral-latest",
		"mistral-vibe-cli-latest", "mistral-large-4", "mistral-small-2603", "magistral-medium-latest", "magistral-small-latest",
		"devstral-small-latest", "pixtral-large-latest", "ministral-14b-latest", "ministral-8b-latest", "ministral-3b-latest",
		"open-mistral-nemo", "voxtral-small-latest",
	}
	require.Equal(t, want, listIDs(callModels(service.PlatformMistral, "", nil)))
	require.Equal(t, want, defaultModelIDsForPlatform(service.PlatformMistral))

	getRec := callModels(service.PlatformMistral, "mistral-large-latest", nil)
	require.Equal(t, http.StatusOK, getRec.Code)
	require.Contains(t, getRec.Body.String(), `"id":"mistral-large-latest"`)
	for _, missing := range []string{"claude-sonnet-4-6", "deepseek-v4-1-flash-1017", "codestral-embed"} {
		rec := callModels(service.PlatformMistral, missing, nil)
		require.Equal(t, http.StatusNotFound, rec.Code, missing)
	}

	allow := []string{"mistral-small-latest", "codestral-latest"}
	require.Equal(t, allow, listIDs(callModels(service.PlatformMistral, "", allow)))
	require.Contains(t, listIDs(callModels(service.PlatformComposite, "", nil)), "mistral-large-latest")

	t.Run("ChannelModelFilter restricts the default catalog", func(t *testing.T) {
		allowed := []string{"mistral-small-latest"}
		channels := service.NewChannelService(&poolAttemptFakeChannelRepo{
			channels: []service.Channel{{
				ID: 1, Status: service.StatusActive, GroupIDs: []int64{groupID}, RestrictModels: true,
				ModelPricing: []service.ChannelModelPricing{{Platform: service.PlatformMistral, Models: allowed}},
			}},
			platforms: map[int64]string{groupID: service.PlatformMistral},
		}, nil, nil, nil, nil)
		h = newGatewayModelsHandlerWithChannel(repo, channels)
		require.Equal(t, allowed, listIDs(callModels(service.PlatformMistral, "", nil)))
		require.Equal(t, http.StatusNotFound, callModels(service.PlatformMistral, "mistral-large-latest", nil).Code)
	})

	t.Run("Composite applies both group and channel filters to Mistral defaults", func(t *testing.T) {
		channels := service.NewChannelService(&poolAttemptFakeChannelRepo{
			channels: []service.Channel{{
				ID: 2, Status: service.StatusActive, GroupIDs: []int64{groupID}, RestrictModels: true,
				ModelPricing: []service.ChannelModelPricing{{
					Platform: service.PlatformMistral, Models: []string{"mistral-small-latest", "mistral-large-latest"},
				}},
			}},
			platforms: map[int64]string{groupID: service.PlatformComposite},
		}, nil, nil, nil, nil)
		// Keep the catalog nonempty so aggregate fallback cannot hide a missing Mistral entry.
		routes := &gatewayModelsRouteRepoStub{routes: []service.CompositeModelRoute{{
			ID: 1, GroupID: groupID, Enabled: true, PublicModel: "other-route",
			MatchType: service.CompositeRouteMatchExact, Endpoint: service.CompositeRouteEndpointAny,
			TargetPlatform: service.PlatformOpenAI, UpstreamModel: "gpt-5.4",
		}}}
		h = newGatewayModelsHandlerWithChannel(repo, channels, routes)
		require.Equal(t, []string{"mistral-small-latest"}, listIDs(callModels(service.PlatformComposite, "", allow)))
	})
}

// TestMistralACPAdminEndpoints invokes the AccountHandler ACP methods directly
// through Gin to verify the response envelope and service integration.
func TestMistralACPAdminEndpoints(t *testing.T) {
	gin.SetMode(gin.TestMode)
	pathDir := t.TempDir()
	t.Setenv("PATH", pathDir)
	routerFor := func(cfg *config.Config) *gin.Engine {
		account := admin.ProvideAccountHandler(cfg, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil)
		router := gin.New()
		router.GET("/api/v1/admin/mistral/acp/status", account.GetMistralACPStatus)
		router.POST("/api/v1/admin/mistral/acp/install", account.InstallMistralACP)
		return router
	}
	call := func(router *gin.Engine, method, path string) *httptest.ResponseRecorder {
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, httptest.NewRequest(method, path, nil))
		return rec
	}

	// An empty data directory reports a clean host and starts no download.
	empty := &config.Config{Plugins: config.PluginConfig{DataDir: t.TempDir()}}
	rec := call(routerFor(empty), http.MethodGet, "/api/v1/admin/mistral/acp/status")
	require.Equal(t, http.StatusOK, rec.Code)
	require.JSONEq(t, `{"code":0,"message":"success","data":{"status":"not_installed","progress":0}}`, rec.Body.String())

	require.NoDirExists(t, filepath.Join(empty.Plugins.DataDir, "vibe-acp"))
	// A verified runtime reports ready from disk and needs no download.
	readyDir := &config.Config{Plugins: config.PluginConfig{DataDir: t.TempDir()}}
	writeVerifiedACPForTest(t, filepath.Join(readyDir.Plugins.DataDir, "vibe-acp"))
	router := routerFor(readyDir)
	rec = call(router, http.MethodGet, "/api/v1/admin/mistral/acp/status")
	require.Equal(t, http.StatusOK, rec.Code)
	require.JSONEq(t, `{"code":0,"message":"success","data":{"status":"ready","progress":100}}`, rec.Body.String())

	rec = call(router, http.MethodPost, "/api/v1/admin/mistral/acp/install")
	require.Equal(t, http.StatusOK, rec.Code)
	require.JSONEq(t, `{"code":0,"message":"success","data":{"status":"ready","progress":100}}`, rec.Body.String())

	t.Run("uncached PATH takes priority over the managed runtime", func(t *testing.T) {
		if runtime.GOOS == "windows" {
			t.Skip("The PATH fixture uses a shell script.")
		}
		script := []byte("#!/bin/sh\necho 'vibe-acp 3.2.0'\n")
		require.NoError(t, os.WriteFile(filepath.Join(pathDir, "vibe-acp"), script, 0700))
		t.Cleanup(func() {
			require.Eventually(t, func() bool {
				return service.GetMistralACPInstallStatus(readyDir).Status == "ready"
			}, 10*time.Second, 10*time.Millisecond)
		})
		post := call(router, http.MethodPost, "/api/v1/admin/mistral/acp/install")
		require.Equal(t, http.StatusOK, post.Code)
		require.JSONEq(t, `{"code":0,"message":"success","data":{"status":"verifying","progress":0}}`, post.Body.String())
	})
}

// writeVerifiedACPForTest writes a binary and its marker. The status fast path
// reads only these two files, so the binary never runs here.
func writeVerifiedACPForTest(t *testing.T, root string) {
	t.Helper()
	directory := filepath.Join(root, "v3.2.0")
	name := "vibe-acp"
	if runtime.GOOS == "windows" {
		name = "vibe-acp.exe"
	}
	require.NoError(t, os.MkdirAll(directory, 0700))
	require.NoError(t, os.WriteFile(filepath.Join(directory, name), []byte("#!/bin/sh\n"), 0700))
	require.NoError(t, os.WriteFile(filepath.Join(directory, ".acp-verified"), []byte("native\n"), 0600))
}
