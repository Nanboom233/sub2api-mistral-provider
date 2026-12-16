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

	require.Equal(t, service.DefaultMistralModelIDs(), listIDs(callModels(service.PlatformMistral, "", nil)))
	require.Equal(t, service.DefaultMistralModelIDs(), defaultModelIDsForPlatform(service.PlatformMistral))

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
}

// TestMistralACPAdminEndpoints invokes the AccountHandler ACP methods directly
// through Gin to verify the response envelope and service integration.
func TestMistralACPAdminEndpoints(t *testing.T) {
	gin.SetMode(gin.TestMode)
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
	require.JSONEq(t, `{"code":0,"message":"success","data":{"status":"not_installed","version":"3.2.0","progress":0}}`, rec.Body.String())

	// A verified runtime reports ready from disk and needs no download.
	readyDir := &config.Config{Plugins: config.PluginConfig{DataDir: t.TempDir()}}
	writeVerifiedACPForTest(t, filepath.Join(readyDir.Plugins.DataDir, "vibe-acp"))
	router := routerFor(readyDir)
	rec = call(router, http.MethodGet, "/api/v1/admin/mistral/acp/status")
	require.Equal(t, http.StatusOK, rec.Code)
	require.JSONEq(t, `{"code":0,"message":"success","data":{"status":"ready","version":"3.2.0","source":"managed","progress":100}}`, rec.Body.String())

	rec = call(router, http.MethodPost, "/api/v1/admin/mistral/acp/install")
	require.Equal(t, http.StatusOK, rec.Code)
	require.JSONEq(t, `{"code":0,"message":"success","data":{"status":"ready","version":"3.2.0","source":"managed","progress":100}}`, rec.Body.String())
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
