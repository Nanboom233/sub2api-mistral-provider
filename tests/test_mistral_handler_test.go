//go:build unit

// sub2api-package: backend/internal/handler
package handler

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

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
