//go:build unit

// sub2api-package: backend/internal/repository
package repository

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"entgo.io/ent/dialect"
	entsql "entgo.io/ent/dialect/sql"
	"github.com/DATA-DOG/go-sqlmock"
	dbent "github.com/Wei-Shaw/sub2api/ent"
	"github.com/Wei-Shaw/sub2api/internal/service"
	"github.com/stretchr/testify/require"
)

func newMistralRepoMock(t *testing.T) (*accountRepository, *dbent.Client, sqlmock.Sqlmock) {
	t.Helper()
	db, mock, err := sqlmock.New()
	require.NoError(t, err)
	client := dbent.NewClient(dbent.Driver(entsql.OpenDB(dialect.Postgres, db)))
	t.Cleanup(func() { _ = client.Close() })
	return newAccountRepositoryWithSQL(client, db, nil), client, mock
}

func mistralRepoAccount() *service.Account {
	return &service.Account{
		ID:          41,
		Platform:    service.PlatformMistral,
		Type:        service.AccountTypeAPIKey,
		Credentials: map[string]any{"api_key": "key-a", "account_mode": "vibe_http"},
	}
}

const mistralRepoExtra = `{"allow_api_fallback":true,"mistral_usage_updated_at":"2026-12-01T00:00:00Z","mistral_vibe_used_percent":90,` +
	`"model_rate_limits":{"mistral:vibe":{"rate_limit_reset_at":"2099-01-01T00:00:00Z"},"gpt-5":{"rate_limit_reset_at":"2099-01-01T00:00:00Z"}}}`

func TestMistralSchedulerMetadataProjection(t *testing.T) {
	var extra map[string]any
	require.NoError(t, json.Unmarshal([]byte(mistralRepoExtra), &extra))
	extra["private_note"] = "drop"
	account := *mistralRepoAccount()
	account.Credentials["account_mode"] = "vibe_acp"
	account.Credentials["private"] = "omit"
	account.Extra = extra

	projected := buildSchedulerMetadataAccount(account)
	require.Equal(t, "vibe_acp", projected.Credentials["account_mode"])
	require.NotContains(t, projected.Credentials, "private")
	require.Equal(t, true, projected.Extra["allow_api_fallback"])
	require.Equal(t, 90.0, projected.Extra["mistral_vibe_used_percent"])
	require.Contains(t, projected.Extra["model_rate_limits"], "mistral:vibe")
	require.NotContains(t, projected.Extra, "private_note")

	// Native filterSchedulerCredentials keeps non-string account_mode values so validation fails closed.
	invalidMode := account
	invalidMode.Credentials = map[string]any{"account_mode": 123}
	projectedInvalid := buildSchedulerMetadataAccount(invalidMode)
	require.Equal(t, 123, projectedInvalid.Credentials["account_mode"])

	// Other platforms keep the upstream projection unchanged.
	account.Platform = service.PlatformOpenAI
	other := buildSchedulerMetadataAccount(account)
	require.NotContains(t, other.Extra, "allow_api_fallback")
	require.NotContains(t, other.Extra, "mistral_vibe_used_percent")
}

func TestMistralQuotaSnapshotPersistence(t *testing.T) {
	selectLocked := `(?s)SELECT platform, type, credentials, proxy_id\s+FROM accounts.*FOR NO KEY UPDATE`
	lockedRow := func(credentials string) *sqlmock.Rows {
		return sqlmock.NewRows([]string{"platform", "type", "credentials", "proxy_id"}).
			AddRow(service.PlatformMistral, service.AccountTypeAPIKey, credentials, nil)
	}
	account := mistralRepoAccount()
	snapshot := service.MistralQuotaSnapshot{
		ConnectionKey:    service.MistralQuotaConnectionKey(account),
		ObservedAt:       time.Now(),
		Updates:          map[string]any{"mistral_vibe_used_percent": 12.5, "mistral_api_reset_at": nil},
		RecoveredWallets: []string{"vibe"},
	}

	t.Run("writes snapshot and outbox", func(t *testing.T) {
		repo, _, mock := newMistralRepoMock(t)
		mock.ExpectBegin()
		mock.ExpectQuery(selectLocked).WithArgs(account.ID).WillReturnRows(lockedRow(`{"account_mode":"vibe_http","api_key":"key-a"}`))
		mock.ExpectExec(`(?s)UPDATE accounts\s+SET extra = .*\$5::text\[\].*mistral_usage_updated_at`).
			WithArgs(account.ID, `{"mistral_vibe_used_percent":12.5}`, sqlmock.AnyArg(), sqlmock.AnyArg(), sqlmock.AnyArg()).
			WillReturnResult(sqlmock.NewResult(0, 1))
		mock.ExpectExec(`INSERT INTO scheduler_outbox`).WillReturnResult(sqlmock.NewResult(1, 1))
		mock.ExpectCommit()
		require.NoError(t, repo.UpdateMistralQuotaSnapshot(context.Background(), account, snapshot))
		require.NoError(t, mock.ExpectationsWereMet())
	})

	t.Run("rejects rotated key", func(t *testing.T) {
		repo, _, mock := newMistralRepoMock(t)
		mock.ExpectBegin()
		mock.ExpectQuery(selectLocked).WithArgs(account.ID).WillReturnRows(lockedRow(`{"account_mode":"vibe_http","api_key":"key-b"}`))
		mock.ExpectRollback()
		require.ErrorIs(t, repo.UpdateMistralQuotaSnapshot(context.Background(), account, snapshot), service.ErrMistralQuotaSnapshotStale)
		require.NoError(t, mock.ExpectationsWereMet())
	})

	t.Run("rejects older observation", func(t *testing.T) {
		repo, _, mock := newMistralRepoMock(t)
		mock.ExpectBegin()
		mock.ExpectQuery(selectLocked).WithArgs(account.ID).WillReturnRows(lockedRow(`{"account_mode":"vibe_http","api_key":"key-a"}`))
		mock.ExpectExec(`UPDATE accounts`).WillReturnResult(sqlmock.NewResult(0, 0))
		mock.ExpectRollback()
		require.ErrorIs(t, repo.UpdateMistralQuotaSnapshot(context.Background(), account, snapshot), service.ErrMistralQuotaSnapshotStale)
		require.NoError(t, mock.ExpectationsWereMet())
	})
}

func TestMistralMergeLockedExtra(t *testing.T) {
	selectState := `(?s)SELECT platform, type, credentials, COALESCE\(extra, '\{\}'::jsonb\)\s+FROM accounts`
	run := func(t *testing.T, identityUnchanged, proxyUnchanged bool, storedCredentials string) map[string]any {
		_, client, mock := newMistralRepoMock(t)
		mock.ExpectQuery(selectState).WithArgs(int64(41)).WillReturnRows(
			sqlmock.NewRows([]string{"platform", "type", "credentials", "extra"}).
				AddRow(service.PlatformMistral, service.AccountTypeAPIKey, storedCredentials, mistralRepoExtra))
		// The form sends stale quota values; the locked row must win.
		extra := map[string]any{"mistral_vibe_used_percent": 1.0, "model_rate_limits": map[string]any{}, "note": "kept"}
		require.NoError(t, mergeLockedMistralExtra(context.Background(), client, mistralRepoAccount(), identityUnchanged, proxyUnchanged, extra))
		require.NoError(t, mock.ExpectationsWereMet())
		return extra
	}

	same := run(t, false, true, `{"api_key":"key-a","account_mode":"vibe_http","unrelated":"x"}`)
	require.Equal(t, 90.0, same["mistral_vibe_used_percent"])
	require.Equal(t, "kept", same["note"])
	require.Contains(t, same["model_rate_limits"], "mistral:vibe")

	for name, changed := range map[string]map[string]any{
		"key rotated":   run(t, false, true, `{"api_key":"key-old","account_mode":"vibe_http"}`),
		"proxy changed": run(t, false, false, `{"api_key":"key-a","account_mode":"vibe_http"}`),
	} {
		require.NotContains(t, changed, "mistral_vibe_used_percent", name)
		require.NotContains(t, changed, "mistral_usage_updated_at", name)
		holds := changed["model_rate_limits"].(map[string]any)
		require.NotContains(t, holds, "mistral:vibe", name)
		require.Contains(t, holds, "gpt-5", name)
	}
}

func TestMistralCleanupSQLHooks(t *testing.T) {
	cleanup := mistralQuotaCleanupSQL("extra")
	require.Contains(t, cleanup, "jsonb_typeof(_raw.e) = 'object'")
	require.Contains(t, cleanup, "jsonb_typeof(_c.c -> 'model_rate_limits') = 'object'")
	require.Contains(t, cleanup, "'mistral_usage_updated_at'")
	require.Contains(t, cleanup, "'mistral:vibe'")

	untouched := []string{"credentials = x"}
	require.Equal(t, untouched, wrapMistralBulkExtra(untouched, map[string]any{"priority": 1}, "$1", ""))

	appended := wrapMistralBulkExtra([]string{"credentials = x"}, map[string]any{"api_key": "k"}, "$1", "")
	require.Len(t, appended, 2)
	require.True(t, strings.HasPrefix(appended[1], "extra = (SELECT _mx.x FROM (SELECT (extra) AS e) _me"))
	require.Contains(t, appended[1], "WHEN platform = 'mistral' AND type = 'apikey'")
	require.True(t, strings.HasSuffix(appended[1], " ELSE _me.e END AS x) _mx)"), "non-Mistral rows keep NULL extra")

	upstream := "extra = CASE WHEN platform = 'opencode_go' THEN extra - 'k' ELSE extra END"
	wrapped := wrapMistralBulkExtra([]string{upstream}, nil, "", "proxy_id IS DISTINCT FROM $3")
	require.Len(t, wrapped, 1)
	require.Contains(t, wrapped[0], "(proxy_id IS DISTINCT FROM $3)")
	require.Less(t, strings.Index(wrapped[0], "'opencode_go'"), strings.Index(wrapped[0], "'mistral'"), "the upstream CASE stays first")

	repo, _, mock := newMistralRepoMock(t)
	mock.ExpectBegin()
	mock.ExpectExec(`(?s)WHEN platform = 'mistral'\s+AND type = 'apikey'.*WHEN type = 'apikey'`).
		WithArgs(sqlmock.AnyArg(), int64(41)).WillReturnResult(sqlmock.NewResult(0, 1))
	mock.ExpectExec(`INSERT INTO scheduler_outbox`).WillReturnResult(sqlmock.NewResult(1, 1))
	mock.ExpectCommit()
	require.NoError(t, repo.UpdateCredentials(context.Background(), 41, map[string]any{"api_key": "key-b"}))

	mock.ExpectExec(`(?s)UPDATE accounts SET extra = .*- 'model_rate_limits', updated_at = NOW\(\)`).
		WithArgs(int64(41)).WillReturnResult(sqlmock.NewResult(0, 1))
	mock.ExpectExec(`INSERT INTO scheduler_outbox`).WillReturnResult(sqlmock.NewResult(1, 1))
	require.NoError(t, repo.ClearMistralQuotaState(context.Background(), 41))
	require.NoError(t, mock.ExpectationsWereMet())
}
