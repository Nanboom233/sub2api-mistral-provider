//go:build unit

// sub2api-package: backend/internal/repository
package repository

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"strings"
	"testing"
	"time"

	"entgo.io/ent/dialect"
	entsql "entgo.io/ent/dialect/sql"
	"github.com/DATA-DOG/go-sqlmock"
	dbent "github.com/Wei-Shaw/sub2api/ent"
	"github.com/Wei-Shaw/sub2api/internal/service"
	"github.com/Wei-Shaw/sub2api/migrations"
	"github.com/stretchr/testify/require"
)

func newMistralProxyRepoMock(t *testing.T) (*proxyRepository, *dbent.Client, sqlmock.Sqlmock) {
	t.Helper()
	repo, client, mock := newMistralRepoMock(t)
	return newProxyRepositoryWithSQL(client, repo.sql), client, mock
}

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

const mistralRepoExtra = `{"allow_api_fallback":true,"mistral_usage_snapshot":{"updated_at":"2026-12-01T00:00:00Z","vibe":{"used_percent":90}},"mistral_vibe_used_percent":1,` +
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
	require.Equal(t, extra[service.MistralUsageSnapshotKey], projected.Extra[service.MistralUsageSnapshotKey])
	require.NotContains(t, projected.Extra, "mistral_vibe_used_percent")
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
	require.NotContains(t, other.Extra, service.MistralUsageSnapshotKey)
}

func TestMistralQuotaSnapshotPersistence(t *testing.T) {
	selectLocked := `(?s)SELECT platform, type, credentials, proxy_id,.*jsonb_typeof\(extra -> 'mistral_usage_snapshot'\).*FROM accounts.*FOR NO KEY UPDATE`
	lockedRow := func(credentials string) *sqlmock.Rows {
		return sqlmock.NewRows([]string{"platform", "type", "credentials", "proxy_id", "snapshot"}).
			AddRow(service.PlatformMistral, service.AccountTypeAPIKey, credentials, nil, `{"vibe":{"initial_budget":12},"api":{"reset_at":"old","payg_enabled":true}}`)
	}
	account := mistralRepoAccount()
	snapshot := service.MistralQuotaSnapshot{
		ConnectionKey:    service.MistralQuotaConnectionKey(account),
		ObservedAt:       time.Now(),
		Updates:          map[string]map[string]any{"vibe": {"used_percent": 12.5}, "api": {"reset_at": nil, "payg_enabled": false, "initial_budget": 0.0}},
		RecoveredWallets: []string{"vibe"},
	}

	t.Run("writes snapshot and outbox", func(t *testing.T) {
		repo, _, mock := newMistralRepoMock(t)
		mock.ExpectBegin()
		mock.ExpectQuery(selectLocked).WithArgs(account.ID).WillReturnRows(lockedRow(`{"account_mode":"vibe_http","api_key":"key-a"}`))
		mock.ExpectExec(`(?s)UPDATE accounts\s+SET extra = .*\$4::text\[\].*jsonb_set\(CASE WHEN jsonb_typeof\(extra\).*mistral_usage_snapshot.*\$2::jsonb.*extra #>> .*mistral_usage_snapshot,updated_at.*< \$3::timestamptz`).
			WithArgs(account.ID, `{"api":{"initial_budget":0,"payg_enabled":false},"updated_at":"`+snapshot.ObservedAt.UTC().Format(time.RFC3339Nano)+`","vibe":{"initial_budget":12,"used_percent":12.5}}`, snapshot.ObservedAt.UTC(), `{"mistral:vibe"}`).
			WillReturnResult(sqlmock.NewResult(0, 1))
		mock.ExpectExec(`INSERT INTO scheduler_outbox`).WillReturnResult(sqlmock.NewResult(1, 1))
		mock.ExpectCommit()
		saved, err := repo.UpdateMistralQuotaSnapshot(context.Background(), account, snapshot)
		require.NoError(t, err)
		require.Equal(t, map[string]any{"initial_budget": 0.0, "payg_enabled": false}, saved["api"])
		saved["vibe"].(map[string]any)["used_percent"] = 9
		require.Equal(t, 12.5, snapshot.Updates["vibe"]["used_percent"])
		require.NoError(t, mock.ExpectationsWereMet())
	})

	t.Run("rejects rotated key", func(t *testing.T) {
		repo, _, mock := newMistralRepoMock(t)
		mock.ExpectBegin()
		mock.ExpectQuery(selectLocked).WithArgs(account.ID).WillReturnRows(lockedRow(`{"account_mode":"vibe_http","api_key":"key-b"}`))
		mock.ExpectRollback()
		saved, err := repo.UpdateMistralQuotaSnapshot(context.Background(), account, snapshot)
		require.Nil(t, saved)
		require.ErrorIs(t, err, service.ErrMistralQuotaSnapshotStale)
		require.NoError(t, mock.ExpectationsWereMet())
	})

	t.Run("rejects older observation", func(t *testing.T) {
		repo, _, mock := newMistralRepoMock(t)
		mock.ExpectBegin()
		mock.ExpectQuery(selectLocked).WithArgs(account.ID).WillReturnRows(lockedRow(`{"account_mode":"vibe_http","api_key":"key-a"}`))
		mock.ExpectExec(`UPDATE accounts`).WillReturnResult(sqlmock.NewResult(0, 0))
		mock.ExpectRollback()
		saved, err := repo.UpdateMistralQuotaSnapshot(context.Background(), account, snapshot)
		require.Nil(t, saved)
		require.ErrorIs(t, err, service.ErrMistralQuotaSnapshotStale)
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
		extra := map[string]any{service.MistralUsageSnapshotKey: map[string]any{"vibe": map[string]any{"used_percent": 1.0}}, "model_rate_limits": map[string]any{}, "note": "kept"}
		require.NoError(t, mergeLockedMistralExtra(context.Background(), client, mistralRepoAccount(), identityUnchanged, proxyUnchanged, extra))
		require.NoError(t, mock.ExpectationsWereMet())
		return extra
	}

	same := run(t, false, true, `{"api_key":"key-a","account_mode":"vibe_http","unrelated":"x"}`)
	require.Equal(t, 90.0, same[service.MistralUsageSnapshotKey].(map[string]any)["vibe"].(map[string]any)["used_percent"])
	require.Equal(t, "kept", same["note"])
	require.Contains(t, same["model_rate_limits"], "mistral:vibe")

	for name, changed := range map[string]map[string]any{
		"key rotated":   run(t, false, true, `{"api_key":"key-old","account_mode":"vibe_http"}`),
		"proxy changed": run(t, false, false, `{"api_key":"key-a","account_mode":"vibe_http"}`),
	} {
		require.NotContains(t, changed, "mistral_vibe_used_percent", name)
		require.NotContains(t, changed, service.MistralUsageSnapshotKey, name)
		holds := changed["model_rate_limits"].(map[string]any)
		require.NotContains(t, holds, "mistral:vibe", name)
		require.Contains(t, holds, "gpt-5", name)
	}
}

func TestMistralCleanupSQLHooks(t *testing.T) {
	cleanup := mistralQuotaCleanupSQL("extra")
	require.Contains(t, cleanup, "jsonb_typeof(_raw.e) = 'object'")
	require.Contains(t, cleanup, "jsonb_typeof(_c.c -> 'model_rate_limits') = 'object'")
	require.Contains(t, cleanup, "'mistral_usage_snapshot'")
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

	var credLogs []string
	credDB := sql.OpenDB(timingFakeConnector{conn: newTimingFakeConn()})
	t.Cleanup(func() { _ = credDB.Close() })
	credDriver := dialect.DebugWithContext(entsql.OpenDB(dialect.Postgres, credDB), func(_ context.Context, v ...any) {
		credLogs = append(credLogs, fmt.Sprint(v...))
	})
	credClient := dbent.NewClient(dbent.Driver(credDriver))
	t.Cleanup(func() { _ = credClient.Close() })
	credRepo := newAccountRepositoryWithSQL(credClient, credDB, nil)
	require.NoError(t, credRepo.UpdateCredentials(context.Background(), 41, map[string]any{"api_key": "key-b"}))
	joinedLogs := strings.Join(credLogs, "\n")
	require.Regexp(t, regexp.MustCompile(`(?s)WHEN platform = 'mistral'\s+AND type = 'apikey'.*WHEN type = 'apikey'`), joinedLogs)
	require.Contains(t, joinedLogs, "INSERT INTO scheduler_outbox")

	repo, _, mock := newMistralRepoMock(t)
	mock.ExpectExec(`(?s)UPDATE accounts SET extra = .*- 'model_rate_limits', updated_at = NOW\(\)`).
		WithArgs(int64(41)).WillReturnResult(sqlmock.NewResult(0, 1))
	mock.ExpectExec(`INSERT INTO scheduler_outbox`).WillReturnResult(sqlmock.NewResult(1, 1))
	require.NoError(t, repo.ClearMistralQuotaState(context.Background(), 41))
	require.NoError(t, mock.ExpectationsWereMet())
}

func TestMistralProxyInvalidationAndExpiryCleanup(t *testing.T) {
	mistralExpiryExecSQL := `UPDATE accounts SET extra = \(SELECT CASE WHEN _h\.h = '\{\}'::jsonb.*WHERE proxy_id = \$1 AND platform = 'mistral' AND type = 'apikey' AND deleted_at IS NULL AND \(extra \? 'mistral_usage_snapshot'.*\)`
	mistralReturningSQL := mistralExpiryExecSQL + " RETURNING id"
	expireProxySQL := `(?s)UPDATE proxies SET status=\$1, updated_at=NOW\(\)\s+WHERE id=\$2`

	t.Run("return the affected IDs and close the result", func(t *testing.T) {
		_, client, mock := newMistralProxyRepoMock(t)
		mock.ExpectQuery(mistralReturningSQL).WithArgs(int64(10)).
			WillReturnRows(sqlmock.NewRows([]string{"id"}).AddRow(41).AddRow(42)).RowsWillBeClosed()

		ids, err := invalidateMistralProxyQuotaState(context.Background(), client, 10)
		require.NoError(t, err)
		require.Equal(t, []int64{41, 42}, ids)
		require.NoError(t, mock.ExpectationsWereMet())
	})

	now := time.Date(2026, 12, 20, 0, 0, 0, 0, time.UTC)
	exp := now.Add(-time.Minute)
	baseProxy := service.Proxy{ID: 10, Status: service.StatusActive, ExpiresAt: &exp, FallbackMode: "none"}

	t.Run("no-switch expiry invokes Mistral invalidation before upstream snapshot invalidation", func(t *testing.T) {
		repo, _, mock := newMistralProxyRepoMock(t)
		boom := errors.New("no-switch mistral cleanup failed")
		mock.ExpectBegin()
		mock.ExpectExec(expireProxySQL).
			WithArgs(service.StatusExpired, int64(10), service.StatusActive, now, baseProxy.ExpiresAt, baseProxy.FallbackMode, baseProxy.BackupProxyID).
			WillReturnResult(sqlmock.NewResult(0, 1))
		mock.ExpectQuery(mistralReturningSQL).WithArgs(int64(10)).
			WillReturnRows(sqlmock.NewRows([]string{"id"}).AddRow(41).RowError(0, boom)).RowsWillBeClosed()
		mock.ExpectRollback()
		ids, err := repo.sweepOneExpiredProxy(context.Background(), baseProxy, now, nil, false)
		require.ErrorIs(t, err, boom)
		require.Nil(t, ids)
		require.NoError(t, mock.ExpectationsWereMet())
	})

	t.Run("null-target expiry cleans Mistral rows before clearing proxy_id", func(t *testing.T) {
		repo, client, mock := newMistralProxyRepoMock(t)
		mock.ExpectExec(expireProxySQL).WillReturnResult(sqlmock.NewResult(0, 1))
		mock.ExpectExec(mistralExpiryExecSQL).WithArgs(int64(10)).WillReturnResult(sqlmock.NewResult(0, 1))
		mock.ExpectQuery(`(?s)UPDATE accounts SET proxy_id=NULL, proxy_fallback_origin_id=COALESCE`).
			WithArgs(int64(10)).
			WillReturnRows(sqlmock.NewRows([]string{"id"})).RowsWillBeClosed()

		ids, err := repo.sweepOneExpiredProxyOnExec(context.Background(), client, baseProxy, now, nil, true)
		require.NoError(t, err)
		require.Empty(t, ids)
		require.NoError(t, mock.ExpectationsWereMet())
	})

	t.Run("replacement-proxy expiry cleans Mistral rows before switching proxy_id", func(t *testing.T) {
		repo, client, mock := newMistralProxyRepoMock(t)
		replacement := int64(25)
		snap := baseProxy
		snap.BackupProxyID = &replacement
		mock.ExpectExec(expireProxySQL).WillReturnResult(sqlmock.NewResult(0, 1))
		mock.ExpectExec(mistralExpiryExecSQL).WithArgs(int64(10)).WillReturnResult(sqlmock.NewResult(0, 1))
		mock.ExpectQuery(`(?s)UPDATE accounts SET proxy_id=\$2, proxy_fallback_origin_id=COALESCE`).
			WithArgs(int64(10), replacement).
			WillReturnRows(sqlmock.NewRows([]string{"id"})).RowsWillBeClosed()

		ids, err := repo.sweepOneExpiredProxyOnExec(context.Background(), client, snap, now, &replacement, true)
		require.NoError(t, err)
		require.Empty(t, ids)
		require.NoError(t, mock.ExpectationsWereMet())
	})

	t.Run("same-proxy target skips Mistral cleanup and failure aborts before switch", func(t *testing.T) {
		repo, client, mock := newMistralProxyRepoMock(t)
		sameID := int64(10)
		require.NoError(t, clearExpiredProxyMistralQuotaState(context.Background(), client, 10, &sameID))

		boom := errors.New("expiry mistral cleanup failed")
		mock.ExpectBegin()
		mock.ExpectExec(expireProxySQL).WillReturnResult(sqlmock.NewResult(0, 1))
		mock.ExpectExec(mistralExpiryExecSQL).WithArgs(int64(10)).WillReturnError(boom)
		mock.ExpectRollback()
		ids, err := repo.sweepOneExpiredProxy(context.Background(), baseProxy, now, nil, true)
		require.Nil(t, ids)
		require.ErrorIs(t, err, boom)
		require.NoError(t, mock.ExpectationsWereMet())
	})
}

func TestMistralChannelMonitorMigration253(t *testing.T) {
	content, err := migrations.FS.ReadFile("253_mistral_channel_monitor_provider.sql")
	require.NoError(t, err)
	var stripped strings.Builder
	for _, line := range strings.Split(string(content), "\n") {
		if idx := strings.Index(line, "--"); idx >= 0 {
			line = line[:idx]
		}
		stripped.WriteString(line)
		stripped.WriteByte('\n')
	}
	sqlText := strings.Join(strings.Fields(stripped.String()), " ")
	require.Contains(t, sqlText, "channel_monitors_provider_check")
	require.Contains(t, sqlText, "channel_monitor_request_templates_provider_check")
	require.Equal(t, 2, strings.Count(sqlText, "missing expected constraint"))
	require.Equal(t, 2, strings.Count(sqlText, "OR provider = ''mistral''"))
	require.NotContains(t, sqlText, "NOT VALID")
	require.NotRegexp(t, regexp.MustCompile(`(?i)\b(insert|update|delete|merge|truncate|copy|upsert)\b`), sqlText)
}
