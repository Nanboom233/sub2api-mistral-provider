import { flushPromises, mount, shallowMount, type VueWrapper } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import MistralAccountFields from '@/components/account/MistralAccountFields.vue'
import MistralQuotaCell from '@/components/account/MistralQuotaCell.vue'
import AccountUsageCell from '@/components/account/AccountUsageCell.vue'
import CNProviderQuotaCell from '@/components/account/CNProviderQuotaCell.vue'
import UsageProgressBar from '@/components/account/UsageProgressBar.vue'
import CreateAccountModal from '@/components/account/CreateAccountModal.vue'
import EditAccountModal from '@/components/account/EditAccountModal.vue'
import Toggle from '@/components/common/Toggle.vue'
import { applyMistralExtra } from '@/components/account/mistralAccount'
import { cnQuotaCellVisible, providerModeLabel, resolveProviderAccountMode } from '@/components/account/credentialsBuilder'
import { getModelsByPlatform, getPresetMappingsByPlatform } from '@/composables/useModelWhitelist'
import type { CNProviderQuotaProbeResult } from '@/api/admin/cnProviders'
import type { Account } from '@/types'

const { queryQuota, createAccount, updateAccount } = vi.hoisted(() => ({
  queryQuota: vi.fn(),
  createAccount: vi.fn(),
  updateAccount: vi.fn()
}))
vi.mock('@/api/admin', () => ({ adminAPI: {
  accounts: {
    create: createAccount,
    update: updateAccount,
    getAvailableModels: vi.fn().mockResolvedValue([]),
    probeUpstreamBilling: vi.fn().mockResolvedValue({}),
    checkMixedChannelRisk: vi.fn().mockResolvedValue({ has_risk: false })
  },
  cnProviders: { queryQuota, queryBalance: vi.fn().mockResolvedValue({ success: false }) },
  settings: {
    getSettings: vi.fn().mockResolvedValue({}),
    getWebSearchEmulationConfig: vi.fn().mockResolvedValue({ enabled: false, providers: [] })
  },
  tlsFingerprintProfiles: { list: vi.fn().mockResolvedValue([]) }
} }))
vi.mock('@/api/admin/accounts', () => ({ getAntigravityDefaultModelMapping: vi.fn().mockResolvedValue({}) }))
vi.mock('vue-i18n', async () => {
  const actual = await vi.importActual<typeof import('vue-i18n')>('vue-i18n')
  return { ...actual, useI18n: () => ({ t: (key: string) => key }) }
})

const dialogStub = { BaseDialog: { template: '<div><slot /><slot name="footer" /></div>' } }
const modalStubs = {
  ...dialogStub,
  ConfirmDialog: true,
  Select: true,
  Icon: true,
  PlatformIcon: true,
  ProxySelector: true,
  ProxyAdBanner: true,
  GroupSelector: true,
  ModelWhitelistSelector: true,
  QuotaLimitCard: true
}

let nextAccountID = 20000
function makeAccount(overrides: Partial<Account> = {}): Account {
  return {
    id: nextAccountID++,
    name: 'Mistral test',
    notes: '',
    platform: 'mistral',
    type: 'apikey',
    status: 'active',
    schedulable: true,
    concurrency: 1,
    priority: 1,
    rate_multiplier: 1,
    group_ids: [],
    expires_at: null,
    auto_pause_on_expired: false,
    proxy_id: null,
    credentials: { account_mode: 'vibe_http', base_url: 'https://api.mistral.ai/v1' },
    updated_at: '2026-12-01T00:00:00Z',
    extra: {
      mistral_vibe_used_percent: 10,
      mistral_vibe_initial_budget: 100,
      mistral_api_used_percent: 25,
      mistral_api_initial_budget: 100,
      mistral_usage_updated_at: new Date().toISOString()
    },
    ...overrides
  } as Account
}

function quotaResult(used: number, overrides: Partial<CNProviderQuotaProbeResult> = {}): CNProviderQuotaProbeResult {
  return {
    provider: 'mistral',
    success: true,
    credential_valid: true,
    persisted: true,
    fetched_at: Date.now(),
    tiers: [{ window: 'vibe' as never, used_percent: used }],
    ...overrides
  }
}

async function withWrapper<W extends VueWrapper>(wrapper: W, run: (w: W) => Promise<void>): Promise<void> {
  try {
    await run(wrapper)
  } finally {
    wrapper.unmount()
  }
}

const withQuota = (value: Account, run: (wrapper: VueWrapper) => Promise<void>) =>
  withWrapper(mount(MistralQuotaCell, { props: { account: value } }), run)
const probeButton = '[data-test="mistral-quota-probe"]'
const bars = (wrapper: VueWrapper) => wrapper.findAllComponents(UsageProgressBar).map((bar) => bar.props('utilization'))

beforeEach(() => {
  setActivePinia(createPinia())
  queryQuota.mockReset()
  createAccount.mockReset().mockResolvedValue({ id: 77, platform: 'mistral', type: 'apikey' })
  updateAccount.mockReset().mockResolvedValue({ id: 77, platform: 'mistral', type: 'apikey' })
  vi.useFakeTimers({ toFake: ['Date'] })
  vi.setSystemTime(new Date('2026-12-02T00:00:00Z'))
})
afterEach(() => {
  vi.useRealTimers()
})

describe('Mistral account form', () => {
  it('submits the fallback switch on create and edit, and omits it for PayG', async () => {
    await withWrapper(
      mount(CreateAccountModal, { props: { show: true, proxies: [], groups: [] }, global: { stubs: modalStubs } }),
      async create => {
        await create.get('[data-testid="platform-button-mistral"]').trigger('click')
        expect(create.text()).not.toContain('admin.accounts.baseUrlHint')
        await create.getComponent(MistralAccountFields).get('[role="switch"]').trigger('click')
        await create.get('form#create-account-form input[type="text"]').setValue('mistral')
        await create.get('form#create-account-form input[type="password"]').setValue('sk-mistral')
        await create.get('form#create-account-form').trigger('submit.prevent')
        await flushPromises()
        expect(createAccount.mock.calls[0]?.[0]?.extra).toEqual({ allow_api_fallback: true })

        createAccount.mockClear()
        await create.findAll('button').find(b => b.text().includes('admin.accounts.cnProviders.accountMode.payg'))!.trigger('click')
        await create.get('form#create-account-form').trigger('submit.prevent')
        await flushPromises()
        expect(createAccount.mock.calls[0]?.[0]?.credentials?.account_mode).toBe('payg')
        expect(createAccount.mock.calls[0]?.[0]?.extra).toBeUndefined()
      }
    )

    const legacy = makeAccount({
      credentials: { api_key: 'sk-existing', account_mode: 'vibe_http', api_protocol: 'anthropic', base_url: 'https://api.mistral.ai/v1' },
      extra: { allow_api_fallback: false, note: 'keep' }
    })
    await withWrapper(
      mount(EditAccountModal, { props: { show: true, account: legacy, proxies: [], groups: [] }, global: { stubs: modalStubs } }),
      async edit => {
        await flushPromises()
        await edit.getComponent(MistralAccountFields).get('[role="switch"]').trigger('click')
        await edit.get('form#edit-account-form').trigger('submit.prevent')
        await flushPromises()
        const payload = updateAccount.mock.calls[0]?.[1]
        expect(payload?.credentials?.api_protocol).toBe('chat_completions')
        expect(payload?.extra).toMatchObject({ allow_api_fallback: true, note: 'keep' })
      }
    )

    updateAccount.mockClear()
    const oauth = makeAccount({ type: 'oauth', credentials: {}, extra: { note: 'unchanged' } })
    await withWrapper(
      mount(EditAccountModal, { props: { show: true, account: oauth, proxies: [], groups: [] }, global: { stubs: modalStubs } }),
      async edit => {
        await flushPromises()
        expect(edit.findComponent(MistralAccountFields).exists()).toBe(false)
        await edit.get('form#edit-account-form').trigger('submit.prevent')
        await flushPromises()
        expect(updateAccount.mock.calls[0]?.[1]?.extra?.allow_api_fallback).toBeUndefined()
      }
    )
  })

  it('keeps the field component, extra helper, labels, and catalog small and Mistral-only', async () => {
    await withWrapper(mount(MistralAccountFields, { props: { mode: 'vibe_acp' } }), async wrapper => {
      expect(wrapper.findComponent(Toggle).exists()).toBe(true)
      await wrapper.get('[role="switch"]').trigger('click')
      expect(wrapper.emitted('update:modelValue')).toEqual([[true]])
      await wrapper.setProps({ mode: 'payg' })
      expect(wrapper.findComponent(Toggle).exists()).toBe(false)
    })

    const original = { note: 'keep' }
    expect(applyMistralExtra(original, 'vibe_acp', true, 'create')).toEqual({ note: 'keep', allow_api_fallback: true })
    expect(original).toEqual({ note: 'keep' })
    expect(applyMistralExtra(undefined, 'payg', true, 'create')).toBeUndefined()
    expect(applyMistralExtra({ allow_api_fallback: true }, 'payg', true, 'edit')).toEqual({ allow_api_fallback: false })
    expect(resolveProviderAccountMode('mistral', undefined)).toBe('vibe_http')
    expect(providerModeLabel('vibe_acp', (key: string) => key)).toBe('admin.accounts.mistral.vibeACP')

    const models = getModelsByPlatform('mistral')
    for (const kept of ['mistral-small-latest', 'codestral-mamba', 'open-mixtral-8x22b', 'pixtral-12b-2409', 'devstral-latest', 'mistral-large-4']) {
      expect(models).toContain(kept)
    }
    for (const foreign of ['deepseek-v4-1-flash-1017', 'zai-glm-latest', 'codestral-embed', 'mistral-ocr-latest']) {
      expect(models).not.toContain(foreign)
    }
    expect(getPresetMappingsByPlatform('mistral').map(({ from, to }) => [from, to])).toContainEqual(['gpt-5', 'mistral-large-latest'])
  })
})

describe('Mistral quota cell', () => {
  it('is visible only for official HTTPS API key accounts and shows the upstream placeholder otherwise', async () => {
    expect(cnQuotaCellVisible(makeAccount())).toBe(true)
    expect(cnQuotaCellVisible(makeAccount({ credentials: { account_mode: 'payg' } }))).toBe(true)
    for (const base of ['https://relay.example.com/v1', 'http://api.mistral.ai/v1', 'https://api.eu.mistral.ai/v1', 'invalid']) {
      expect(cnQuotaCellVisible(makeAccount({ credentials: { account_mode: 'vibe_http', base_url: base } })), base).toBe(false)
    }
    expect(cnQuotaCellVisible(makeAccount({ type: 'oauth' }))).toBe(false)

    await withQuota(makeAccount({ credentials: { account_mode: 'vibe_http', base_url: 'https://relay.example.com/v1' } }), async wrapper => {
      await flushPromises()
      expect(wrapper.text()).toBe('-')
      expect(queryQuota).not.toHaveBeenCalled()
    })
  })

  it('renders snapshot wallets, skips zero budgets, and keeps automatic failures silent with an auth backoff', async () => {
    await withQuota(makeAccount(), async wrapper => {
      await flushPromises()
      expect(bars(wrapper)).toEqual([10, 25])
      expect(queryQuota).not.toHaveBeenCalled()
    })

    const stale = makeAccount()
    stale.extra = { mistral_vibe_used_percent: 5, mistral_vibe_initial_budget: 0, mistral_api_used_percent: 25, mistral_api_initial_budget: 100 }
    queryQuota.mockResolvedValue(quotaResult(0, { success: false, status_code: 403, error: 'forbidden', tiers: [] }))
    await withQuota(stale, async wrapper => {
      await flushPromises()
      expect(bars(wrapper)).toEqual([25])
      expect(queryQuota).toHaveBeenCalledTimes(1)
      expect(wrapper.text()).not.toContain('forbidden')
      await wrapper.get(probeButton).trigger('click')
      await flushPromises()
      expect(wrapper.text()).toContain('forbidden')
    })
    await withQuota(stale, async () => { await flushPromises() })
    expect(queryQuota).toHaveBeenCalledTimes(2)
    vi.setSystemTime(Date.now() + 16 * 60 * 1000)
    await withQuota(stale, async () => { await flushPromises() })
    expect(queryQuota).toHaveBeenCalledTimes(3)
  })

  it('re-probes on connection or snapshot changes, keeps live bars on plain edits, and drops stale replies', async () => {
    const value = makeAccount()
    value.extra = {}
    queryQuota.mockResolvedValueOnce(quotaResult(33)).mockResolvedValueOnce(quotaResult(44))
    await withQuota(value, async wrapper => {
      await flushPromises()
      expect(bars(wrapper)).toEqual([33])
      await wrapper.setProps({ account: { ...value, name: 'renamed', updated_at: '2026-12-02T00:01:00Z' } })
      await flushPromises()
      expect(bars(wrapper)).toEqual([33])
      expect(queryQuota).toHaveBeenCalledTimes(1)
      await wrapper.setProps({ account: { ...value, credentials: { ...value.credentials, account_mode: 'vibe_acp' }, updated_at: '2026-12-02T00:02:00Z' } })
      await flushPromises()
      expect(queryQuota).toHaveBeenCalledTimes(2)
      expect(bars(wrapper)).toEqual([44])
    })

    let settle!: (value: CNProviderQuotaProbeResult) => void
    queryQuota.mockReset().mockReturnValueOnce(new Promise<CNProviderQuotaProbeResult>((resolve) => { settle = resolve }))
    const row = makeAccount()
    await withQuota(row, async wrapper => {
      await wrapper.get(probeButton).trigger('click')
      await wrapper.setProps({ account: { ...row, id: nextAccountID++ } })
      settle(quotaResult(99))
      await flushPromises()
      expect(bars(wrapper)).toEqual([10, 25])
    })

    let settleSameID!: (value: CNProviderQuotaProbeResult) => void
    queryQuota
      .mockReset()
      .mockReturnValueOnce(new Promise<CNProviderQuotaProbeResult>((resolve) => { settleSameID = resolve }))
      .mockResolvedValueOnce(quotaResult(66))
    const sameRow = makeAccount()
    await withQuota(sameRow, async wrapper => {
      await wrapper.get(probeButton).trigger('click')
      await wrapper.setProps({
        account: {
          ...sameRow,
          extra: {
            ...sameRow.extra,
            mistral_vibe_used_percent: 40,
            mistral_usage_updated_at: new Date().toISOString()
          }
        }
      })
      settleSameID(quotaResult(99))
      await flushPromises()
      expect(bars(wrapper)).toEqual([40, 25])
      expect(wrapper.get(probeButton).attributes('disabled')).toBeUndefined()
      await wrapper.get(probeButton).trigger('click')
      await flushPromises()
      expect(queryQuota).toHaveBeenCalledTimes(2)
      expect(bars(wrapper)).toEqual([66])
    })
  })

  it('mounts in AccountUsageCell for Mistral only and leaves the CN cell untouched for other platforms', async () => {
    await withWrapper(mount(AccountUsageCell, { props: { account: makeAccount() } }), async wrapper => {
      await flushPromises()
      expect(wrapper.findComponent(MistralQuotaCell).exists()).toBe(true)
      expect(wrapper.findComponent(CNProviderQuotaCell).exists()).toBe(false)
    })
    const kimi = makeAccount({ platform: 'kimi', credentials: { account_mode: 'coding' }, extra: {} })
    await withWrapper(shallowMount(AccountUsageCell, { props: { account: kimi } }), async wrapper => {
      await flushPromises()
      expect(wrapper.findComponent(MistralQuotaCell).exists()).toBe(false)
      expect(wrapper.findComponent(CNProviderQuotaCell).exists()).toBe(true)
    })
  })
})
