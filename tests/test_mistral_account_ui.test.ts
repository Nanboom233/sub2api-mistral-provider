import { flushPromises, mount, shallowMount, type VueWrapper } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { nextTick } from 'vue'
import MistralAccountFields from '@/components/account/MistralAccountFields.vue'
import MistralACPRuntimeField from '@/components/account/MistralACPRuntimeField.vue'
import MistralHoverTooltip from '@/components/account/MistralHoverTooltip.vue'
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

const { queryQuota, createAccount, updateAccount, getACPStatus, installACP } = vi.hoisted(() => ({
  queryQuota: vi.fn(),
  createAccount: vi.fn(),
  updateAccount: vi.fn(),
  getACPStatus: vi.fn(),
  installACP: vi.fn()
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
  mistral: { getACPStatus, installACP },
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
  getACPStatus.mockReset().mockResolvedValue(acpStatus('not_installed'))
  installACP.mockReset().mockResolvedValue(acpStatus('downloading', 5))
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


const acpStatus = (status: string, progress = 0, extra: object = {}) => ({ status, version: '3.2.0', progress, ...extra })
const openMistralVibeACP = async (wrapper: VueWrapper) => {
  await wrapper.get('[data-testid="platform-button-mistral"]').trigger('click')
  await wrapper.get('form#create-account-form input[type="text"]').setValue('mistral')
  await wrapper.get('form#create-account-form input[type="password"]').setValue('sk-mistral')
  await wrapper.findAll('button').find(b => b.text().includes('admin.accounts.mistral.vibeACP'))!.trigger('click')
  await flushPromises()
}

describe('Mistral ACP runtime field', () => {
  it('checks, blocks submit, downloads once, polls, and unlocks when ready', async () => {
    let resolveInstall!: (value: ReturnType<typeof acpStatus>) => void
    installACP.mockReset().mockReturnValueOnce(new Promise<ReturnType<typeof acpStatus>>((resolve) => { resolveInstall = resolve }))
    await withWrapper(
      mount(CreateAccountModal, { props: { show: true, proxies: [], groups: [] }, global: { stubs: modalStubs } }),
      async create => {
        await openMistralVibeACP(create)
        expect(createAccount).not.toHaveBeenCalled()
        const field = create.getComponent(MistralACPRuntimeField)
        // The field sits directly under the Account Type selector.
        const mode = create.get('[data-testid="generic-account-mode"]').element
        expect(mode.compareDocumentPosition(field.element) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
        expect(mode.nextElementSibling).toBe(field.element)
        const download = field.get('[data-testid="mistral-acp-download"]')
        expect(download.text()).toBe('admin.accounts.mistral.acpDownloadButton')
        expect(download.attributes('disabled')).toBeUndefined()
        const submit = create.get('button[data-tour="account-form-submit"]')
        expect(submit.attributes('disabled')).toBeDefined()
        expect(create.findAllComponents(MistralHoverTooltip).some(tip => tip.props('text') === 'admin.accounts.mistral.acpInstallRequiredHint')).toBe(true)
        await create.get('form#create-account-form').trigger('submit.prevent')
        expect(createAccount).not.toHaveBeenCalled()

        await download.trigger('click')
        await nextTick()
        // The second click is ignored while the install request is pending.
        await download.trigger('click')
        expect(installACP).toHaveBeenCalledTimes(1)
        expect(field.get('[data-testid="mistral-acp-download"]').text()).toBe('admin.accounts.mistral.acpDownloadingButton')
        expect(field.get('[data-testid="mistral-acp-download"]').attributes('disabled')).toBeDefined()
        // The suite fakes Date only. An installed fake clock is never
        // widened, so restore the real timers before the full fake clock.
        // The fake clock then drives one poll tick at a time, so each state
        // is observed before the next reply replaces it.
        vi.useRealTimers()
        vi.useFakeTimers()
        resolveInstall(acpStatus('downloading', 30, { downloaded_bytes: 37958451, total_bytes: 98251571 }))
        await vi.advanceTimersByTimeAsync(0)
        // A known total ends the byte pair with one MB unit.
        expect(field.get('[data-testid="mistral-acp-progress"]').text()).toBe('30% · 36.2 / 93.7 MB')

        // The poll picks up the extraction, then the ready state.
        getACPStatus.mockResolvedValue(acpStatus('extracting', 85))
        await vi.advanceTimersByTimeAsync(500)
        expect(field.get('[data-testid="mistral-acp-status"]').text()).toBe('admin.accounts.mistral.acpStatusExtracting')
        expect(field.get('[data-testid="mistral-acp-progress"]').text()).toContain('85%')

        getACPStatus.mockResolvedValue(acpStatus('ready', 100))
        await vi.advanceTimersByTimeAsync(500)
        expect(field.get('[data-testid="mistral-acp-status"]').text()).toBe('admin.accounts.mistral.acpStatusReady')
        expect(field.find('[data-testid="mistral-acp-download"]').exists()).toBe(false)
        expect(field.findComponent(MistralHoverTooltip).exists()).toBe(false)
        expect(create.get('button[data-tour="account-form-submit"]').attributes('disabled')).toBeUndefined()
        expect(create.findAllComponents(MistralHoverTooltip).every(tip => tip.props('text') === '')).toBe(true)
        await create.get('form#create-account-form').trigger('submit.prevent')
        await vi.advanceTimersByTimeAsync(0)
        expect(createAccount).toHaveBeenCalledTimes(1)
      }
    )
  })

  it('reports live bytes without a content length and clamps over-range progress', async () => {
    getACPStatus.mockResolvedValue(acpStatus('downloading', 0, { downloaded_bytes: 12 * 1024 * 1024, total_bytes: 0 }))
    await withWrapper(mount(MistralACPRuntimeField), async wrapper => {
      await flushPromises()
      const progress = wrapper.get('[data-testid="mistral-acp-progress"]').text()
      // An unknown release length still shows live bytes, not a frozen zero.
      expect(progress).toContain('12.0 MB')
      expect(progress).not.toContain('%')
    })
    getACPStatus.mockResolvedValue(acpStatus('downloading', 140, { downloaded_bytes: 0, total_bytes: 0 }))
    await withWrapper(mount(MistralACPRuntimeField), async wrapper => {
      await flushPromises()
      const progress = wrapper.get('[data-testid="mistral-acp-progress"]').text()
      expect(progress).toContain('100%')
      expect(progress).not.toContain('140')
    })
  })

  it('shows an amber alert on failure, retries, and schedules no poll on final reply', async () => {
    getACPStatus.mockResolvedValue(acpStatus('failed', 0, { error: 'network down' }))
    await withWrapper(mount(MistralACPRuntimeField), async wrapper => {
      await flushPromises()
      expect(wrapper.get('[role="alert"]').text()).toBe('network down')
      expect(wrapper.emitted('update:blockReason')?.at(-1)).toEqual(['network down'])
      expect(wrapper.get('[data-testid="mistral-acp-download"]').text()).toBe('admin.accounts.mistral.acpRetryButton')
      getACPStatus.mockClear()
      installACP.mockResolvedValue(acpStatus('ready', 100))
      vi.useRealTimers()
      vi.useFakeTimers()
      await wrapper.get('[data-testid="mistral-acp-download"]').trigger('click')
      await vi.advanceTimersByTimeAsync(2000)
      expect(getACPStatus).not.toHaveBeenCalled()
      expect(wrapper.get('[data-testid="mistral-acp-status"]').text()).toBe('admin.accounts.mistral.acpStatusReady')
      expect(wrapper.emitted('update:blockReason')?.at(-1)).toEqual([''])
    })
  })

  it('stops polling when inactive and rejects stale replies', async () => {
    let settle!: (value: ReturnType<typeof acpStatus>) => void
    getACPStatus.mockReset().mockReturnValueOnce(new Promise<ReturnType<typeof acpStatus>>((resolve) => { settle = resolve }))
    await withWrapper(mount(MistralACPRuntimeField, { props: { active: true } }), async wrapper => {
      await wrapper.setProps({ active: false })
      // The reply of the request that was sent before deactivation is stale.
      settle(acpStatus('ready', 100))
      await flushPromises()
      expect(wrapper.get('[data-testid="mistral-acp-status"]').text()).toBe('admin.accounts.mistral.acpStatusChecking')
      // An inactive field owns no gate, so its last reason is empty.
      expect(wrapper.emitted('update:blockReason')?.at(-1)).toEqual([''])

      getACPStatus.mockClear().mockResolvedValue(acpStatus('downloading', 10))
      await wrapper.setProps({ active: true })
      await flushPromises()
      expect(getACPStatus).toHaveBeenCalledTimes(1)
      expect(wrapper.get('[data-testid="mistral-acp-progress"]').text()).toContain('10%')
    })
  })

  it('stops polling once the status settles on not_installed or failed', async () => {
    vi.useRealTimers()
    vi.useFakeTimers()
    getACPStatus.mockResolvedValue(acpStatus('not_installed'))
    await withWrapper(mount(MistralACPRuntimeField), async wrapper => {
      await vi.advanceTimersByTimeAsync(0)
      expect(wrapper.get('[data-testid="mistral-acp-status"]').text()).toBe('admin.accounts.mistral.acpStatusNotInstalled')
      expect(getACPStatus).toHaveBeenCalledTimes(1)
      // A settled state arms no timer, so no further request is sent.
      await vi.advanceTimersByTimeAsync(2000)
      expect(getACPStatus).toHaveBeenCalledTimes(1)
    })

    getACPStatus.mockReset().mockResolvedValue(acpStatus('failed', 0, { error: 'boom' }))
    await withWrapper(mount(MistralACPRuntimeField), async wrapper => {
      await vi.advanceTimersByTimeAsync(0)
      expect(wrapper.get('[data-testid="mistral-acp-status"]').text()).toBe('admin.accounts.mistral.acpStatusFailed')
      expect(getACPStatus).toHaveBeenCalledTimes(1)
      await vi.advanceTimersByTimeAsync(2000)
      expect(getACPStatus).toHaveBeenCalledTimes(1)
    })
  })

  it('gates edit across active ACP refresh, non-ACP switch, close/reopen, and late replies', async () => {
    const acpAccount = makeAccount({ credentials: { api_key: 'sk-existing', account_mode: 'vibe_acp', base_url: 'https://api.mistral.ai/v1' } })
    getACPStatus.mockResolvedValue(acpStatus('not_installed'))
    await withWrapper(
      mount(EditAccountModal, { props: { show: true, account: acpAccount, proxies: [], groups: [] }, global: { stubs: modalStubs } }),
      async edit => {
        await flushPromises()
        expect(edit.getComponent(MistralACPRuntimeField).exists()).toBe(true)
        const submit = () => edit.get('button[data-tour="account-form-submit"]')
        expect(submit().attributes('disabled')).toBeDefined()
        expect(edit.findAllComponents(MistralHoverTooltip).some(tip => tip.props('text') === 'admin.accounts.mistral.acpInstallRequiredHint')).toBe(true)

        // Active-to-active ACP refresh must keep Save blocked on click and form submit.
        await edit.setProps({ account: { ...acpAccount, name: 'Mistral ACP refreshed', updated_at: '2026-12-02T01:00:00Z' } })
        await flushPromises()
        expect(submit().attributes('disabled')).toBeDefined()
        await submit().trigger('click')
        await edit.get('form#edit-account-form').trigger('submit.prevent')
        await flushPromises()
        expect(updateAccount).not.toHaveBeenCalled()

        // Same-account mode click to PayG releases the gate; clicking Vibe ACP re-arms it.
        await edit.findAll('button').find(b => b.text().includes('admin.accounts.cnProviders.accountMode.payg'))!.trigger('click')
        await flushPromises()
        expect(edit.findComponent(MistralACPRuntimeField).exists()).toBe(false)
        expect(submit().attributes('disabled')).toBeUndefined()
        await edit.get('form#edit-account-form').trigger('submit.prevent')
        await flushPromises()
        expect(updateAccount).toHaveBeenCalledTimes(1)

        await edit.findAll('button').find(b => b.text().includes('admin.accounts.mistral.vibeACP'))!.trigger('click')
        await flushPromises()
        expect(submit().attributes('disabled')).toBeDefined()

        // Closing the modal clears the gate; reopening re-arms it until ready.
        let resolveReopen!: (value: ReturnType<typeof acpStatus>) => void
        getACPStatus.mockReturnValueOnce(new Promise<ReturnType<typeof acpStatus>>((resolve) => { resolveReopen = resolve }))
        await edit.setProps({ show: false })
        expect(submit().attributes('disabled')).toBeUndefined()
        await edit.setProps({ show: true })
        expect(submit().attributes('disabled')).toBeDefined()

        // Switching to a different non-ACP account releases the gate and ignores a late reply.
        const paygAccount = makeAccount({ credentials: { api_key: 'sk-existing', account_mode: 'payg', base_url: 'https://api.mistral.ai/v1' } })
        await edit.setProps({ account: paygAccount })
        resolveReopen(acpStatus('failed', 0, { error: 'late failure' }))
        await flushPromises()
        expect(edit.findComponent(MistralACPRuntimeField).exists()).toBe(false)
        expect(submit().attributes('disabled')).toBeUndefined()
        await edit.get('form#edit-account-form').trigger('submit.prevent')
        await flushPromises()
        expect(updateAccount).toHaveBeenCalledTimes(2)
      }
    )
  })

  it('teleports the tooltip to body on hover and focus, and never sets a native title', async () => {
    const add = vi.spyOn(window, 'addEventListener')
    const remove = vi.spyOn(window, 'removeEventListener')
    try {
      await withWrapper(mount(MistralHoverTooltip, { props: { text: 'why' }, slots: { default: '<button>go</button>' }, attachTo: document.body }), async wrapper => {
        const bodyTip = () => document.body.querySelector('[role="tooltip"]')
        const bodyTipText = () => bodyTip()?.textContent?.trim()
        expect(bodyTip()).toBeNull()
        expect(wrapper.attributes('title')).toBeUndefined()
        expect(wrapper.attributes('tabindex')).toBe('0')
        expect(wrapper.classes()).toEqual(['inline-flex'])

        // Pointer hover shows and hides the teleported tooltip.
        await wrapper.trigger('mouseenter')
        expect(bodyTipText()).toBe('why')
        expect(bodyTip()?.classList.contains('fixed')).toBe(true)
        expect(bodyTip()?.classList.contains('z-[99999]')).toBe(true)
        await wrapper.trigger('mouseleave')
        expect(bodyTip()).toBeNull()

        // Keyboard focus shows it, and focus that stays inside keeps it open.
        await wrapper.trigger('focusin')
        expect(bodyTipText()).toBe('why')
        await wrapper.trigger('focusout', { relatedTarget: wrapper.element.firstElementChild })
        expect(bodyTip()).not.toBeNull()
        await wrapper.trigger('focusout', { relatedTarget: null })
        expect(bodyTip()).toBeNull()

        // Clearing the text while hovered closes the tooltip and drops listeners.
        await wrapper.trigger('mouseenter')
        expect(bodyTip()).not.toBeNull()
        const attached = add.mock.calls.filter(call => call[0] === 'scroll' || call[0] === 'resize').length
        await wrapper.setProps({ text: '' })
        await nextTick()
        expect(bodyTip()).toBeNull()
        expect(remove.mock.calls.filter(call => call[0] === 'scroll' || call[0] === 'resize').length).toBe(attached)
        expect(wrapper.attributes('tabindex')).toBeUndefined()

        // A text that returns later does not reopen the tooltip without a new hover.
        await wrapper.setProps({ text: 'again' })
        await nextTick()
        expect(bodyTip()).toBeNull()
        await wrapper.trigger('mouseleave')

        // An unmount while open removes the teleported node and the listeners.
        await wrapper.trigger('focusin')
        expect(bodyTip()).not.toBeNull()
        add.mockClear()
        remove.mockClear()
        wrapper.unmount()
        expect(bodyTip()).toBeNull()
        expect(remove.mock.calls.filter(call => call[0] === 'scroll' || call[0] === 'resize').length).toBe(2)
      })
    } finally {
      add.mockRestore()
      remove.mockRestore()
    }

    // An empty text never opens the tooltip, also not on hover or focus.
    await withWrapper(mount(MistralHoverTooltip, { props: { text: '' }, slots: { default: '<button>go</button>' }, attachTo: document.body }), async wrapper => {
      await wrapper.trigger('mouseenter')
      expect(document.body.querySelector('[role="tooltip"]')).toBeNull()
      await wrapper.trigger('focusin')
      expect(document.body.querySelector('[role="tooltip"]')).toBeNull()
    })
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
