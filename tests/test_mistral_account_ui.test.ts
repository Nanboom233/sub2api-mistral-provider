import { flushPromises, mount, shallowMount, type VueWrapper } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { nextTick, reactive } from 'vue'
import MistralAccountFields from '@/components/account/MistralAccountFields.vue'
import MistralACPRuntimeField from '@/components/account/MistralACPRuntimeField.vue'
import MistralHoverTooltip from '@/components/account/MistralHoverTooltip.vue'
import MistralQuotaCell from '@/components/account/MistralQuotaCell.vue'
import AccountUsageCell from '@/components/account/AccountUsageCell.vue'
import CNProviderQuotaCell from '@/components/account/CNProviderQuotaCell.vue'
import UsageProgressBar from '@/components/account/UsageProgressBar.vue'
import CreateAccountModal from '@/components/account/CreateAccountModal.vue'
import EditAccountModal from '@/components/account/EditAccountModal.vue'
import MonitorFiltersBar from '@/components/admin/monitor/MonitorFiltersBar.vue'
import ChannelMonitorView from '@/views/admin/ChannelMonitorView.vue'
import MonitorFormDialog from '@/components/admin/monitor/MonitorFormDialog.vue'
import MonitorQuotaView from '@/components/common/MonitorQuotaView.vue'
import Toggle from '@/components/common/Toggle.vue'
import ProviderIcon from '@/components/user/monitor/ProviderIcon.vue'
import type { ChannelMonitor, MonitorQuotaSnapshot } from '@/api/admin/channelMonitor'
import type { MistralACPInstallStatus } from '@/api/admin/mistral'
import { cnQuotaCellVisible, providerModeLabel, resolveProviderAccountMode } from '@/components/account/credentialsBuilder'
import { useChannelMonitorFormat } from '@/composables/useChannelMonitorFormat'
import { getModelsByPlatform, getPresetMappingsByPlatform } from '@/composables/useModelWhitelist'
import { PROVIDER_MISTRAL, PROVIDERS, QUOTA_ONLY_PROVIDERS } from '@/constants/channelMonitor'
import type { CNProviderQuotaProbeResult } from '@/api/admin/cnProviders'
import type { Account, WindowStats } from '@/types'

vi.mock('@/utils/featureFlags', async importOriginal => ({
  ...await importOriginal<typeof import('@/utils/featureFlags')>(),
  isChannelMonitorV1Mode: () => true
}))

const { queryQuota, createAccount, updateAccount, getAccountUsage, getACPStatus, installACP, createMonitor, updateMonitor, listMonitors } = vi.hoisted(() => ({
  listMonitors: vi.fn(),
  queryQuota: vi.fn(),
  createAccount: vi.fn(),
  updateAccount: vi.fn(),
  getAccountUsage: vi.fn(),
  getACPStatus: vi.fn(),
  installACP: vi.fn(),
  createMonitor: vi.fn(),
  updateMonitor: vi.fn()
}))
vi.mock('@/api/admin', () => ({ adminAPI: {
  accounts: {
    create: createAccount,
    update: updateAccount,
    getUsage: getAccountUsage,
    list: vi.fn().mockResolvedValue({ items: [] }),
    getById: vi.fn().mockRejectedValue(new Error('missing')),
    getAvailableModels: vi.fn().mockResolvedValue([]),
    probeUpstreamBilling: vi.fn().mockResolvedValue({}),
    checkMixedChannelRisk: vi.fn().mockResolvedValue({ has_risk: false })
  },
  channelMonitor: {
    list: listMonitors,
    create: createMonitor,
    update: updateMonitor
  },
  channelMonitorTemplate: {
    list: vi.fn().mockResolvedValue({ items: [] })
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
  return { ...actual, useI18n: () => ({ t: (key: string, params?: { step?: string }) => params?.step ? `${key}: ${params.step}` : key, te: () => true }) }
})

function deferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>(done => { resolve = done })
  return { promise, resolve }
}

const clickButton = (wrapper: VueWrapper, label: string) =>
  wrapper.findAll('button').find(button => button.text().includes(label))!.trigger('click')
const listenerCount = (calls: unknown[][]) => calls.filter(([name]) => name === 'scroll' || name === 'resize').length
const bodyTip = () => document.body.querySelector('[role="tooltip"]')
const modalStubs = {
  BaseDialog: { template: '<div><slot /><slot name="footer" /></div>' },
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
      mistral_usage_snapshot: {
        vibe: { used_percent: 10, initial_budget: 100 },
        api: { used_percent: 25, initial_budget: 100 },
        updated_at: new Date().toISOString()
      }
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
  getAccountUsage.mockReset().mockResolvedValue({ updated_at: null, five_hour: null, seven_day: null, seven_day_sonnet: null, balance: 12 })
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
        await clickButton(create, 'admin.accounts.cnProviders.accountMode.payg')
        expect(create.findComponent(MistralAccountFields).exists()).toBe(false)
        expect(create.findComponent(MistralACPRuntimeField).exists()).toBe(false)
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
        expect(legacy.extra).toEqual({ allow_api_fallback: false, note: 'keep' })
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

  it('binds the fallback switch and keeps Mistral labels and catalog entries', async () => {
    await withWrapper(mount(MistralAccountFields), async wrapper => {
      expect(wrapper.findComponent(Toggle).exists()).toBe(true)
      await wrapper.get('[role="switch"]').trigger('click')
      expect(wrapper.emitted('update:modelValue')).toEqual([[true]])
    })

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

const acpStatus = (status: MistralACPInstallStatus['status'], progress = 0,
  extra: Partial<MistralACPInstallStatus> = {}): MistralACPInstallStatus => ({ status, progress, ...extra })
const openMistralVibeACP = async (wrapper: VueWrapper) => {
  await wrapper.get('[data-testid="platform-button-mistral"]').trigger('click')
  await wrapper.get('form#create-account-form input[type="text"]').setValue('mistral')
  await wrapper.get('form#create-account-form input[type="password"]').setValue('sk-mistral')
  await clickButton(wrapper, 'admin.accounts.mistral.vibeACP')
  await flushPromises()
}

describe('Mistral ACP runtime field', () => {
  it('checks, blocks submit, downloads once, polls, and unlocks when ready', async () => {
    const install = deferred<MistralACPInstallStatus>()
    installACP.mockReset().mockReturnValueOnce(install.promise)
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
        expect(field.getComponent(MistralHoverTooltip).props('text')).toBe('admin.accounts.mistral.acpInstallingHint')
        expect(field.emitted('update:blockReason')?.at(-1)).toEqual(['admin.accounts.mistral.acpInstallingSubmitHint'])
        vi.useFakeTimers()
        install.resolve(acpStatus('downloading', 30, { downloaded_bytes: 37958451, total_bytes: 98251571 }))
        await vi.advanceTimersByTimeAsync(0)
        // A known total ends the byte pair with one MB unit.
        expect(field.get('[data-testid="mistral-acp-progress"]').text()).toBe('30% · 36.2 / 93.7 MB')

        // The poll picks up the extraction, then the ready state.
        getACPStatus.mockResolvedValue(acpStatus('extracting', 85))
        await vi.advanceTimersByTimeAsync(500)
        expect(field.get('[data-testid="mistral-acp-status"]').text()).toBe('admin.accounts.mistral.acpStatusExtracting')
        expect(field.get('[data-testid="mistral-acp-progress"]').text()).toContain('85%')

        getACPStatus.mockResolvedValue(acpStatus('installing_glibc', 95, { step: '2/3' }))
        await vi.advanceTimersByTimeAsync(500)
        expect(field.get('[data-testid="mistral-acp-status"]').text()).toBe('admin.accounts.mistral.acpStatusInstallingGlibc: 2/3')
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
      vi.useFakeTimers()
      await wrapper.get('[data-testid="mistral-acp-download"]').trigger('click')
      await vi.advanceTimersByTimeAsync(2000)
      expect(getACPStatus).not.toHaveBeenCalled()
      expect(wrapper.get('[data-testid="mistral-acp-status"]').text()).toBe('admin.accounts.mistral.acpStatusReady')
      expect(wrapper.emitted('update:blockReason')?.at(-1)).toEqual([''])
    })
  })

  it('stops polling and clears the gate on unmount, even with a pending reply', async () => {
    vi.useFakeTimers()
    const late = deferred<MistralACPInstallStatus>()
    getACPStatus.mockReturnValueOnce(late.promise)
    const gate = vi.fn()
    await withWrapper(mount(MistralACPRuntimeField, { props: { 'onUpdate:blockReason': gate } }), async checking => {
      expect(checking.get('[data-testid="mistral-acp-status"]').text()).toBe('admin.accounts.mistral.acpStatusChecking')
      expect(checking.emitted('update:blockReason')).toEqual([['admin.accounts.mistral.acpCheckingHint']])
    })
    late.resolve(acpStatus('downloading', 20))
    await vi.advanceTimersByTimeAsync(1000)
    expect(gate.mock.calls).toEqual([['admin.accounts.mistral.acpCheckingHint'], ['']])
    expect(getACPStatus).toHaveBeenCalledTimes(1)

    getACPStatus.mockClear().mockResolvedValue(acpStatus('downloading', 10))
    await withWrapper(mount(MistralACPRuntimeField), async polling => {
      await vi.advanceTimersByTimeAsync(0)
      expect(polling.get('[data-testid="mistral-acp-progress"]').text()).toContain('10%')
    })
    await vi.advanceTimersByTimeAsync(2000)
    expect(getACPStatus).toHaveBeenCalledTimes(1)
  })

  it('stops polling once the status settles on not_installed or failed', async () => {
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
        await clickButton(edit, 'admin.accounts.cnProviders.accountMode.payg')
        await flushPromises()
        expect(edit.findComponent(MistralAccountFields).exists()).toBe(false)
        expect(edit.findComponent(MistralACPRuntimeField).exists()).toBe(false)
        expect(submit().attributes('disabled')).toBeUndefined()
        await edit.get('form#edit-account-form').trigger('submit.prevent')
        await flushPromises()
        expect(updateAccount).toHaveBeenCalledTimes(1)
        expect(updateAccount.mock.calls[0][1].extra).toMatchObject({ allow_api_fallback: false })

        await clickButton(edit, 'admin.accounts.mistral.vibeACP')
        await flushPromises()
        expect(submit().attributes('disabled')).toBeDefined()

        // Closing the modal clears the gate; reopening re-arms it until ready.
        const reopen = deferred<MistralACPInstallStatus>()
        getACPStatus.mockReturnValueOnce(reopen.promise)
        await edit.setProps({ show: false })
        expect(edit.findComponent(MistralACPRuntimeField).exists()).toBe(false)
        expect(submit().attributes('disabled')).toBeUndefined()
        await edit.setProps({ show: true })
        expect(edit.getComponent(MistralACPRuntimeField).text()).toContain('acpStatusChecking')
        expect(submit().attributes('disabled')).toBeDefined()

        // Switching to a different non-ACP account releases the gate and ignores a late reply.
        const paygAccount = makeAccount({ credentials: { api_key: 'sk-existing', account_mode: 'payg', base_url: 'https://api.mistral.ai/v1' } })
        await edit.setProps({ account: paygAccount })
        reopen.resolve(acpStatus('failed', 0, { error: 'late failure' }))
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
        const bodyTipText = () => bodyTip()?.textContent?.trim()
        expect(bodyTip()).toBeNull()
        expect(wrapper.attributes('title')).toBeUndefined()
        expect(wrapper.attributes('tabindex')).toBe('0')

        // Pointer hover shows and hides the teleported tooltip.
        await wrapper.trigger('mouseenter')
        expect(bodyTipText()).toBe('why')
        const tip = bodyTip()!
        expect(document.body.contains(tip)).toBe(true)
        expect(tip.getAttribute('role')).toBe('tooltip')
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
        const attached = listenerCount(add.mock.calls)
        await wrapper.setProps({ text: '' })
        await nextTick()
        expect(bodyTip()).toBeNull()
        expect(listenerCount(remove.mock.calls)).toBe(attached)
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
      })
      expect(bodyTip()).toBeNull()
      expect(listenerCount(remove.mock.calls)).toBe(2)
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
  beforeEach(() => {
    vi.useFakeTimers({ toFake: ['Date'] })
    vi.setSystemTime(new Date('2026-12-02T00:00:00Z'))
  })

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
    stale.extra = { mistral_usage_snapshot: { vibe: { used_percent: 5, initial_budget: 0 }, api: { used_percent: 25, initial_budget: 100 } } }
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

    const byId = deferred<CNProviderQuotaProbeResult>()
    queryQuota.mockReset().mockReturnValueOnce(byId.promise)
    const row = makeAccount()
    await withQuota(row, async wrapper => {
      await wrapper.get(probeButton).trigger('click')
      await wrapper.setProps({ account: { ...row, id: nextAccountID++ } })
      byId.resolve(quotaResult(99))
      await flushPromises()
      expect(bars(wrapper)).toEqual([10, 25])
    })

    const same = deferred<CNProviderQuotaProbeResult>()
    queryQuota.mockReset().mockReturnValueOnce(same.promise).mockResolvedValueOnce(quotaResult(66))
    const sameRow = makeAccount()
    await withQuota(sameRow, async wrapper => {
      await wrapper.get(probeButton).trigger('click')
      await wrapper.setProps({
        account: {
          ...sameRow,
          extra: {
            mistral_usage_snapshot: {
              vibe: { used_percent: 40 }, api: { used_percent: 25 }, updated_at: new Date().toISOString()
            }
          }
        }
      })
      expect(wrapper.get(probeButton).attributes('disabled')).toBeUndefined()
      same.resolve(quotaResult(99))
      await flushPromises()
      expect(bars(wrapper)).toEqual([40, 25])
      expect(wrapper.get(probeButton).attributes('disabled')).toBeUndefined()
      await wrapper.get(probeButton).trigger('click')
      await flushPromises()
      expect(queryQuota).toHaveBeenCalledTimes(2)
      expect(bars(wrapper)).toEqual([66])
    })
  })

  it('rejects a queued auth failure and probes once after a synchronous A-B-A change', async () => {
    const account = reactive(makeAccount({ extra: {} }))
    const original = account.credentials
    const first = deferred<CNProviderQuotaProbeResult>()
    queryQuota.mockReturnValueOnce(first.promise).mockResolvedValueOnce(quotaResult(66))
    await withQuota(account, async wrapper => {
      await flushPromises()
      expect(queryQuota).toHaveBeenCalledTimes(1)
      first.resolve(quotaResult(0, { success: false, status_code: 403, tiers: [] }))
      account.credentials = { ...original, api_protocol: 'responses' }
      account.credentials = original
      expect(queryQuota).toHaveBeenCalledTimes(1)
      await flushPromises()
      expect(queryQuota).toHaveBeenCalledTimes(2)
      expect(bars(wrapper)).toEqual([66])
      expect(wrapper.get(probeButton).attributes('disabled')).toBeUndefined()
    })
  })

  it('drops a pending result if only the protocol changes', async () => {
    const account = makeAccount()
    const reply = deferred<CNProviderQuotaProbeResult>()
    queryQuota.mockReturnValueOnce(reply.promise)
    await withQuota(account, async wrapper => {
      await wrapper.get(probeButton).trigger('click')
      await wrapper.setProps({ account: { ...account, credentials: { ...account.credentials, api_protocol: 'responses' } } })
      expect(wrapper.get(probeButton).attributes('disabled')).toBeUndefined()
      reply.resolve(quotaResult(99))
      await flushPromises()
      expect(bars(wrapper)).toEqual([10, 25])
    })
  })

  it('mounts in AccountUsageCell only when cnQuotaCellVisible holds and leaves relays and other platforms clean', async () => {
    await withWrapper(mount(AccountUsageCell, { props: { account: makeAccount() } }), async wrapper => {
      await flushPromises()
      expect(wrapper.findComponent(MistralQuotaCell).exists()).toBe(true)
      expect(wrapper.findComponent(CNProviderQuotaCell).exists()).toBe(false)
    })
    const relay = makeAccount({ credentials: { account_mode: 'vibe_http', base_url: 'https://relay.example.com/v1' } })
    await withWrapper(mount(AccountUsageCell, { props: { account: relay } }), async wrapper => {
      await flushPromises()
      expect(wrapper.findComponent(MistralQuotaCell).exists()).toBe(false)
      expect(wrapper.text()).toContain('-')
    })
    const kimi = makeAccount({ platform: 'kimi', credentials: { account_mode: 'coding' }, extra: {} })
    await withWrapper(shallowMount(AccountUsageCell, { props: { account: kimi } }), async wrapper => {
      await flushPromises()
      expect(wrapper.findComponent(MistralQuotaCell).exists()).toBe(false)
      expect(wrapper.findComponent(CNProviderQuotaCell).exists()).toBe(true)
    })
  })

  it('renders native todayStats pills and localized billing tooltips above MistralQuotaCell without fetching /usage', async () => {
    const pillRowTexts = (wrapper: VueWrapper) => {
      const accountPill = wrapper.get('span[title="usage.accountBilled"]').element
      return Array.from(accountPill.parentElement?.querySelectorAll('span') ?? []).map(el => el.textContent?.trim())
    }
    const dashPlaceholders = (wrapper: VueWrapper) =>
      Array.from(wrapper.element.querySelectorAll('div')).filter(el => el.children.length === 0 && el.textContent?.trim() === '-')

    const screenshotStats: WindowStats = {
      requests: 949,
      tokens: 122_200_000,
      cost: 45.07,
      standard_cost: 45.07,
      user_cost: 45.07
    }
    await withWrapper(
      mount(AccountUsageCell, { props: { account: makeAccount(), todayStats: screenshotStats } }),
      async wrapper => {
        await flushPromises()
        expect(pillRowTexts(wrapper)).toEqual(['949 req', '122.2M', 'A $45.07', 'U $45.07'])
        const accountBilled = wrapper.findAll('span[title="usage.accountBilled"]')
        const userBilled = wrapper.findAll('span[title="usage.userBilled"]')
        expect(accountBilled.map(node => node.text())).toEqual(['A $45.07'])
        expect(userBilled.map(node => node.text())).toEqual(['U $45.07'])
        const quotaRoot = wrapper.get('[data-test="mistral-quota"]').element
        expect(accountBilled[0].element.compareDocumentPosition(quotaRoot) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
        expect(bars(wrapper)).toEqual([10, 25])
        expect(wrapper.findComponent(CNProviderQuotaCell).exists()).toBe(false)
        expect(dashPlaceholders(wrapper)).toHaveLength(0)
        expect(getAccountUsage).not.toHaveBeenCalled()
      }
    )

    const zeroStats: WindowStats = { requests: 0, tokens: 0, cost: 0, standard_cost: 0, user_cost: 0 }
    await withWrapper(
      mount(AccountUsageCell, { props: { account: makeAccount(), todayStats: zeroStats } }),
      async wrapper => {
        await flushPromises()
        expect(pillRowTexts(wrapper)).toEqual(['0 req', '0', 'A $0.00', 'U $0.00'])
        expect(bars(wrapper)).toEqual([10, 25])
        expect(dashPlaceholders(wrapper)).toHaveLength(0)
        expect(getAccountUsage).not.toHaveBeenCalled()
      }
    )
  })

  it('renders todayStats pills for 0-tier PayG accounts, loading skeletons while fetching, and relay pills without MistralQuotaCell', async () => {
    const dashPlaceholders = (wrapper: VueWrapper) =>
      Array.from(wrapper.element.querySelectorAll('div')).filter(el => el.children.length === 0 && el.textContent?.trim() === '-')

    const payg = makeAccount({
      credentials: { account_mode: 'payg', base_url: 'https://api.mistral.ai/v1' },
      extra: {
        mistral_usage_snapshot: {
          vibe: { used_percent: 0, initial_budget: 0 },
          api: { used_percent: 0, initial_budget: 0 },
          updated_at: new Date().toISOString()
        }
      }
    })
    const paygStats: WindowStats = { requests: 18, tokens: 340_000, cost: 1.24, standard_cost: 1.24, user_cost: 1.49 }
    await withWrapper(
      mount(AccountUsageCell, { props: { account: payg, todayStats: paygStats } }),
      async wrapper => {
        await flushPromises()
        const accountPill = wrapper.get('span[title="usage.accountBilled"]')
        const rowSpans = Array.from(accountPill.element.parentElement?.querySelectorAll('span') ?? []).map(el => el.textContent?.trim())
        expect(rowSpans).toEqual(['18 req', '340.0K', 'A $1.24', 'U $1.49'])
        expect(accountPill.element.compareDocumentPosition(wrapper.get('[data-test="mistral-quota"]').element) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
        expect(bars(wrapper)).toEqual([])
        expect(wrapper.find(probeButton).exists()).toBe(true)
        expect(dashPlaceholders(wrapper)).toHaveLength(0)
        expect(getAccountUsage).not.toHaveBeenCalled()
      }
    )

    await withWrapper(
      mount(AccountUsageCell, { props: { account: makeAccount(), todayStats: null, todayStatsLoading: true } }),
      async wrapper => {
        await flushPromises()
        const pulses = wrapper.findAll('.animate-pulse')
        expect(pulses).toHaveLength(3)
        expect(pulses[0].element.compareDocumentPosition(wrapper.get('[data-test="mistral-quota"]').element) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
        expect(wrapper.find('span[title="usage.accountBilled"]').exists()).toBe(false)
        expect(wrapper.find('span[title="usage.userBilled"]').exists()).toBe(false)
        expect(bars(wrapper)).toEqual([10, 25])
        expect(dashPlaceholders(wrapper)).toHaveLength(0)
        expect(getAccountUsage).not.toHaveBeenCalled()
      }
    )

    const relay = makeAccount({ credentials: { account_mode: 'vibe_http', base_url: 'https://relay.example.com/v1' } })
    const relayStats: WindowStats = { requests: 7, tokens: 88_000, cost: 0.61, standard_cost: 0.61, user_cost: 0.61 }
    await withWrapper(
      mount(AccountUsageCell, { props: { account: relay, todayStats: relayStats } }),
      async wrapper => {
        await flushPromises()
        const accountPill = wrapper.get('span[title="usage.accountBilled"]')
        const rowSpans = Array.from(accountPill.element.parentElement?.querySelectorAll('span') ?? []).map(el => el.textContent?.trim())
        expect(rowSpans).toEqual(['7 req', '88.0K', 'A $0.61', 'U $0.61'])
        expect(wrapper.findComponent(MistralQuotaCell).exists()).toBe(false)
        expect(dashPlaceholders(wrapper)).toHaveLength(0)
        expect(getAccountUsage).not.toHaveBeenCalled()
      }
    )
  })

  it('renders todayStats pills only once when extra.quota_script is configured', async () => {
    const base = makeAccount()
    const scripted = makeAccount({
      extra: {
        ...base.extra,
        quota_script: 'return { balance: 12 }'
      }
    })
    const stats: WindowStats = { requests: 42, tokens: 1_500_000, cost: 3.2, standard_cost: 3.2, user_cost: 3.2 }
    await withWrapper(
      mount(AccountUsageCell, { props: { account: scripted, todayStats: stats } }),
      async wrapper => {
        await flushPromises()
        const accountPills = wrapper.findAll('span[title="usage.accountBilled"]')
        const userPills = wrapper.findAll('span[title="usage.userBilled"]')
        expect(accountPills.map(node => node.text())).toEqual(['A $3.20'])
        expect(userPills.map(node => node.text())).toEqual(['U $3.20'])
        expect(wrapper.findAll('span').filter(node => node.text().trim().startsWith('A $'))).toHaveLength(1)
        expect(wrapper.findAll('span').filter(node => node.text().trim().startsWith('U $'))).toHaveLength(1)
        const rowSpans = Array.from(accountPills[0].element.parentElement?.querySelectorAll('span') ?? []).map(el => el.textContent?.trim())
        expect(rowSpans).toEqual(['42 req', '1.5M', 'A $3.20', 'U $3.20'])
        expect(accountPills[0].element.compareDocumentPosition(wrapper.get('[data-test="mistral-quota"]').element) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
        expect(bars(wrapper)).toEqual([10, 25])
      }
    )
  })
})

describe('Mistral channel monitor UI', () => {
  it('registers Mistral as a quota-only monitor provider with an icon and label', async () => {
    expect(PROVIDERS).toContain(PROVIDER_MISTRAL)
    expect(QUOTA_ONLY_PROVIDERS).toContain(PROVIDER_MISTRAL)

    await withWrapper(mount(ProviderIcon, { props: { provider: PROVIDER_MISTRAL } }), async wrapper => {
      expect(wrapper.get('svg').attributes('aria-hidden')).toBe('true')
      await wrapper.setProps({ provider: 'fixture-unknown' })
      expect(wrapper.get('span').text()).not.toBe('')
    })

    const formatProbe = {
      template: '<span>{{ label }}</span>',
      setup() {
        const fmt = useChannelMonitorFormat()
        return { label: fmt.providerLabel(PROVIDER_MISTRAL) }
      }
    }
    await withWrapper(mount(formatProbe), async wrapper => {
      expect(wrapper.text()).toBe('monitorCommon.providers.mistral')
    })
  })

  it('commits the keyboard filter and reloads only Mistral rows', async () => {
    const rows = [{ name: 'Vibe monitor', provider: 'mistral' }, { name: 'Other monitor', provider: 'openai' }]
    listMonitors.mockImplementation(async ({ provider }) => {
      const items = rows.filter(row => !provider || row.provider === provider)
      return { items, total: items.length }
    })
    await withWrapper(mount(ChannelMonitorView, {
      attachTo: document.body,
      global: { stubs: {
        AppLayout: { template: '<div><slot /></div>' },
        TablePageLayout: { template: '<div><slot name="filters" /><slot name="table" /></div>' },
        DataTable: { props: ['data'], template: '<table><tbody><tr v-for="row in data" :key="row.name"><td>{{ row.name }}</td></tr></tbody></table>' },
        MonitorFormDialog: true, MonitorTemplateManagerDialog: true, MonitorRunResultDialog: true,
        MonitorSettingsPanel: true, ConfirmDialog: true, Pagination: true, Icon: true
      } }
    }), async wrapper => {
      await flushPromises()
      expect(wrapper.findAll('tr')).toHaveLength(2)
      const filters = wrapper.getComponent(MonitorFiltersBar)
      const trigger = filters.get('button[aria-expanded]')
      const button = trigger.element as HTMLButtonElement
      button.focus()
      await trigger.trigger('keydown', { key: 'ArrowDown' })
      await nextTick()
      const menu = document.querySelector<HTMLElement>('[role="listbox"]')!
      const options = Array.from(menu.querySelectorAll('[role="option"]'))
      expect(options).toHaveLength(13)
      const index = options.findIndex(option => option.textContent?.includes('monitorCommon.providers.mistral'))
      expect(index).toBeGreaterThan(0)
      for (let i = 0; i < index; i++) {
        menu.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true }))
      }
      await nextTick()
      menu.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }))
      await flushPromises()
      expect(trigger.attributes('aria-expanded')).toBe('false')
      expect(filters.props('provider')).toBe(PROVIDER_MISTRAL)
      expect(listMonitors).toHaveBeenLastCalledWith(expect.objectContaining({ provider: PROVIDER_MISTRAL }), expect.anything())
      expect(wrapper.findAll('tr').map(row => row.text())).toEqual(['Vibe monitor'])
    })
  })

  it('enforces quota-only check mode on Mistral, retains quota across quota-only switches, and restores probe on exit', async () => {
    createMonitor.mockReset().mockResolvedValue({})
    updateMonitor.mockReset().mockResolvedValue({})
    const dialogStubs = {
      BaseDialog: { props: ['show'], template: '<div v-if="show"><slot /><slot name="footer" /></div>' },
      Toggle: true,
      Select: true,
      ModelTagInput: true,
      MonitorKeyPickerDialog: true,
      MonitorAdvancedRequestConfig: true
    }

    await withWrapper(
      mount(MonitorFormDialog, { props: { show: true, monitor: null }, global: { stubs: dialogStubs } }),
      async wrapper => {
        await flushPromises()
        const mistralBtn = wrapper.get('[data-testid="monitor-provider-mistral"]')
        expect(mistralBtn.find('svg').exists()).toBe(true)
        await mistralBtn.trigger('click')
        await flushPromises()

        expect(wrapper.get('[data-testid="monitor-check-mode-quota"]').attributes('aria-pressed')).toBe('true')
        expect(wrapper.get('[data-testid="monitor-check-mode-probe"]').attributes('disabled')).toBeDefined()
        expect(wrapper.get('[data-testid="monitor-check-mode-quota_probe"]').attributes('disabled')).toBeDefined()

        // Switching between two quota-only providers (mistral <-> antigravity) keeps quota mode.
        await wrapper.get('[data-testid="monitor-provider-antigravity"]').trigger('click')
        expect(wrapper.get('[data-testid="monitor-check-mode-quota"]').attributes('aria-pressed')).toBe('true')
        await mistralBtn.trigger('click')
        expect(wrapper.get('[data-testid="monitor-check-mode-quota"]').attributes('aria-pressed')).toBe('true')

        // Switching from mistral to probe-capable anthropic restores probe mode.
        await wrapper.get('[data-testid="monitor-provider-anthropic"]').trigger('click')
        expect(wrapper.get('[data-testid="monitor-check-mode-probe"]').attributes('aria-pressed')).toBe('true')
        expect(wrapper.get('[data-testid="monitor-check-mode-probe"]').attributes('disabled')).toBeUndefined()
      }
    )

    const existingMistral = {
      id: 88,
      name: 'Mistral Quota',
      provider: 'mistral',
      api_mode: 'chat_completions',
      endpoint: '',
      api_key_masked: '***',
      primary_model: 'quota',
      extra_models: [],
      group_name: '',
      enabled: true,
      interval_seconds: 60,
      jitter_seconds: 0,
      last_checked_at: null,
      created_by: 1,
      created_at: '2026-12-20T00:00:00Z',
      updated_at: '2026-12-20T00:00:00Z',
      primary_status: 'operational',
      primary_latency_ms: null,
      availability_7d: 100,
      extra_models_status: [],
      template_id: null,
      extra_headers: {},
      body_override_mode: 'off',
      body_override: null,
      check_mode: 'quota',
      account_id: 41
    } as ChannelMonitor

    await withWrapper(
      mount(MonitorFormDialog, { props: { show: true, monitor: existingMistral }, global: { stubs: dialogStubs } }),
      async wrapper => {
        await flushPromises()
        await wrapper.get('[data-testid="monitor-provider-anthropic"]').trigger('click')
        await flushPromises()
        expect((wrapper.get('[data-testid="monitor-primary-model"]').element as HTMLInputElement).value).toBe('')
      }
    )
  })

  it('renders localized no-budget and three-state PayG labels without percentage bars in MonitorQuotaView', async () => {
    const snapshot: MonitorQuotaSnapshot = {
      source: 'mistral_quota',
      success: true,
      fetched_at: '2026-12-20T00:00:00Z',
      tiers: [
        { window: 'vibe', used_percent: 35, reset_at: '2027-01-01T00:00:00Z' },
        { window: 'api', used_percent: 100, no_budget: true, payg_enabled: true },
        { window: 'vibe', used_percent: 100, no_budget: true, payg_enabled: false },
        { window: 'api', used_percent: 0, no_budget: true }
      ]
    }
    await withWrapper(mount(MonitorQuotaView, { props: { snapshot } }), async wrapper => {
      const rows = wrapper.findAll('[data-testid="monitor-quota-tier"]')
      expect(rows).toHaveLength(4)
      // Only the positive-budget tier renders a UsageProgressBar.
      expect(wrapper.findAllComponents(UsageProgressBar)).toHaveLength(1)
      expect(rows[0].text()).toContain('monitorCommon.quota.windows.vibe')
      expect(rows[0].text()).toContain('35%')
      expect(rows[1].text()).toContain('monitorCommon.quota.windows.api')
      expect(rows[1].text()).toContain('monitorCommon.quota.noBudget · monitorCommon.quota.paygOn')
      expect(rows[1].text()).not.toContain('100%')
      expect(rows[2].text()).toContain('monitorCommon.quota.noBudget · monitorCommon.quota.paygOff')
      expect(rows[3].text()).toContain('monitorCommon.quota.noBudget')
      expect(rows[3].text()).not.toContain('paygOn')
      expect(rows[3].text()).not.toContain('paygOff')
    })
  })

  it('wraps the full Mistral error and keeps the limit for other sources', async () => {
    const error = 'The linked account changed while the service checked both Mistral billing endpoints.'
    const snapshot = { source: 'mistral_quota', success: false, error, fetched_at: '2026-12-20T00:00:00Z' }
    await withWrapper(mount(MonitorQuotaView, { props: { snapshot } }), async wrapper => {
      const message = wrapper.get('[data-testid="monitor-quota-error"]')
      expect(message.text()).toBe(error)
      expect(message.attributes('title')).toBe(error)
      await wrapper.setProps({ snapshot: { ...snapshot, source: 'usage' } })
      expect(message.attributes('title')).toBe(error)
      expect(message.text()).toBe(error.slice(0, 48) + '…')
    })
  })
})
