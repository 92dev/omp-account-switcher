/**
 * `/accounts` — pick which stored OAuth account this session uses for a provider.
 *
 * omp already stores several OAuth credentials per provider (`auth_credentials`
 * rows, one per email/org/project) and routes each session to one of them via
 * the auth store's session-sticky selection. The built-in `/session pin` can
 * only re-pin the *current model's* provider and prints a bare numbered list.
 * This command covers every provider that has stored accounts, drives the
 * choice through the interactive selector, and annotates each account with its
 * last recorded quota usage so "which account has headroom" is answerable at
 * the moment of switching.
 *
 * `/accounts info` shows every stored OAuth account across all providers, with
 * session-active accounts marked and recorded quota usage alongside each row.
 * The view is read-only and remains available while streaming.
 *
 * The pin holds until the pinned account really fails. `sessions.pin` alone is
 * only a preference: core skips a pinned account that carries a usage block
 * (set by a 429, or by a usage report that reads a window as spent), serves
 * from a sibling, and records that sibling as the session's account, dropping
 * the pin for good. So pinning clears the account's blocks and pairs the pin
 * with `sessions.restrict`, which removes every other account from selection,
 * rotation, and fallback.
 *
 * A restricted session cannot fail over, so core answers a usage limit on the
 * pinned account by waiting out the reset, switching to a fallback model, or
 * ending the turn. {@link releaseOnError} therefore lifts the lock as soon as a
 * reply from the pinned account ends in an error, before core records the
 * failure: a usage limit, policy denial, or auth failure then blocks the pinned
 * account and core moves the same turn to a sibling. Once core has settled the
 * failure, {@link settlePins} decides: no block on the pinned account and no
 * other account serving → lock again; blocked while another account is free →
 * stay on the account that took over until that one fails too; every other
 * account blocked → back to the pinned account.
 * The pin is recorded in the session file and re-applied on resume;
 * `/accounts unpin` drops it.
 *
 * Subagents follow the session's pin; core copies only the account preference
 * into a subagent, never the lock. A subagent spawned while the session holds a
 * pin takes it over ({@link HardPins.inherit}): locked if the parent is locked,
 * lifted if the parent has failed over. `/accounts` switching or unpinning
 * applies to every running subagent below the session as well
 * ({@link followPin}); each one's next request, such as its reply to an IRC
 * message, goes to the newly pinned account. From there each subagent settles
 * its pin by the same rules on its own: a failover in one session does not
 * move the others.
 *
 * A switch works while the agent runs. A request already in flight finishes on
 * the account it started on, and core attributes its failure to whichever
 * account the session has pinned by then, so a switch picked during a request
 * waits in the session's {@link SwitchQueue} until that request is settled.
 * The session's next request then uses the new account. Each subagent has its
 * own queue, so none waits for another session's request.
 *
 * A session an account pool restricts (`task.agentAccountPools`) takes a pin
 * on one of its pool's accounts and ignores one outside it. Lifting that lock,
 * on a failover or an unpin, puts the pool back, never all accounts.
 */

import type { SessionRestrictionLease, UsageHistoryEntry } from "@oh-my-pi/pi-ai";
import type {
	AuthStorage,
	ExtensionAPI,
	ExtensionCommandContext,
	ExtensionContext,
	OAuthAccountSummary,
} from "@oh-my-pi/pi-coding-agent";

/** How far back to look for a usage snapshot before calling an account "no data". */
const USAGE_LOOKBACK_MS = 24 * 60 * 60 * 1000;
/**
 * Limits of one account are written by one fetch, but providers report several
 * windows and a retry can straddle a minute boundary. Rows older than this
 * relative to the account's newest row belong to a previous snapshot and are
 * dropped so a stale window never gets rendered next to a fresh one.
 */
const USAGE_SNAPSHOT_SPREAD_MS = 15 * 60 * 1000;
/**
 * A live refresh is best-effort: `usage.reports` is per-credential cached
 * (5 min + jitter) so it is usually a no-op, but a cold cache means N provider
 * round-trips. Cap the wait and fall back to recorded history.
 */
const USAGE_REFRESH_TIMEOUT_MS = 2_500;
/** Windows rendered per account, most-used first. */
const USAGE_LIMIT_COLUMNS = 3;
/** Below this, a snapshot is "now" and its age is not worth a column. */
const USAGE_FRESH_AGE_MS = 60_000;

interface AccountUsage {
	/** Epoch ms of the snapshot these columns came from. */
	recordedAt: number;
	/** Rendered `"<window> <pct>%"` columns, most-used first. */
	columns: string[];
	/** Soonest future reset among the rendered windows. */
	resetsAt?: number;
}

interface Account extends OAuthAccountSummary {
	label: string;
	usage?: AccountUsage;
	/** This session's pin: `locked` while no other account may serve, `lifted` after the account failed. */
	pin?: "locked" | "lifted";
}

interface ProviderAccounts {
	provider: string;
	accounts: Account[];
}

/**
 * Base identifier plus the org/workspace that qualifies it. Two Anthropic
 * subscriptions can share one email and differ only by org, and that org is
 * the quota pool — dropping it would render two indistinguishable rows.
 */
function formatAccountLabel(account: OAuthAccountSummary): string {
	const base = accountName(account);
	const org = account.orgName || account.orgId;
	return org && org !== base ? `${base} (${org})` : base;
}

/** The account's own identifier, without the org that qualifies it. */
function accountName(account: OAuthAccountSummary): string {
	return account.email || account.accountId || account.projectId || account.enterpriseUrl || `credential #${account.credentialId}`;
}

/**
 * Rebuild the key `AuthStorage` records usage history under
 * (`#buildUsageCacheIdentity`): `oauth|account:<id>|email:<lower>|org:<id>|project:<id>|enterprise:<lower>`,
 * each segment present only when the credential carries it. Matching on the
 * whole key keeps same-email/different-org accounts apart, which a plain email
 * or accountId comparison cannot do.
 */
function usageIdentityKey(account: OAuthAccountSummary): string {
	const parts = ["oauth"];
	const accountId = account.accountId?.trim();
	if (accountId) parts.push(`account:${accountId}`);
	const email = account.email?.trim().toLowerCase();
	if (email) parts.push(`email:${email}`);
	const orgId = account.orgId?.trim();
	if (orgId) parts.push(`org:${orgId}`);
	const projectId = account.projectId?.trim();
	if (projectId) parts.push(`project:${projectId}`);
	const enterpriseUrl = account.enterpriseUrl?.trim().toLowerCase();
	if (enterpriseUrl) parts.push(`enterprise:${enterpriseUrl}`);
	return parts.join("|");
}

interface UsageIndex {
	/** accountKey -> limitId -> newest recorded row. */
	exact: Map<string, Map<string, UsageHistoryEntry>>;
	/** `account:<id>` / `email:<lower>` -> accountKey, for rows whose key shape we cannot rebuild. */
	aliases: Map<string, string>;
}

function buildUsageIndex(auth: AuthStorage, provider: string, now: number): UsageIndex {
	const index: UsageIndex = { exact: new Map(), aliases: new Map() };
	// Rows arrive oldest-first; a later row for the same window is simply newer.
	for (const entry of auth.usage.history({ provider, sinceMs: now - USAGE_LOOKBACK_MS })) {
		let limits = index.exact.get(entry.accountKey);
		if (!limits) {
			limits = new Map();
			index.exact.set(entry.accountKey, limits);
		}
		const previous = limits.get(entry.limitId);
		if (!previous || previous.recordedAt <= entry.recordedAt) limits.set(entry.limitId, entry);

		const accountId = entry.accountId?.trim().toLowerCase();
		if (accountId) index.aliases.set(`account:${accountId}`, entry.accountKey);
		const email = entry.email?.trim().toLowerCase();
		if (email && !index.aliases.has(`email:${email}`)) index.aliases.set(`email:${email}`, entry.accountKey);
	}
	return index;
}

function lookupUsageRows(index: UsageIndex, account: OAuthAccountSummary): Map<string, UsageHistoryEntry> | undefined {
	const exact = index.exact.get(usageIdentityKey(account));
	if (exact) return exact;
	// Fallback for keys we cannot reconstruct (secret-derived identities, or a
	// credential whose identity fields were filled in after the snapshot).
	// accountId first: it is unique, while an email can repeat across orgs.
	const accountId = account.accountId?.trim().toLowerCase();
	const byAccount = accountId ? index.aliases.get(`account:${accountId}`) : undefined;
	if (byAccount) return index.exact.get(byAccount);
	const email = account.email?.trim().toLowerCase();
	const byEmail = email ? index.aliases.get(`email:${email}`) : undefined;
	return byEmail ? index.exact.get(byEmail) : undefined;
}

/**
 * `anthropic:7d:fable` -> `7d:fable`, `openai-codex:spark:primary` -> `spark:primary`,
 * `google-antigravity:google:default:gemini-weekly` -> `google:gemini-weekly`.
 * Limit ids are the only per-window identifier that stays unique inside one
 * account (`windowLabel` collides: three antigravity meters are all "Weekly").
 */
function shortLimitId(provider: string, limitId: string): string {
	const tail = limitId.startsWith(`${provider}:`) ? limitId.slice(provider.length + 1) : limitId;
	const segments = tail.split(":").filter(segment => segment && segment !== "default");
	if (segments.length === 0) return tail;
	return segments.slice(-2).join(":");
}

function summarizeUsage(
	provider: string,
	rows: Map<string, UsageHistoryEntry> | undefined,
	now: number,
): AccountUsage | undefined {
	if (!rows || rows.size === 0) return undefined;
	const entries = [...rows.values()];
	const recordedAt = Math.max(...entries.map(entry => entry.recordedAt));
	const current = entries.filter(
		(entry): entry is UsageHistoryEntry & { usedFraction: number } =>
			entry.usedFraction !== undefined && entry.recordedAt >= recordedAt - USAGE_SNAPSHOT_SPREAD_MS,
	);
	if (current.length === 0) return undefined;
	current.sort((left, right) => right.usedFraction - left.usedFraction);
	const shown = current.slice(0, USAGE_LIMIT_COLUMNS);
	const resetsAt = shown
		.map(entry => entry.resetsAt)
		.filter((value): value is number => typeof value === "number" && value > now)
		.sort((left, right) => left - right)[0];
	return {
		recordedAt,
		columns: shown.map(entry => `${shortLimitId(provider, entry.limitId)} ${Math.round(entry.usedFraction * 100)}%`),
		resetsAt,
	};
}

function formatDuration(ms: number): string {
	const totalMinutes = Math.max(1, Math.round(ms / 60_000));
	const days = Math.floor(totalMinutes / 1440);
	const hours = Math.floor((totalMinutes % 1440) / 60);
	const minutes = totalMinutes % 60;
	if (days > 0) return hours > 0 ? `${days}d${hours}h` : `${days}d`;
	if (hours > 0) return minutes > 0 ? `${hours}h${minutes}m` : `${hours}h`;
	return `${minutes}m`;
}

/** One line of account detail: usage columns, soonest reset, snapshot age. */
function describeUsage(usage: AccountUsage | undefined, now: number): string {
	if (!usage) return "no usage data";
	const parts = [...usage.columns];
	if (usage.resetsAt) parts.push(`resets in ${formatDuration(usage.resetsAt - now)}`);
	const age = now - usage.recordedAt;
	if (age > USAGE_FRESH_AGE_MS) parts.push(`${formatDuration(age)} ago`);
	return parts.join(" · ");
}

/** `active` is the account serving now; the pin is the account the user chose. */
function describeAccount(account: Account, now: number): string {
	const parts = [describeUsage(account.usage, now)];
	if (account.pin) parts.unshift(account.pin === "locked" ? "pinned" : "pinned, failed over");
	if (account.active) parts.unshift("active");
	return parts.join(" · ");
}

/** Session entry recording a pin; `identityKey: null` records its removal. */
const HARD_PIN_ENTRY = "account-switcher:hard-pin";

interface HardPinEntry {
	provider: string;
	identityKey: string | null;
}

/** The key `sessions.restrict` names an account by; `null` when the credential carries no identity. */
function identityKeyOf(auth: AuthStorage, provider: string, credentialId: number): string | null {
	const entry = auth.credentials
		.snapshot()
		.credentials.find(candidate => candidate.provider === provider && candidate.id === credentialId);
	return entry?.identityKey ?? null;
}

/**
 * This process's pins. A pin names the account the user chose; while `lease`
 * is held the session is restricted to it. Restrictions live in the auth
 * store's memory, so a resumed session gets its pin back from the entries in
 * its session file ({@link restore}).
 */
class HardPins {
	/** `${sessionId}\0${provider}` -> pin. */
	#pins = new Map<string, { identityKey: string; lease?: SessionRestrictionLease; failoverAnnounced?: true }>();
	/**
	 * `${sessionId}\0${provider}` -> the account pool that restricted the
	 * session before its first lock. A lock replaces the pool's restriction, so
	 * lifting the lock installs the pool again under `lease`, which this
	 * session then owns and lifts when it ends.
	 */
	#pools = new Map<string, { identityKeys: string[]; lease?: SessionRestrictionLease }>();

	identityKey(provider: string, sessionId: string): string | undefined {
		return this.#pins.get(`${sessionId}\0${provider}`)?.identityKey;
	}

	isLocked(provider: string, sessionId: string): boolean {
		return this.#pins.get(`${sessionId}\0${provider}`)?.lease !== undefined;
	}

	providers(sessionId: string): string[] {
		const prefix = `${sessionId}\0`;
		return [...this.#pins.keys()].filter(key => key.startsWith(prefix)).map(key => key.slice(prefix.length));
	}

	/** True once per failover: the first call after the lock came off. */
	announceFailover(provider: string, sessionId: string): boolean {
		const pin = this.#pins.get(`${sessionId}\0${provider}`);
		if (!pin || pin.lease || pin.failoverAnnounced) return false;
		pin.failoverAnnounced = true;
		return true;
	}

	/** False when an account pool restricts the session to other accounts. */
	allows(provider: string, sessionId: string, identityKey: string | null): boolean {
		const pool = this.#pools.get(`${sessionId}\0${provider}`);
		return !pool || (identityKey !== null && pool.identityKeys.includes(identityKey));
	}

	/**
	 * Restrict the session to the account and clear the account's blocks, so
	 * that a block found on it later was set by a failure after this call.
	 * Returns false, changing nothing, for an account outside the session's pool.
	 */
	lock(auth: AuthStorage, provider: string, sessionId: string, identityKey: string): boolean {
		if (!this.#restrict(auth, provider, sessionId, identityKey)) return false;
		const target = auth.credentials
			.snapshot()
			.credentials.find(entry => entry.provider === provider && entry.identityKey === identityKey);
		if (target) clearBlocks(auth, target.id);
		return true;
	}

	/**
	 * Restrict the session to one account. The first time, a restriction this
	 * plugin did not install is the session's account pool: it is recorded so
	 * that lifting the lock restores it, and it bounds which account may be pinned.
	 */
	#restrict(auth: AuthStorage, provider: string, sessionId: string, identityKey: string): boolean {
		const key = `${sessionId}\0${provider}`;
		if (!this.#pins.get(key)?.lease && !this.#pools.has(key)) {
			const accounts = auth.credentials
				.snapshot()
				.credentials.filter(entry => entry.provider === provider && entry.credential.type === "oauth");
			const permitted = accounts.filter(entry => auth.sessions.permits(provider, sessionId, entry.id));
			if (permitted.length < accounts.length) {
				// Accounts the pool names but that are not logged in now cannot be read back, so they are not restored.
				const identityKeys = permitted.flatMap(entry => (entry.identityKey ? [entry.identityKey] : []));
				this.#pools.set(key, { identityKeys });
			}
		}
		if (!this.allows(provider, sessionId, identityKey)) return false;
		// `restrict` replaces an earlier restriction for the same provider and session.
		const lease = auth.sessions.restrict(provider, sessionId, [identityKey]);
		this.#pins.set(key, { identityKey, lease });
		return true;
	}

	/** Lift the restriction, back to the session's pool if it has one; with `keepPin` the session still remembers the account. */
	unlock(auth: AuthStorage, provider: string, sessionId: string, keepPin = false): void {
		const key = `${sessionId}\0${provider}`;
		const pin = this.#pins.get(key);
		if (!pin) return;
		if (pin.lease) {
			const pool = this.#pools.get(key);
			if (pool) pool.lease = auth.sessions.restrict(provider, sessionId, pool.identityKeys);
			else auth.sessions.unrestrict(provider, sessionId, pin.lease);
		}
		if (!keepPin) this.#pins.delete(key);
		else if (pin.lease) this.#pins.set(key, { identityKey: pin.identityKey });
	}

	/**
	 * Take the pins of the session that spawned this one, for providers this
	 * session has no pin for: a locked pin is locked here too, a lifted one is
	 * remembered without the lock. The parent's state is copied once; the two
	 * pins settle independently from here on.
	 */
	inherit(auth: AuthStorage, sessionId: string, parent: HardPins, parentSessionId: string): void {
		for (const provider of parent.providers(parentSessionId)) {
			const identityKey = parent.identityKey(provider, parentSessionId);
			if (identityKey === undefined || this.identityKey(provider, sessionId) !== undefined) continue;
			this.follow(auth, provider, sessionId, identityKey, parent.isLocked(provider, parentSessionId));
		}
	}

	/**
	 * Replace this session's pin for `provider` with the one a parent session
	 * holds; `null` drops it. `locked` restricts the session to the account and
	 * makes it the account the session's next request resolves. Returns whether
	 * the session now holds the pin. An account logged out since it was picked
	 * leaves the session's pin as it is.
	 */
	follow(auth: AuthStorage, provider: string, sessionId: string, identityKey: string | null, locked: boolean): boolean {
		if (identityKey === null) {
			this.unlock(auth, provider, sessionId);
			return false;
		}
		const pinned = auth.credentials
			.snapshot()
			.credentials.find(entry => entry.provider === provider && entry.identityKey === identityKey);
		if (pinned?.credential.type !== "oauth") return false;
		this.unlock(auth, provider, sessionId);
		// With the old lock gone, `permits` answers for the session's account pool, if any.
		if (!auth.sessions.permits(provider, sessionId, pinned.id)) return false;
		if (!locked) {
			this.#pins.set(`${sessionId}\0${provider}`, { identityKey });
			return true;
		}
		// No block clearing, unlike {@link lock}: the parent's lock already decided about them.
		this.#restrict(auth, provider, sessionId, identityKey);
		auth.sessions.pin(provider, sessionId, pinned.id);
		return true;
	}

	/** Lift every restriction this session holds; the auth store keeps restrictions until their owner lifts them. */
	release(auth: AuthStorage, sessionId: string): void {
		for (const provider of this.providers(sessionId)) this.unlock(auth, provider, sessionId);
		const prefix = `${sessionId}\0`;
		for (const [key, pool] of this.#pools) {
			if (!key.startsWith(prefix)) continue;
			if (pool.lease) auth.sessions.unrestrict(key.slice(prefix.length), sessionId, pool.lease);
			this.#pools.delete(key);
		}
	}

	/** Re-apply the pins recorded in the session file. The last entry per provider wins. */
	restore(ctx: ExtensionContext): void {
		const auth = ctx.modelRegistry.authStorage;
		const sessionId = ctx.sessionManager.getSessionId();
		const recorded = new Map<string, string | null>();
		for (const entry of ctx.sessionManager.getEntries()) {
			if (entry.type !== "custom" || entry.customType !== HARD_PIN_ENTRY) continue;
			const data = entry.data as HardPinEntry | undefined;
			if (data?.provider) recorded.set(data.provider, data.identityKey ?? null);
		}
		if (recorded.size === 0) return;
		const stored = auth.credentials.snapshot().credentials;
		for (const [provider, identityKey] of recorded) {
			if (identityKey === null || this.identityKey(provider, sessionId) === identityKey) continue;
			// Restricting to a logged-out account would leave the provider with no usable account.
			if (!stored.some(entry => entry.provider === provider && entry.identityKey === identityKey)) {
				if (ctx.hasUI) {
					ctx.ui.notify(`${provider}: pinned account ${identityKey} is no longer stored; pin dropped.`, "warning");
				}
				continue;
			}
			this.lock(auth, provider, sessionId, identityKey);
		}
	}
}

function clearBlocks(auth: AuthStorage, credentialId: number): void {
	for (const block of auth.blocks.list([credentialId])) {
		auth.blocks.delete(block.credentialId, block.providerKey, block.blockScope);
	}
}

interface QueuedSwitch {
	/** The account to pin; `null` for one without an identity to lock on. */
	identityKey: string | null;
	/** Account name for the status line. */
	name: string;
	/** Runs once, with the context of the event that settled the request. */
	apply: (ctx: ExtensionContext) => void;
}

/**
 * One session's account switches that wait for its request in flight, at most
 * one per provider: a later pick replaces an earlier one.
 */
class SwitchQueue {
	/**
	 * Provider of the request in flight. Set until the reply has succeeded or
	 * core has recorded its failure; not set while tools run.
	 */
	#requestProvider: string | undefined;
	#queued = new Map<string, QueuedSwitch>();

	requestStarted(provider: string | undefined): void {
		this.#requestProvider = provider;
	}

	isBusy(provider: string): boolean {
		return this.#requestProvider === provider;
	}

	add(provider: string, entry: QueuedSwitch): void {
		this.#queued.set(provider, entry);
	}

	/** Drop the queued switch for `provider`, if any. */
	cancel(provider: string): void {
		this.#queued.delete(provider);
	}

	get(provider: string): QueuedSwitch | undefined {
		return this.#queued.get(provider);
	}

	entries(): [provider: string, entry: QueuedSwitch][] {
		return [...this.#queued];
	}

	/** The request in flight is settled: apply what waited for it. */
	requestSettled(ctx: ExtensionContext): void {
		this.#requestProvider = undefined;
		const entries = [...this.#queued.values()];
		this.#queued.clear();
		for (const entry of entries) entry.apply(ctx);
	}

	/** The session was replaced: its request and queued switches are gone with it. */
	reset(): void {
		this.#requestProvider = undefined;
		this.#queued.clear();
	}
}

interface LiveSession {
	sessionManager: ExtensionContext["sessionManager"];
	queue: SwitchQueue;
}

/**
 * Every live session in this process, by its pins. omp imports the plugin once
 * and runs its factory per session, subagents included, so this is how a
 * subagent finds the pins of the session that spawned it.
 */
const liveSessions = new Map<HardPins, LiveSession>();

/**
 * The live session that spawned this one: a subagent's session header names
 * the parent's session file. A parent without a session file (`--no-session`)
 * passes none, so its subagents start without its pins.
 */
function findParent(ctx: ExtensionContext): { pins: HardPins; queue: SwitchQueue; sessionId: string } | undefined {
	const parentFile = ctx.sessionManager.getHeader()?.parentSession;
	if (!parentFile) return undefined;
	for (const [pins, { sessionManager, queue }] of liveSessions) {
		if (sessionManager !== ctx.sessionManager && sessionManager.getSessionFile() === parentFile) {
			return { pins, queue, sessionId: sessionManager.getSessionId() };
		}
	}
	return undefined;
}

/**
 * Give every running subagent below `root`, at any depth, the pin picked for
 * `root` and `provider` (`null` after an unpin). A subagent with a request in
 * flight takes it once that request is settled; an unpin leaves the session on
 * its account, so it never has to wait. Returns how many take the pin.
 */
function followPin(
	auth: AuthStorage,
	root: ExtensionContext["sessionManager"],
	provider: string,
	identityKey: string | null,
	name = "",
): number {
	let followed = 0;
	const parents = [root];
	for (let parent = parents.pop(); parent; parent = parents.pop()) {
		const parentFile = parent.getSessionFile();
		if (!parentFile) continue;
		for (const [pins, { sessionManager, queue }] of liveSessions) {
			if (sessionManager === parent || sessionManager.getHeader()?.parentSession !== parentFile) continue;
			parents.push(sessionManager);
			const sessionId = sessionManager.getSessionId();
			queue.cancel(provider);
			if (identityKey !== null && queue.isBusy(provider)) {
				queue.add(provider, {
					identityKey,
					name,
					apply: () => void pins.follow(auth, provider, sessionId, identityKey, true),
				});
				if (pins.allows(provider, sessionId, identityKey)) followed += 1;
			} else if (pins.follow(auth, provider, sessionId, identityKey, true)) followed += 1;
		}
	}
	return followed;
}

/** Block scopes that hold a credential back from every request, whatever model it is for. */
const CREDENTIAL_WIDE_BLOCK_SCOPES = ["", "auth", "account-policy"];

/** Lock the session back onto its pinned account and make that account the session's explicit pin again. */
function relock(auth: AuthStorage, hardPins: HardPins, provider: string, sessionId: string, pinned: { id: number; identityKey: string }): void {
	hardPins.lock(auth, provider, sessionId, pinned.identityKey);
	auth.sessions.pin(provider, sessionId, pinned.id);
}

/**
 * A reply from `provider` ended in an error: lift the lock before core records
 * the failure. `assistant_message` runs inside the agent loop, ahead of the
 * turn's end, where core blocks a credential on a usage limit and switches the
 * turn to a sibling; a session still restricted there has no sibling to switch
 * to. A locked session can only have been served by the pinned account, so
 * the error is its error. {@link settlePins} locks again when the error left
 * the account unblocked.
 */
function releaseOnError(ctx: ExtensionContext, hardPins: HardPins, provider: string): void {
	const sessionId = ctx.sessionManager.getSessionId();
	if (hardPins.isLocked(provider, sessionId)) hardPins.unlock(ctx.modelRegistry.authStorage, provider, sessionId, true);
}

interface SettleRules {
	/**
	 * The pinned account's provider just reported a failed turn, so a block on a
	 * still-locked pinned account is that failure's: one {@link releaseOnError}
	 * did not see, such as a token refresh failing before the request. Off, such
	 * a block came from a usage report and the lock ignores it.
	 */
	liftBlocked: boolean;
	/**
	 * Core has finished recording the failure, so an unblocked pinned account
	 * really is unblocked and may be locked again, unless another account took
	 * over and still serves. Off before that point: the block may still be on
	 * its way, and locking now would take the sibling away from core again.
	 */
	relockHealthy: boolean;
}

/**
 * Apply the pin rules to every provider this session has pinned. Not only the
 * current model's provider: a failed turn may already have moved to a fallback
 * model on another provider by the time core reports it.
 */
function settlePins(ctx: ExtensionContext, hardPins: HardPins, rules: SettleRules): void {
	const sessionId = ctx.sessionManager.getSessionId();
	for (const provider of hardPins.providers(sessionId)) settlePin(ctx, hardPins, provider, sessionId, rules);
}

function settlePin(ctx: ExtensionContext, hardPins: HardPins, provider: string, sessionId: string, rules: SettleRules): void {
	const auth = ctx.modelRegistry.authStorage;
	const identityKey = hardPins.identityKey(provider, sessionId);
	if (identityKey === undefined) return;
	const locked = hardPins.isLocked(provider, sessionId);
	const stored = auth.credentials
		.snapshot()
		.credentials.find(entry => entry.provider === provider && entry.identityKey === identityKey);
	if (!stored) {
		// Logged out or disabled: a lock on it leaves the provider no account to serve from.
		if (locked) {
			hardPins.unlock(auth, provider, sessionId, true);
			if (ctx.hasUI) ctx.ui.notify(`${provider}: pinned account is no longer stored; omp may use the other accounts.`, "warning");
		}
		return;
	}
	const pinned = { id: stored.id, identityKey };
	const pinnedBlocks = auth.blocks.list([pinned.id]);
	if (pinnedBlocks.length === 0) {
		if (!locked && rules.relockHealthy && !servedElsewhere(auth, provider, sessionId, pinned.id)) {
			relock(auth, hardPins, provider, sessionId, pinned);
		}
		return;
	}
	if (locked && !rules.liftBlocked) return;

	// A sibling counts as blocked by a block that would hold it back from the
	// request the pinned account failed: an account-wide block, or one in a
	// scope the pinned account is blocked in. A Fable cap on a sibling says
	// nothing about its Opus quota.
	const scopes = new Set([...CREDENTIAL_WIDE_BLOCK_SCOPES, ...pinnedBlocks.map(block => block.blockScope)]);
	// Only accounts the session's pool admits can take over.
	const others = auth.oauth
		.accounts(provider, sessionId)
		.map(account => account.credentialId)
		.filter(
			credentialId =>
				credentialId !== pinned.id && hardPins.allows(provider, sessionId, identityKeyOf(auth, provider, credentialId)),
		);
	const blocked = new Set(
		auth.blocks
			.list(others)
			.filter(block => scopes.has(block.blockScope))
			.map(block => block.credentialId),
	);
	if (others.every(credentialId => blocked.has(credentialId))) {
		// Nothing left to fail over to: serve the account the user chose.
		relock(auth, hardPins, provider, sessionId, pinned);
		if (!locked && others.length > 0 && ctx.hasUI) {
			ctx.ui.notify(`${provider}: every other account is blocked too; back on the pinned account.`, "warning");
		}
		return;
	}
	if (locked) hardPins.unlock(auth, provider, sessionId, true);
	if (hardPins.announceFailover(provider, sessionId) && ctx.hasUI) {
		ctx.ui.notify(`${provider}: pinned account hit a limit or auth error; omp stays on the account that takes over.`, "warning");
	}
}

/**
 * Another account took over from the pinned one and has not failed since. A
 * pinned account whose block expired does not take the session back from it:
 * that would throw away the prompt cache the new account built up. Once the
 * account serving fails as well, the recovered pinned account is next.
 */
function servedElsewhere(auth: AuthStorage, provider: string, sessionId: string, pinnedId: number): boolean {
	const active = auth.oauth.accounts(provider, sessionId).find(account => account.active);
	return active !== undefined && active.credentialId !== pinnedId && auth.blocks.list([active.credentialId]).length === 0;
}

/**
 * A lifted pin whose account served a turn again has recovered: lock it, which
 * also clears the block its failure left, so that block cannot move the
 * session once the other accounts' blocks expire.
 */
function handleProviderSuccess(ctx: ExtensionContext, hardPins: HardPins, provider: string): void {
	const auth = ctx.modelRegistry.authStorage;
	const sessionId = ctx.sessionManager.getSessionId();
	const identityKey = hardPins.identityKey(provider, sessionId);
	if (identityKey === undefined || hardPins.isLocked(provider, sessionId)) return;
	const active = auth.oauth.accounts(provider, sessionId).find(account => account.active);
	if (!active || identityKeyOf(auth, provider, active.credentialId) !== identityKey) return;
	relock(auth, hardPins, provider, sessionId, { id: active.credentialId, identityKey });
}

/**
 * Every provider with at least one stored OAuth account, annotated with the
 * session's active account and each account's last recorded usage.
 */
function collectProviderAccounts(auth: AuthStorage, sessionId: string, hardPins: HardPins): ProviderAccounts[] {
	const identityKeys = new Map(auth.credentials.snapshot().credentials.map(entry => [entry.id, entry.identityKey]));
	const now = Date.now();
	const providers: ProviderAccounts[] = [];
	for (const provider of Object.keys(auth.credentials.all())) {
		const summaries = auth.oauth.accounts(provider, sessionId);
		if (summaries.length === 0) continue;
		const index = buildUsageIndex(auth, provider, now);
		providers.push({
			provider,
			accounts: summaries.map(summary => ({
				...summary,
				label: formatAccountLabel(summary),
				...(hardPins.identityKey(provider, sessionId) !== undefined &&
				hardPins.identityKey(provider, sessionId) === identityKeys.get(summary.credentialId)
					? { pin: hardPins.isLocked(provider, sessionId) ? ("locked" as const) : ("lifted" as const) }
					: {}),
				usage: summarizeUsage(provider, lookupUsageRows(index, summary), now),
			})),
		});
	}
	providers.sort((left, right) => left.provider.localeCompare(right.provider));
	return providers;
}

/**
 * Refresh provider quota reports before reading history. Recording fresh rows
 * is a side effect of the fetch, so this is what keeps the rendered snippets
 * current. Failures (offline, rate limited, no usage provider) are non-fatal:
 * the recorded history is still shown, with its age.
 */
async function refreshUsage(ctx: ExtensionCommandContext): Promise<void> {
	try {
		await ctx.modelRegistry.authStorage.usage.reports({
			baseUrlResolver: provider => ctx.modelRegistry.getProviderBaseUrl(provider),
			signal: AbortSignal.timeout(USAGE_REFRESH_TIMEOUT_MS),
		});
	} catch {
		// Recorded history is the fallback by design.
	}
}

/** Mirrors `/session pin` selector semantics: 1-based position, `active`, or an exact identity field. */
function matchAccounts(accounts: readonly Account[], selector: string): Account[] {
	const wanted = selector.trim().toLowerCase();
	if (!wanted) return [];
	if (wanted === "active") return accounts.filter(account => account.active);
	if (/^\d+$/.test(wanted)) {
		const match = accounts.find(account => account.position === Number(wanted) - 1);
		if (match) return [match];
	}
	return accounts.filter(account =>
		[account.label, account.email, account.accountId, account.projectId, account.enterpriseUrl, account.orgId, account.orgName].some(
			value => value?.trim().toLowerCase() === wanted,
		),
	);
}

/** Single-line feedback. `ui.notify` renders a status line, so it must stay one line. */
function notify(ctx: ExtensionContext, message: string, level: "info" | "warning" | "error" = "info"): void {
	if (ctx.hasUI) ctx.ui.notify(message, level);
	else process.stderr.write(`${message}\n`);
}

/**
 * Multi-line report. Only reachable without a UI (print/headless), where the
 * interactive selector does not exist and stderr is the sane channel — a
 * multi-line `ui.notify` would be squeezed into the TUI status line.
 */
function writeReport(providers: ProviderAccounts[], now: number): void {
	const lines: string[] = [];
	for (const entry of providers) {
		lines.push(entry.provider);
		for (const account of entry.accounts) {
			const marker = account.active ? "*" : " ";
			const marks = account.pin ? ` (${account.pin === "locked" ? "pinned" : "pinned, failed over"})` : "";
			lines.push(`  ${marker} ${account.position + 1}. ${account.label}${marks} — ${describeUsage(account.usage, now)}`);
		}
	}
	lines.push("", "Switch with: /accounts switch <provider> <number|email|active>");
	process.stderr.write(`${lines.join("\n")}\n`);
}

async function pickProvider(
	ctx: ExtensionCommandContext,
	providers: ProviderAccounts[],
): Promise<ProviderAccounts | undefined> {
	// One line per provider: the account-level usage belongs in the next
	// selector, and appending it here wraps the row.
	const options = providers.map(entry => {
		const active = entry.accounts.find(account => account.active);
		return {
			label: entry.provider,
			description: `${entry.accounts.length} account${entry.accounts.length === 1 ? "" : "s"} · ${
				active ? `active: ${active.label}` : "no account pinned yet"
			}`,
		};
	});
	const picked = await ctx.ui.select("Switch account for provider", options, {
		// The provider behind the current model is the likely target.
		initialIndex: Math.max(
			0,
			providers.findIndex(entry => entry.provider === ctx.model?.provider),
		),
	});
	return providers.find(entry => entry.provider === picked);
}

async function pickAccount(
	ctx: ExtensionCommandContext,
	target: ProviderAccounts,
	now: number,
): Promise<Account | undefined> {
	// Positions prefix the label so it stays unique (two credentials can share
	// an email) and so the selector reads like the `<number>` selector argument.
	const options = target.accounts.map(account => ({
		label: `${account.position + 1}. ${account.label}`,
		description: describeAccount(account, now),
	}));
	const picked = await ctx.ui.select(`${target.provider} account`, options, {
		initialIndex: Math.max(
			0,
			target.accounts.findIndex(account => account.active),
		),
	});
	if (!picked) return undefined;
	return target.accounts.find(account => `${account.position + 1}. ${account.label}` === picked);
}

async function showAccountInfo(ctx: ExtensionCommandContext, hardPins: HardPins): Promise<void> {
	const providers = collectProviderAccounts(
		ctx.modelRegistry.authStorage,
		ctx.sessionManager.getSessionId(),
		hardPins,
	);
	if (providers.length === 0) {
		notify(ctx, "No stored OAuth accounts. Add one with /login.", "warning");
		return;
	}

	const now = Date.now();
	if (!ctx.hasUI) {
		writeReport(providers, now);
		return;
	}

	// One read-only list spans every provider; selecting a row only closes it.
	await ctx.ui.select(
		"Accounts info (read-only; Enter/Esc to close)",
		providers.flatMap(entry =>
			entry.accounts.map(account => ({
				label: `${entry.provider} · ${account.position + 1}. ${account.label}`,
				description: describeAccount(account, now),
			})),
		),
	);
}

/**
 * `/accounts unpin [provider]`: drop this session's pin for one provider, or
 * for all of them, along with any switch still queued. Safe during a request:
 * the session stays on the account serving it, only the lock goes.
 */
function unpinAccounts(
	pi: ExtensionAPI,
	ctx: ExtensionCommandContext,
	hardPins: HardPins,
	queue: SwitchQueue,
	providerArg?: string,
): void {
	const auth = ctx.modelRegistry.authStorage;
	const sessionId = ctx.sessionManager.getSessionId();
	const pinned = [...new Set([...hardPins.providers(sessionId), ...queue.entries().map(([provider]) => provider)])];
	const targets = providerArg ? pinned.filter(provider => provider.toLowerCase() === providerArg.toLowerCase()) : pinned;
	if (targets.length === 0) {
		notify(ctx, providerArg ? `No pinned account for "${providerArg}" in this session.` : "No pinned accounts in this session.", "warning");
		return;
	}
	for (const provider of targets) {
		queue.cancel(provider);
		hardPins.unlock(auth, provider, sessionId);
		pi.appendEntry<HardPinEntry>(HARD_PIN_ENTRY, { provider, identityKey: null });
		followPin(auth, ctx.sessionManager, provider, null);
	}
	notify(ctx, `${targets.join(", ")}: unpinned, running subagents included; omp may switch accounts again.`);
}

/**
 * Lock and pin the account for this session, and record the pin in the session
 * file. Returns false, leaving the session as it was, when the account is no
 * longer stored or the session's account pool does not admit it.
 */
function applySwitch(
	pi: ExtensionAPI,
	ctx: ExtensionContext,
	hardPins: HardPins,
	provider: string,
	credentialId: number,
	identityKey: string | null,
): boolean {
	const auth = ctx.modelRegistry.authStorage;
	const sessionId = ctx.sessionManager.getSessionId();
	const stored = auth.credentials.snapshot().credentials;
	if (!stored.some(entry => entry.provider === provider && entry.id === credentialId)) return false;
	// Lock before pinning: a session locked to another account refuses a pin
	// outside its restriction.
	const previousKey = hardPins.identityKey(provider, sessionId);
	if (identityKey === null) hardPins.unlock(auth, provider, sessionId);
	else if (!hardPins.lock(auth, provider, sessionId, identityKey)) return false;
	if (!auth.sessions.pin(provider, sessionId, credentialId)) {
		if (previousKey !== undefined) hardPins.lock(auth, provider, sessionId, previousKey);
		else hardPins.unlock(auth, provider, sessionId);
		return false;
	}
	if (identityKey !== previousKey) pi.appendEntry<HardPinEntry>(HARD_PIN_ENTRY, { provider, identityKey });
	return true;
}

async function runAccountsCommand(
	args: string,
	ctx: ExtensionCommandContext,
	pi: ExtensionAPI,
	hardPins: HardPins,
	queue: SwitchQueue,
): Promise<void> {
	const tokens = args.trim().split(/\s+/).filter(Boolean);
	// Inspect the live session selection without resolving, refreshing, or
	// pinning credentials. Unlike switching, this is safe during a turn.
	if (tokens[0]?.toLowerCase() === "info") {
		if (tokens.length > 1) notify(ctx, "Usage: /accounts info", "warning");
		else await showAccountInfo(ctx, hardPins);
		return;
	}

	// `/accounts switch anthropic 2` and `/accounts anthropic 2` both work; the
	// verb is optional sugar so the documented spelling and the short one agree.
	if (tokens[0]?.toLowerCase() === "switch" || tokens[0]?.toLowerCase() === "list") tokens.shift();
	const [providerArg, selectorArg] = tokens;

	if (tokens[0]?.toLowerCase() === "unpin") {
		if (tokens.length > 2) notify(ctx, "Usage: /accounts unpin [provider]", "warning");
		else unpinAccounts(pi, ctx, hardPins, queue, tokens[1]);
		return;
	}

	const auth = ctx.modelRegistry.authStorage;
	// Pick up logins/logouts performed elsewhere since this session started.
	await auth.credentials.reload();
	await refreshUsage(ctx);

	const now = Date.now();
	const sessionId = ctx.sessionManager.getSessionId();
	const providers = collectProviderAccounts(auth, sessionId, hardPins);
	if (providers.length === 0) {
		notify(ctx, "No stored OAuth accounts. Add one with /login.", "warning");
		return;
	}

	let target = providerArg
		? providers.find(entry => entry.provider.toLowerCase() === providerArg.toLowerCase())
		: undefined;
	if (providerArg && !target) {
		notify(
			ctx,
			`No stored OAuth accounts for "${providerArg}". Providers: ${providers.map(entry => entry.provider).join(", ")}.`,
			"warning",
		);
		return;
	}
	if (!target) {
		if (providers.length === 1) target = providers[0];
		else if (!ctx.hasUI) {
			writeReport(providers, now);
			return;
		} else {
			target = await pickProvider(ctx, providers);
			if (!target) return;
		}
	}
	if (!target) return;

	let chosen: Account | undefined;
	if (selectorArg) {
		const matches = matchAccounts(target.accounts, selectorArg);
		if (matches.length === 0) {
			notify(ctx, `No ${target.provider} account matches "${selectorArg}".`, "warning");
			return;
		}
		if (matches.length > 1) {
			notify(
				ctx,
				`"${selectorArg}" matches ${matches.length} ${target.provider} accounts: ${matches
					.map(account => `${account.position + 1}. ${account.label}`)
					.join(", ")}. Use the number.`,
				"warning",
			);
			return;
		}
		chosen = matches[0];
	} else if (!ctx.hasUI) {
		writeReport([target], now);
		return;
	} else {
		chosen = await pickAccount(ctx, target, now);
		if (!chosen) return;
	}
	if (!chosen) return;

	const { provider } = target;
	const { credentialId, label } = chosen;
	const identityKey = identityKeyOf(auth, provider, credentialId);
	const unavailable = `${label} is not available to pin for ${provider}; the account is unchanged.`;
	// Checked only now: a request may have started or ended during the refresh and the selectors.
	const queued = !ctx.isIdle() && queue.isBusy(provider);
	queue.cancel(provider);
	if (queued) {
		// Subagents may take the pin before this session does, and following a pin clears no blocks.
		clearBlocks(auth, credentialId);
		queue.add(provider, {
			identityKey,
			name: accountName(chosen),
			apply: settledCtx => {
				if (applySwitch(pi, settledCtx, hardPins, provider, credentialId, identityKey)) {
					notify(settledCtx, `${provider}: now on ${label}.`);
				} else notify(settledCtx, unavailable, "error");
			},
		});
	} else if (!applySwitch(pi, ctx, hardPins, provider, credentialId, identityKey)) {
		notify(ctx, unavailable, "error");
		return;
	}
	const subagents = followPin(auth, ctx.sessionManager, provider, identityKey, accountName(chosen));
	const subagentNote =
		subagents > 0 ? ` ${subagents} running subagent${subagents === 1 ? " switches" : "s switch"} too.` : "";
	if (queued) {
		notify(ctx, `${provider}: ${label} queued; the current response finishes first, the next request uses it.${subagentNote}`);
		return;
	}

	const modelProvider = ctx.model?.provider;
	const suffix =
		modelProvider && modelProvider !== target.provider
			? ` (current model runs on ${modelProvider}; takes effect when you switch to a ${target.provider} model)`
			: "";
	if (identityKey === null) {
		notify(
			ctx,
			`${target.provider}: pinned ${chosen.label}, but it has no account identity to lock on; omp may still switch away${suffix}.${subagentNote}`,
			"warning",
		);
		return;
	}
	notify(
		ctx,
		`${target.provider}: pinned ${chosen.label}; omp stays on it until it fails${suffix}.${subagentNote} /accounts unpin drops the pin.`,
	);
}

/** `ui.setStatus` key; omp renders it in the status line's `status` segment, or below the bar. */
const STATUS_KEY = "account-switcher";

/** `${sessionId}\0${provider}` pairs whose account was resolved ahead of the first request; once each. */
const resolvedAhead = new Set<string>();

/**
 * Status-line text: the account serving the current model's provider, marked
 * `pinned` when it is this session's pin and `failed over` when the pin's
 * account failed and another one serves. Empty for providers without OAuth
 * accounts. Extensions hear of no `/model` switch: the status follows one at
 * the next turn's start, before its request goes out.
 *
 * Before the session's first request no account is active yet: core picks one
 * when the request resolves its key, ranking the accounts by usage. Only that
 * resolution can tell which account it is, so it runs here ahead of time, in
 * the background, with the same model and session the request will use. It
 * records the account as the session's (automatic) choice, which the first
 * request then keeps, like any account it picked itself.
 */
function showActiveAccount(ctx: ExtensionContext, hardPins: HardPins, queue: SwitchQueue): void {
	if (!ctx.hasUI) return;
	const model = ctx.model;
	const auth = ctx.modelRegistry.authStorage;
	const sessionId = ctx.sessionManager.getSessionId();
	const accounts = model ? auth.oauth.accounts(model.provider, sessionId) : [];
	const active = accounts.find(account => account.active);
	if (!model || !active) {
		ctx.ui.setStatus(STATUS_KEY, undefined);
		const key = `${sessionId}\0${model?.provider}`;
		if (model && accounts.length > 0 && !resolvedAhead.has(key)) {
			// Once per session and provider: a resolution that leaves no account
			// active (an env or config key wins) must not retry on every refresh.
			resolvedAhead.add(key);
			void ctx.modelRegistry
				.getApiKeyWithCredentialForProvider(model.provider, sessionId, { modelId: model.id, baseUrl: model.baseUrl })
				.catch(() => undefined)
				.then(() => showActiveAccount(ctx, hardPins, queue));
		}
		return;
	}
	const pinKey = hardPins.identityKey(model.provider, sessionId);
	const mark =
		pinKey === undefined ? "" : identityKeyOf(auth, model.provider, active.credentialId) === pinKey ? " · pinned" : " · failed over";
	const next = queue.get(model.provider);
	ctx.ui.setStatus(STATUS_KEY, `${accountName(active)}${next ? ` → ${next.name} queued` : mark}`);
}

export default function accountSwitcher(pi: ExtensionAPI): void {
	pi.setLabel("Account Switcher");

	// Argument autocomplete is synchronous while the provider list comes from
	// the auth store, so it is snapshotted per session binding: on session
	// start and after each run (a `/login` between runs shows up next time).
	const hardPins = new HardPins();
	const queue = new SwitchQueue();
	let providerCompletions: string[] = [];
	const refreshProviderCompletions = (auth: AuthStorage): void => {
		providerCompletions = Object.keys(auth.credentials.all())
			.filter(provider => auth.oauth.accounts(provider).length > 0)
			.sort();
	};

	pi.registerCommand("accounts", {
		description: "Switch OAuth accounts, or show all accounts with /accounts info",
		getArgumentCompletions: argumentPrefix => {
			const prefix = argumentPrefix.trimStart();
			// Only complete the first argument; past it the selector is an
			// account number/email that autocomplete has nothing to add to.
			if (/\s/.test(prefix)) return null;
			const wanted = prefix.toLowerCase();
			const items = [
				{ value: "info", label: "info", description: "Show all providers' OAuth accounts, active selections, and usage" },
				{ value: "switch", label: "switch", description: "Pick a provider, then an account, and lock the session to it" },
				{ value: "unpin", label: "unpin", description: "Lift this session's account lock" },
				...providerCompletions.map(provider => ({
					value: provider,
					label: provider,
					description: "Switch this provider's account",
				})),
			].filter(item => item.value.toLowerCase().startsWith(wanted));
			return items.length > 0 ? items : null;
		},
		handler: async (args, ctx) => {
			try {
				await runAccountsCommand(args, ctx, pi, hardPins, queue);
			} finally {
				refreshProviderCompletions(ctx.modelRegistry.authStorage);
				showActiveAccount(ctx, hardPins, queue);
			}
		},
	});

	pi.on("session_start", (_event, ctx) => {
		const auth = ctx.modelRegistry.authStorage;
		refreshProviderCompletions(auth);
		hardPins.restore(ctx);
		const parent = findParent(ctx);
		if (parent) {
			const sessionId = ctx.sessionManager.getSessionId();
			hardPins.inherit(auth, sessionId, parent.pins, parent.sessionId);
			// No request here yet, so nothing to wait for.
			for (const [provider, { identityKey }] of parent.queue.entries()) {
				hardPins.follow(auth, provider, sessionId, identityKey, true);
			}
		}
		liveSessions.set(hardPins, { sessionManager: ctx.sessionManager, queue });
	});
	// A finished subagent's restrictions would otherwise stay in the auth store for the life of the process.
	pi.on("session_shutdown", (_event, ctx) => {
		liveSessions.delete(hardPins);
		queue.reset();
		hardPins.release(ctx.modelRegistry.authStorage, ctx.sessionManager.getSessionId());
	});
	// A switch, fork, or branch can land on another session id, whose pins are its own.
	const enterSession = (_event: unknown, ctx: ExtensionContext): void => {
		queue.reset();
		hardPins.restore(ctx);
	};
	pi.on("session_switch", enterSession);
	pi.on("session_branch", enterSession);
	pi.on("turn_start", (_event, ctx) => queue.requestStarted(ctx.model?.provider));
	// Core awaits this between the end of the reply and its tool calls, so a
	// queued switch is in place before the next request resolves its account.
	pi.on("assistant_message", (event, ctx) => {
		// Lift the lock while core decides how to recover from an error on the pinned
		// account; queued switches wait until it has recorded the error.
		if (event.message.stopReason === "error") releaseOnError(ctx, hardPins, event.message.provider);
		else {
			queue.requestSettled(ctx);
			showActiveAccount(ctx, hardPins, queue);
		}
	});
	pi.on("turn_end", (event, ctx) => {
		const message = event.message;
		if (message.role !== "assistant") return;
		// Reported before core records the failure: only lift, never lock again here.
		if (message.stopReason === "error") {
			settlePin(ctx, hardPins, message.provider, ctx.sessionManager.getSessionId(), {
				liftBlocked: true,
				relockHealthy: false,
			});
		} else if (message.stopReason !== "aborted") {
			handleProviderSuccess(ctx, hardPins, message.provider);
		}
	});
	// Reported once core has recorded any failure and chosen how to recover.
	const settled: SettleRules = { liftBlocked: false, relockHealthy: true };
	const settleRequest = (_event: unknown, ctx: ExtensionContext): void => {
		settlePins(ctx, hardPins, settled);
		queue.requestSettled(ctx);
	};
	pi.on("auto_retry_start", settleRequest);
	pi.on("auto_retry_end", (_event, ctx) => settlePins(ctx, hardPins, settled));
	pi.on("agent_end", settleRequest);
	// Registered last so each refresh sees what the handlers above just changed.
	const refreshStatus = (_event: unknown, ctx: ExtensionContext): void => showActiveAccount(ctx, hardPins, queue);
	pi.on("session_start", refreshStatus);
	pi.on("session_switch", refreshStatus);
	pi.on("session_branch", refreshStatus);
	// A retry fallback moved the turn to another model, possibly on another provider.
	pi.on("retry_fallback_applied", refreshStatus);
	pi.on("turn_start", refreshStatus);
	pi.on("turn_end", refreshStatus);
	pi.on("auto_retry_start", refreshStatus);
	pi.on("auto_retry_end", refreshStatus);
	pi.on("agent_end", refreshStatus);
}
