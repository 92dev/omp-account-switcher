/**
 * `/accounts` switches picked while the agent runs, against real omp sessions:
 * only the model is scripted. Each model call records the account whose token
 * it was sent with.
 */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createMockModel, registerMockApi, type MockModel, type MockResponse } from "@oh-my-pi/pi-ai/providers/mock";
import {
	type AgentSession,
	AuthStorage,
	createAgentSession,
	ModelRegistry,
	SessionManager,
	Settings,
} from "@oh-my-pi/pi-coding-agent";
import { initializeExtensions } from "@oh-my-pi/pi-coding-agent/modes/runtime-init";
import accountSwitcher from "../src/index.ts";

const PROVIDER = "anthropic";
const LIMIT_MESSAGE = "429 usage_limit_reached: You have hit your usage limit";
/** Refused before any output: core retries on another account by itself. */
const LIMIT: MockResponse = { throw: LIMIT_MESSAGE };
/** Refused after output has begun: core records it by session, not by the token that was sent. */
const LATE_LIMIT: MockResponse = { content: ["partial"], stopReason: "error", errorMessage: LIMIT_MESSAGE };

interface Harness {
	session: AgentSession;
	/** Account name per model call, in order. */
	served: string[];
	/** Resolves once call number `n` (from 0) has reached the model. */
	reached: (n: number) => Promise<void>;
	/** Let call number `n` answer. */
	answer: (n: number, response: MockResponse) => void;
	/** Resolves once the `hold` tool is running. */
	toolRunning: Promise<void>;
	releaseTool: () => void;
}

let dir: string;
let auth: AuthStorage;
let sessions: AgentSession[];

registerMockApi();

beforeEach(async () => {
	dir = mkdtempSync(join(tmpdir(), "account-switch-"));
	sessions = [];
	auth = await AuthStorage.create(join(dir, "auth.db"), { usageProviderResolver: () => undefined });
	await auth.credentials.set(
		PROVIDER,
		["a", "b", "c"].map(name => ({
			type: "oauth" as const,
			access: `token-${name}`,
			refresh: `refresh-${name}`,
			expires: Date.now() + 86_400_000,
			email: `${name}@x.test`,
			accountId: `account-${name}`,
			orgId: `org-${name}`,
		})),
	);
});

afterEach(async () => {
	for (const session of sessions) await session.dispose();
	auth.close();
	rmSync(dir, { recursive: true, force: true });
});

async function start(parent?: AgentSession): Promise<Harness> {
	const served: string[] = [];
	const calls = Array.from({ length: 6 }, () => ({
		reached: Promise.withResolvers<void>(),
		answer: Promise.withResolvers<MockResponse>(),
	}));
	const model: MockModel = createMockModel({
		provider: PROVIDER,
		handler: async (_context, options) => {
			const call = calls[served.length]!;
			served.push(String(options?.apiKey).replace("token-", ""));
			call.reached.resolve();
			const aborted = Promise.withResolvers<MockResponse>();
			options?.signal?.addEventListener("abort", () => aborted.resolve({ stopReason: "aborted" }));
			return Promise.race([call.answer.promise, aborted.promise]);
		},
	});
	const running = Promise.withResolvers<void>();
	const release = Promise.withResolvers<void>();
	const sessionManager = SessionManager.create(dir, join(dir, "sessions"));
	if (parent) await sessionManager.newSession({ parentSession: parent.sessionManager.getSessionFile() });
	const { session } = await createAgentSession({
		cwd: dir,
		agentDir: dir,
		authStorage: auth,
		modelRegistry: new ModelRegistry(auth, join(dir, "models.yml")),
		model,
		sessionManager,
		settings: Settings.isolated({ "retry.baseDelayMs": 1 }),
		extensions: [accountSwitcher],
		disableExtensionDiscovery: true,
		enableMCP: false,
		skills: [],
		rules: [],
		contextFiles: [],
		customTools: [
			{
				name: "hold",
				label: "hold",
				description: "Runs until released",
				parameters: { type: "object", properties: {} } as never,
				execute: async () => {
					running.resolve();
					await release.promise;
					return { content: [{ type: "text" as const, text: "ok" }] };
				},
			},
		],
	});
	sessions.push(session);
	await initializeExtensions(session, {
		reportSendError: (_action, error) => {
			throw error;
		},
		reportRuntimeError: error => {
			throw new Error(JSON.stringify(error));
		},
	});
	return {
		session,
		served,
		reached: n => calls[n]!.reached.promise,
		answer: (n, response) => calls[n]!.answer.resolve(response),
		toolRunning: running.promise,
		releaseTool: release.resolve,
	};
}

const HOLD: MockResponse = { content: [{ type: "toolCall", name: "hold", arguments: {} }] };
const DONE: MockResponse = { content: ["done"] };

const pick = (session: AgentSession, account: string) => session.prompt(`/accounts ${PROVIDER} ${account}@x.test`);

function active(session: AgentSession): string | undefined {
	return auth.oauth.accounts(PROVIDER, session.sessionId).find(account => account.active)?.email?.[0];
}

function blocked(): string[] {
	return auth.credentials
		.snapshot()
		.credentials.filter(entry => auth.blocks.list([entry.id]).length > 0)
		.map(entry => (entry.credential.type === "oauth" ? (entry.credential.email?.[0] ?? "?") : "?"));
}

function recordedPins(session: AgentSession): unknown[] {
	return session.sessionManager.getEntries().flatMap(entry => {
		if (entry.type !== "custom" || entry.customType !== "account-switcher:hard-pin") return [];
		const { data } = entry;
		return data && typeof data === "object" && "identityKey" in data ? [data.identityKey] : [];
	});
}

/** Start a run on account a and wait until its first request is in flight. */
async function running(parent?: AgentSession): Promise<Harness & { run: Promise<unknown> }> {
	const harness = await start(parent);
	await pick(harness.session, "a");
	const run = harness.session.prompt("go");
	await harness.reached(0);
	return { ...harness, run };
}

test("a pick during a response applies to the run's next request", async () => {
	const h = await running();
	await pick(h.session, "b");
	expect(active(h.session)).toBe("a");
	h.answer(0, HOLD);
	await h.toolRunning;
	expect(active(h.session)).toBe("b");
	h.releaseTool();
	await h.reached(1);
	h.answer(1, DONE);
	await h.run;
	expect(h.served).toEqual(["a", "b"]);
	expect(recordedPins(h.session)).toHaveLength(2);
});

test("a pick while a tool runs applies at once", async () => {
	const h = await running();
	h.answer(0, HOLD);
	await h.toolRunning;
	await pick(h.session, "b");
	expect(active(h.session)).toBe("b");
	h.releaseTool();
	await h.reached(1);
	h.answer(1, DONE);
	await h.run;
	expect(h.served).toEqual(["a", "b"]);
});

test("the last pick wins", async () => {
	const h = await running();
	await pick(h.session, "b");
	await pick(h.session, "c");
	h.answer(0, DONE);
	await h.run;
	expect(active(h.session)).toBe("c");
	expect(recordedPins(h.session)).toHaveLength(2);
});

test("a usage limit during the wait blocks the old account, not the new one", async () => {
	const h = await running();
	await pick(h.session, "c");
	h.answer(0, LIMIT);
	await h.reached(1);
	expect(blocked()).toEqual(["a"]);
	h.answer(1, DONE);
	await h.run;
	expect(h.served).toEqual(["a", "c"]);
	expect(active(h.session)).toBe("c");
});

test("a usage limit after partial output blocks the old account, not the new one", async () => {
	const h = await running();
	await pick(h.session, "c");
	h.answer(0, LATE_LIMIT);
	await h.run;
	expect(blocked()).toEqual(["a"]);
	expect(active(h.session)).toBe("c");
});

test("aborting the response applies the pick", async () => {
	const h = await running();
	await pick(h.session, "b");
	await h.session.abort();
	await h.run;
	const next = h.session.prompt("again");
	await h.reached(1);
	h.answer(1, DONE);
	await next;
	expect(h.served).toEqual(["a", "b"]);
});

test("unpin drops the queued pick", async () => {
	const h = await running();
	await pick(h.session, "b");
	await h.session.prompt("/accounts unpin");
	h.answer(0, HOLD);
	h.releaseTool();
	await h.reached(1);
	h.answer(1, DONE);
	await h.run;
	expect(h.served).toEqual(["a", "a"]);
	expect(recordedPins(h.session).at(-1)).toBeNull();
});

test("a queued account that is logged out meanwhile leaves the pin alone", async () => {
	const h = await running();
	await pick(h.session, "b");
	const kept = auth.credentials
		.snapshot()
		.credentials.flatMap(entry =>
			entry.credential.type === "oauth" && entry.credential.email !== "b@x.test" ? [entry.credential] : [],
		);
	await auth.credentials.set(PROVIDER, kept);
	h.answer(0, HOLD);
	h.releaseTool();
	await h.reached(1);
	h.answer(1, DONE);
	await h.run;
	expect(h.served).toEqual(["a", "a"]);
	expect(recordedPins(h.session)).toHaveLength(1);
});

test("a subagent switches after its own request, without waiting for the parent's", async () => {
	const parent = await running();
	const child = await start(parent.session);
	const childRun = child.session.prompt("work");
	await child.reached(0);
	await pick(parent.session, "c");
	expect(active(child.session)).toBe("a");
	child.answer(0, LIMIT);
	await child.reached(1);
	expect(blocked()).toEqual(["a"]);
	expect(child.served).toEqual(["a", "c"]);
	expect(active(parent.session)).toBe("a");
	child.answer(1, DONE);
	await childRun;
	parent.answer(0, DONE);
	await parent.run;
	expect(active(parent.session)).toBe("c");
});

test("a subagent started while the parent's pick waits begins on the picked account", async () => {
	const parent = await running();
	await pick(parent.session, "b");
	const child = await start(parent.session);
	const childRun = child.session.prompt("work");
	await child.reached(0);
	expect(child.served).toEqual(["b"]);
	child.answer(0, DONE);
	await childRun;
	parent.answer(0, DONE);
	await parent.run;
});
