import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { createActuationStack, guardedReplay } from "./actuation-stack.js";
import {
  ActuationAuditLogger,
  AuditSinkFailedError,
  AuditingActuator,
  FileAuditSink,
  MemoryAuditSink,
  redactAuditEvent,
  type ActuationAuditRecord,
  type AuditSink,
} from "./audit.js";
import { MOVEMENT_DATASET_VERSION, type MovementEpisode, type MovementEvent } from "./events.js";
import { GovernorViolationError } from "./governor.js";
import { RecordingActuator, type InputActuator } from "./replay.js";

const screen = { width: 1920, height: 1080 };
const noTimers = { setTimer: () => 0, clearTimer: () => {}, signalTarget: false as const };
const fixedDate = () => new Date("2026-12-01T10:00:00.000Z");

function fakeClock() {
  let now = 0;
  return { now: () => now, sleep: async (ms: number) => void (now += ms) };
}

function episode(id: string, events: MovementEvent[]): MovementEpisode {
  return { version: MOVEMENT_DATASET_VERSION, id, label: "t", createdAt: "2026-12-01T00:00:00.000Z", source: "simulated", screen, events };
}

const tmpDirs: string[] = [];
afterEach(() => {
  for (const dir of tmpDirs.splice(0)) fs.rmSync(dir, { recursive: true, force: true });
});

describe("redactAuditEvent", () => {
  it("rounds coordinates and hides key values and window titles by default", () => {
    expect(redactAuditEvent({ type: "pointer.move", t: 10.6, x: 1.4, y: 2.5 })).toEqual({ type: "pointer.move", t: 11, x: 1, y: 3 });
    expect(redactAuditEvent({ type: "key.down", t: 0, key: "p", modifiers: ["meta"] })).toEqual({
      type: "key.down",
      t: 0,
      key: "<key>",
      modifiers: ["meta"],
    });
    expect(redactAuditEvent({ type: "window.focus", t: 0, appId: "com.bank", title: "Account 1234" })).toMatchObject({
      appId: "com.bank",
      title: "<title>",
    });
    expect(redactAuditEvent({ type: "key.up", t: 0, key: "p" }, true).key).toBe("p");
  });
});

describe("AuditingActuator", () => {
  it("records forwarded events with monotonic seq, and actuator errors before rethrowing", async () => {
    const sink = new MemoryAuditSink();
    const logger = new ActuationAuditLogger(sink, { profile: "strict", now: fixedDate });
    const failing: InputActuator = {
      perform(event) {
        if (event.type === "scroll") throw new Error("os refused");
      },
    };
    const actuator = new AuditingActuator(failing, logger);
    logger.setEpisode("ep-1");
    await actuator.perform({ type: "pointer.move", t: 0, x: 5, y: 5 });
    await expect(actuator.perform({ type: "scroll", t: 1, x: 5, y: 5, dx: 0, dy: 3 })).rejects.toThrow("os refused");
    expect(sink.records.map((r) => [r.seq, r.kind, r.episodeId, r.profile])).toEqual([
      [1, "forwarded", "ep-1", "strict"],
      [2, "error", "ep-1", "strict"],
    ]);
    expect(sink.records[1]!.detail).toBe("os refused");
    expect(sink.records[0]!.ts).toBe("2026-12-01T10:00:00.000Z");
  });

  it("fails closed once the sink reports a failure, but still lets releases through", async () => {
    const os = new RecordingActuator();
    let broken: Error | undefined;
    const sink: AuditSink = { write() {}, flush: async () => {}, failure: () => broken };
    const actuator = new AuditingActuator(os, new ActuationAuditLogger(sink));
    await actuator.perform({ type: "pointer.down", t: 0, x: 1, y: 1, button: "left" });
    broken = new Error("disk full");
    await expect(actuator.perform({ type: "pointer.move", t: 1, x: 2, y: 2 })).rejects.toBeInstanceOf(AuditSinkFailedError);
    await actuator.perform({ type: "pointer.up", t: 2, x: 2, y: 2, button: "left" });
    expect(os.performed.map((e) => e.type)).toEqual(["pointer.down", "pointer.up"]);

    const open = new AuditingActuator(os, new ActuationAuditLogger(sink, { failClosed: false }));
    await open.perform({ type: "pointer.move", t: 3, x: 3, y: 3 });
    expect(os.performed).toHaveLength(3);
  });
});

describe("FileAuditSink", () => {
  it("appends JSONL to <root>/audit/<UTC day>.jsonl with 0600 permissions", async () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), "bee-audit-"));
    tmpDirs.push(root);
    const sink = new FileAuditSink(root, { now: fixedDate });
    const logger = new ActuationAuditLogger(sink, { now: fixedDate });
    logger.event("forwarded", { type: "key.down", t: 0, key: "s" });
    logger.release({ reason: "dispose", released: [{ type: "key.up", t: 0, key: "s" }], failed: [] });
    await sink.flush();
    const file = path.join(root, "audit", "2026-12-01.jsonl");
    expect(sink.currentPath()).toBe(file);
    const lines = fs.readFileSync(file, "utf8").trim().split("\n").map((l) => JSON.parse(l) as ActuationAuditRecord);
    expect(lines.map((l) => l.kind)).toEqual(["forwarded", "release"]);
    expect(lines[0]!.event).toMatchObject({ key: "<key>" });
    expect(lines[1]).toMatchObject({ releaseReason: "dispose", released: 1, failed: 0 });
    if (process.platform !== "win32") expect(fs.statSync(file).mode & 0o777).toBe(0o600);
    expect(sink.failure()).toBeUndefined();
  });

  it("latches the first write failure instead of throwing into the actuation path", async () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), "bee-audit-"));
    tmpDirs.push(root);
    fs.writeFileSync(path.join(root, "audit"), "not a directory");
    const sink = new FileAuditSink(root, { now: fixedDate });
    sink.write({ v: 1, seq: 1, ts: "x", kind: "forwarded" });
    await sink.flush();
    expect(sink.failure()).toBeInstanceOf(Error);
  });
});

describe("createActuationStack audit integration", () => {
  it("logs forwarded events tagged with the episode, governor rejections, and the error release", async () => {
    const sink = new MemoryAuditSink();
    const clock = fakeClock();
    const os = new RecordingActuator();
    const stack = createActuationStack(os, { ...noTimers, ...clock, window: { x: 0, y: 0, width: 500, height: 500 }, audit: { sink, now: fixedDate } });
    const ep = episode("ep-escape", [
      { type: "pointer.move", t: 0, x: 100, y: 100 },
      { type: "pointer.down", t: 50, x: 100, y: 100, button: "left" },
      { type: "pointer.move", t: 100, x: 1500, y: 100 },
    ]);
    await expect(guardedReplay(ep, stack, { skipPlausibility: true, sleep: clock.sleep })).rejects.toBeInstanceOf(GovernorViolationError);

    const kinds = sink.records.map((r) => r.kind);
    expect(kinds).toEqual(["forwarded", "forwarded", "rejected", "forwarded", "release"]);
    expect(sink.records.every((r) => r.episodeId === "ep-escape" && r.profile === "strict")).toBe(true);
    expect(sink.records[2]).toMatchObject({ violation: "region", event: { type: "pointer.move", x: 1500 } });
    // the synthetic release reached the OS and was audited as forwarded
    expect(sink.records[3]!.event).toMatchObject({ type: "pointer.up", button: "left" });
    expect(sink.records[4]).toMatchObject({ releaseReason: "error", released: 1 });
    expect(stack.audit?.currentEpisode()).toBeUndefined();

    await stack.dispose();
    expect(sink.records.map((r) => r.seq)).toEqual(sink.records.map((_, i) => i + 1));
  });

  it("still calls user onViolation/onRelease callbacks and omits audit when not configured", async () => {
    const sink = new MemoryAuditSink();
    const violations: string[] = [];
    const releases: string[] = [];
    const stack = createActuationStack(new RecordingActuator(), {
      ...noTimers,
      profile: "assisted",
      window: { x: 0, y: 0, width: 100, height: 100 },
      audit: { sink },
      onViolation: (v) => violations.push(v.kind),
      onRelease: (r) => releases.push(r.reason),
    });
    await stack.actuator.perform({ type: "pointer.down", t: 0, x: 500, y: 50, button: "left" });
    await stack.dispose();
    expect(violations).toEqual(["region"]);
    expect(releases).toEqual(["dispose"]);
    expect(sink.records.map((r) => r.kind)).toEqual(["clamped", "forwarded", "forwarded", "release"]);
    expect(sink.records[0]!.profile).toBe("assisted");

    expect(createActuationStack(new RecordingActuator(), noTimers).audit).toBeUndefined();
  });
});
