import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import { afterEach, beforeEach, describe, expect, it } from "vitest";

import {
  applyLinePatch,
  checkLinePatch,
  computeUndone,
  createLinePatch,
  describeUndoResult,
  EditJournal,
  invertLinePatch,
  JsonlEditJournalStore,
  recordV4AChanges,
  type JournalFileIO,
} from "./edit-journal.js";
import { encodeFileContent, FileEditor, FileReadTracker } from "./file-edit.js";
import { FileSafetyPolicy } from "./file-safety.js";
import { applyV4APatch, createNodeV4AFileSystem } from "./v4a-patch.js";

let root: string;
let home: string;
let ids: number;

function makeJournal(extra: Partial<ConstructorParameters<typeof EditJournal>[0]> = {}): EditJournal {
  return new EditJournal({ cwd: root, idFactory: () => `e${++ids}`, ...extra });
}

function makeEditor(journal: EditJournal, tracker?: FileReadTracker): FileEditor {
  const policy = new FileSafetyPolicy({ homeDir: home, cwd: root, safeWriteRoot: null, env: {} });
  return new FileEditor({ policy, cwd: root, journal, runId: "run-1", ...(tracker ? { tracker } : {}) });
}

const read = (rel: string) => fs.readFileSync(path.join(root, rel), "utf8");
const write = (rel: string, text: string) => fs.writeFileSync(path.join(root, rel), text);

beforeEach(() => {
  ids = 0;
  const base = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "bee-edit-journal-")));
  root = path.join(base, "work");
  home = path.join(base, "home");
  fs.mkdirSync(root, { recursive: true });
  fs.mkdirSync(home, { recursive: true });
});

afterEach(() => {
  fs.rmSync(path.dirname(root), { recursive: true, force: true });
});

describe("line patches", () => {
  const cases: Array<[string, string]> = [
    ["a\nb\nc\n", "a\nB\nc\n"],
    ["a\nb\nc", "a\nb\nc\n"],
    ["", "new\nfile\n"],
    ["x\n", ""],
    ["1\n2\n3\n4\n5\n6\n7\n8\n", "0\n1\n3\n4\nfive\n6\n8\n9\n"],
    ["same\n", "same\n"],
  ];
  it.each(cases)("round-trips %j → %j exactly (forward and inverted)", (from, to) => {
    const patch = createLinePatch(from, to);
    expect(applyLinePatch(from, patch)).toBe(to);
    expect(applyLinePatch(to, invertLinePatch(patch))).toBe(from);
  });

  it("reports mismatched hunks and refuses to apply them", () => {
    const patch = createLinePatch("a\nb\nc\nd\ne\nf\n", "A\nb\nc\nd\ne\nF\n");
    expect(patch.hunks).toHaveLength(2);
    const drifted = "A\nb\nc\nd\ne\nf\n"; // hunk 1 already applied, hunk 2 intact
    expect(checkLinePatch(drifted, patch).mismatched).toEqual([0]);
    expect(() => applyLinePatch(drifted, patch)).toThrow(/hunks do not match: 1/);
  });
});

describe("EditJournal + FileEditor", () => {
  it("journals edits and undoes them in stack order, forgetting the read", async () => {
    write("a.txt", "one\ntwo\nthree\n");
    const tracker = new FileReadTracker();
    const journal = makeJournal({ tracker });
    const editor = makeEditor(journal, tracker);
    await editor.read("a.txt");
    const first = await editor.edit({ path: "a.txt", edits: [{ oldString: "two", newString: "TWO" }] });
    const second = await editor.edit({ path: "a.txt", edits: [{ oldString: "three", newString: "3" }] });
    expect(first.ok && first.journalId).toBe("e1");
    expect(second.ok && second.journalId).toBe("e2");
    expect(read("a.txt")).toBe("one\nTWO\n3\n");

    const undo1 = await journal.undo({ path: "a.txt" });
    expect(undo1.ok).toBe(true);
    expect(read("a.txt")).toBe("one\nTWO\nthree\n");
    if (undo1.ok) {
      expect(undo1.reverted.map((e) => e.id)).toEqual(["e2"]);
      expect(undo1.diff).toContain("-3");
      expect(undo1.diff).toContain("+three");
    }
    expect(tracker.get(path.join(root, "a.txt"))).toBeUndefined();

    await journal.undo({ path: "a.txt" });
    expect(read("a.txt")).toBe("one\ntwo\nthree\n");
    const none = await journal.undo({ path: "a.txt" });
    expect(none.ok).toBe(false);
    if (!none.ok) expect(none.errorKind).toBe("nothing_to_undo");

    // redo replays the most recent undo first (e1), then e2
    await journal.redo({ path: "a.txt" });
    expect(read("a.txt")).toBe("one\nTWO\nthree\n");
    await journal.redo({ path: "a.txt" });
    expect(read("a.txt")).toBe("one\nTWO\n3\n");

    const history = await journal.history({ path: "a.txt" });
    expect(history[0]!.source).toBe("file.redo");
    expect(history.find((h) => h.id === "e1")!.undone).toBe(false);
    expect(history.find((h) => h.id === "e2")!.undone).toBe(false);
  });

  it("refuses to undo over an intervening change and names the drifted hunk", async () => {
    write("b.txt", "a\nb\nc\nd\ne\nf\ng\nh\n");
    const journal = makeJournal();
    const editor = makeEditor(journal);
    await editor.edit({ path: "b.txt", edits: [{ oldString: "b", newString: "B" }] });
    write("b.txt", "a\nB!\nc\nd\ne\nf\ng\nh\n"); // user tweaks the edited line
    const result = await journal.undo({ path: "b.txt" });
    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.errorKind).toBe("conflict");
      expect(result.conflicts![0]!.mismatchedHunks).toEqual([1]);
      expect(result.error).toMatch(/Nothing was written/);
    }
    expect(read("b.txt")).toBe("a\nB!\nc\nd\ne\nf\ng\nh\n");
  });

  it("undoing a creation deletes the file; preserves CRLF + BOM on modify", async () => {
    const journal = makeJournal();
    const editor = makeEditor(journal);
    await editor.edit({ path: "new.txt", edits: [{ oldString: "", newString: "hello\n" }] });
    expect(fs.existsSync(path.join(root, "new.txt"))).toBe(true);
    const undo = await journal.undo({ path: "new.txt" });
    expect(undo.ok).toBe(true);
    expect(fs.existsSync(path.join(root, "new.txt"))).toBe(false);

    const crlf = path.join(root, "w.txt");
    fs.writeFileSync(crlf, encodeFileContent("x\ny\n", { encoding: "utf8", bom: true, lineEnding: "\r\n" }));
    await editor.edit({ path: "w.txt", edits: [{ oldString: "y", newString: "Y" }] });
    await journal.undo({ path: "w.txt" });
    expect(fs.readFileSync(crlf)).toEqual(encodeFileContent("x\ny\n", { encoding: "utf8", bom: true, lineEnding: "\r\n" }));
  });

  it("dry-run undo reports the diff without writing or journaling", async () => {
    write("c.txt", "k\n");
    const journal = makeJournal();
    await makeEditor(journal).edit({ path: "c.txt", edits: [{ oldString: "k", newString: "K" }] });
    const dry = await journal.undo({ path: "c.txt", dryRun: true });
    expect(dry.ok && dry.dryRun).toBe(true);
    if (dry.ok) expect(dry.diff).toContain("+k");
    expect(read("c.txt")).toBe("K\n");
    expect((await journal.entriesSnapshot()).length).toBe(1);
  });

  it("persists to JSONL, survives a torn tail line, and resumes seq numbers", async () => {
    write("d.txt", "v1\n");
    const store = new JsonlEditJournalStore(path.join(root, ".bee", "journal.jsonl"));
    const journal = makeJournal({ store });
    await makeEditor(journal).edit({ path: "d.txt", edits: [{ oldString: "v1", newString: "v2" }] });
    fs.appendFileSync(store.filePath, '{"id":"torn","pa');

    const reopened = makeJournal({ store: new JsonlEditJournalStore(store.filePath) });
    const history = await reopened.history();
    expect(history.map((h) => h.id)).toEqual(["e1"]);
    const undo = await reopened.undo({ path: "d.txt" });
    expect(undo.ok).toBe(true);
    if (undo.ok) expect(undo.recorded[0]!.seq).toBe(2);
    expect(read("d.txt")).toBe("v1\n");
  });

  it("does not journal patches above maxPatchBytes and refuses to undo them", async () => {
    write("big.txt", "x".repeat(100) + "\n");
    const journal = makeJournal({ maxPatchBytes: 50 });
    await makeEditor(journal).edit({ path: "big.txt", edits: [{ oldString: "x".repeat(100), newString: "y" }] });
    const [item] = await journal.history();
    expect(item!.undoable).toBe(false);
    const undo = await journal.undo({ id: item!.id });
    expect(!undo.ok && undo.errorKind).toBe("not_undoable");
  });

  it("honours FileSafetyPolicy on undo", async () => {
    write("e.txt", "1\n");
    const journal = makeJournal({
      policy: { check: () => ({ allowed: false, message: "nope" }) } as unknown as FileSafetyPolicy,
    });
    await journal.record({ path: "e.txt", before: "0\n", after: "1\n" });
    const undo = await journal.undo({ path: "e.txt" });
    expect(!undo.ok && undo.errorKind).toBe("denied");
    expect(read("e.txt")).toBe("1\n");
  });
});

describe("batches (V4A)", () => {
  it("undoes a multi-file V4A patch as one unit, including add/delete", async () => {
    write("keep.txt", "alpha\nbeta\n");
    write("gone.txt", "bye\n");
    const files = createNodeV4AFileSystem(root);
    const patch = [
      "*** Begin Patch",
      "*** Update File: keep.txt",
      "@@",
      " alpha",
      "-beta",
      "+BETA",
      "*** Add File: added.txt",
      "+fresh",
      "*** Delete File: gone.txt",
      "*** End Patch",
    ].join("\n");
    const applied = await applyV4APatch(patch, files);
    expect(applied.ok).toBe(true);
    const journal = makeJournal();
    const recorded = await recordV4AChanges(journal, applied.ok ? applied.changes : [], { root });
    expect(recorded).toHaveLength(3);
    expect(new Set(recorded.map((e) => e.batchId)).size).toBe(1);

    // undo by any member path reverts the whole batch
    const undo = await journal.undo({ path: "added.txt" });
    expect(undo.ok).toBe(true);
    expect(read("keep.txt")).toBe("alpha\nbeta\n");
    expect(read("gone.txt")).toBe("bye\n");
    expect(fs.existsSync(path.join(root, "added.txt"))).toBe(false);

    const redo = await journal.redo({});
    expect(redo.ok).toBe(true);
    expect(read("keep.txt")).toBe("alpha\nBETA\n");
    expect(fs.existsSync(path.join(root, "gone.txt"))).toBe(false);
  });

  it("verifies every file before writing any (conflict in one blocks all)", async () => {
    const journal = makeJournal();
    write("p.txt", "P2\n");
    write("q.txt", "Q2-user\n");
    const batchId = journal.newBatchId();
    await journal.record({ path: "p.txt", before: "P1\n", after: "P2\n", batchId });
    await journal.record({ path: "q.txt", before: "Q1\n", after: "Q2\n", batchId });
    const undo = await journal.undo({ batchId });
    expect(!undo.ok && undo.errorKind).toBe("conflict");
    expect(read("p.txt")).toBe("P2\n");
  });

  it("rolls back already-written files when a later write fails", async () => {
    const real = new Map<string, string>([
      [path.join(root, "m.txt"), "M2\n"],
      [path.join(root, "n.txt"), "N2\n"],
    ]);
    const fmt = { encoding: "utf8" as const, bom: false, lineEnding: "\n" as const };
    let writes = 0;
    const io: JournalFileIO = {
      async read(p) {
        const content = real.get(p);
        return content === undefined ? null : { content, format: fmt, mode: 0o644 };
      },
      async write(p, content) {
        writes++;
        if (writes === 2) throw new Error("disk full");
        real.set(p, content);
      },
      async remove(p) {
        real.delete(p);
      },
    };
    const journal = makeJournal({ io });
    const batchId = journal.newBatchId();
    await journal.record({ path: "m.txt", before: "M1\n", after: "M2\n", batchId });
    await journal.record({ path: "n.txt", before: "N1\n", after: "N2\n", batchId });
    const undo = await journal.undo({ batchId });
    expect(undo.ok).toBe(false);
    if (!undo.ok) {
      expect(undo.errorKind).toBe("io");
      expect(undo.rolledBack).toBe(true);
    }
    expect([...real.values()].sort()).toEqual(["M2\n", "N2\n"]);
    expect((await journal.entriesSnapshot()).length).toBe(2);
  });
});

describe("computeUndone / describe", () => {
  it("resolves undo → redo → undo chains in log order", () => {
    const base = { ts: 0, path: "/x", source: "t", sha256Before: "a", sha256After: "b", reverse: { hunks: [] }, additions: 0, deletions: 0 };
    const entries = [
      { ...base, id: "e", seq: 1 },
      { ...base, id: "u", seq: 2, undoOf: "e" },
      { ...base, id: "r", seq: 3, undoOf: "u" },
    ];
    expect([...computeUndone(entries)]).toEqual(["u"]);
    expect([...computeUndone([...entries, { ...base, id: "u2", seq: 4, undoOf: "e" }])].sort()).toEqual(["e", "u"]);
  });

  it("summarises outcomes", async () => {
    write("s.txt", "1\n");
    const journal = makeJournal();
    await journal.record({ path: "s.txt", before: "0\n", after: "1\n" });
    const result = await journal.undo({});
    expect(describeUndoResult(result)).toMatch(/^Reverted 1 change across 1 file/);
  });
});

describe("long undo/redo chains", () => {
  it("undo after redo reverts the redone change first, and stays consistent", async () => {
    write("z.txt", "a\nb\n");
    const journal = makeJournal();
    const editor = makeEditor(journal);
    await editor.edit({ path: "z.txt", edits: [{ oldString: "a", newString: "A" }] });
    await editor.edit({ path: "z.txt", edits: [{ oldString: "b", newString: "B" }] });
    await journal.undo({ path: "z.txt" }); // A b
    await journal.undo({ path: "z.txt" }); // a b
    await journal.redo({ path: "z.txt" }); // A b
    expect(read("z.txt")).toBe("A\nb\n");
    await journal.undo({ path: "z.txt" }); // reverts the redo → a b
    expect(read("z.txt")).toBe("a\nb\n");
    await journal.redo({ path: "z.txt" }); // A b
    await journal.redo({ path: "z.txt" }); // A B
    expect(read("z.txt")).toBe("A\nB\n");
    const none = await journal.redo({ path: "z.txt" });
    expect(!none.ok && none.errorKind).toBe("nothing_to_undo");
    await journal.undo({});
    await journal.undo({});
    expect(read("z.txt")).toBe("a\nb\n");
  });
});
