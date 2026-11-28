import { readFileSync } from 'node:fs';

const MAX_TEXT = 1_900_544;
const MAX_OUT = 1_835_008;
const CONTEXT = 3;

const wasmBytes = readFileSync(new URL('./diff.wasm', import.meta.url));
const wasmInstance = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), {});
const wasm = wasmInstance.exports;

const oldPtr = wasm.get_old_ptr();
const newPtr = wasm.get_new_ptr();
const outPtr = wasm.get_out_ptr();
let memBuf = wasm.memory.buffer;
let oldView = Buffer.from(memBuf, oldPtr, MAX_TEXT);
let newView = Buffer.from(memBuf, newPtr, MAX_TEXT);
let outView = Buffer.from(memBuf, outPtr, MAX_OUT);

function syncViews() {
  if (wasm.memory.buffer !== memBuf) {
    memBuf = wasm.memory.buffer;
    oldView = Buffer.from(memBuf, oldPtr, MAX_TEXT);
    newView = Buffer.from(memBuf, newPtr, MAX_TEXT);
    outView = Buffer.from(memBuf, outPtr, MAX_OUT);
  }
}

function tokenizeJs(text) {
  const parts = text.split('\n');
  const lines = [];
  const last = parts.length - 1;
  for (let i = 0; i < last; i++) lines.push(`${parts[i]}\n`);
  if (parts[last] !== '') lines.push(parts[last]);
  return lines;
}

function writtenJs(op, line) {
  return line.endsWith('\n') ? `${op}${line}` : `${op}${line}\n%\n`;
}

// Exact fallback for arbitrary UTF-16 strings (including lone surrogates or > 2 MiB UTF-8 inputs)
function diffFallbackJs(oldStr, newStr) {
  const a = tokenizeJs(oldStr);
  const b = tokenizeJs(newStr);
  const n = a.length;
  const m = b.length;
  let prefix = 0;
  while (prefix < n && prefix < m && a[prefix] === b[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && a[n - 1 - suffix] === b[m - 1 - suffix]) suffix++;

  const nMid = n - prefix - suffix;
  const mMid = m - prefix - suffix;
  if (nMid === 0 && mMid === 0) {
    return `makefun-diff/1 old=${n} new=${m} hunks=0 deleted=0 inserted=0\n`;
  }

  const runs = [];
  if (prefix > 0) runs.push({ kind: '=', count: prefix });

  if (nMid === 0) {
    runs.push({ kind: '+', count: mMid });
  } else if (mMid === 0) {
    runs.push({ kind: '-', count: nMid });
  } else {
    const idMap = new Map();
    const oldId = new Int32Array(nMid);
    const newId = new Int32Array(mMid);
    let nextId = 1;
    for (let i = 0; i < nMid; i++) {
      const s = a[prefix + i];
      let id = idMap.get(s);
      if (id === undefined) {
        id = nextId++;
        idMap.set(s, id);
      }
      oldId[i] = id;
    }
    for (let j = 0; j < mMid; j++) {
      const id = idMap.get(b[prefix + j]);
      newId[j] = id === undefined ? -1 : id;
    }

    const addToPath = (path, kind, inc) => {
      const last = path.lastComponent;
      if (last !== undefined && last.kind === kind) {
        return { oldPos: path.oldPos + inc, lastComponent: { count: last.count + 1, kind, previousComponent: last.previousComponent } };
      }
      return { oldPos: path.oldPos + inc, lastComponent: { count: 1, kind, previousComponent: last } };
    };
    const extractCommon = (path, diagonal) => {
      let oldPos = path.oldPos;
      let newPos = oldPos - diagonal;
      let common = 0;
      while (newPos + 1 < mMid && oldPos + 1 < nMid && oldId[oldPos + 1] === newId[newPos + 1]) {
        newPos++;
        oldPos++;
        common++;
      }
      if (common > 0) path.lastComponent = { count: common, kind: '=', previousComponent: path.lastComponent };
      path.oldPos = oldPos;
      return newPos;
    };
    const pushRuns = (lastComponent) => {
      const rev = [];
      for (let c = lastComponent; c !== undefined; c = c.previousComponent) rev.push({ kind: c.kind, count: c.count });
      for (let i = rev.length - 1; i >= 0; i--) runs.push(rev[i]);
    };

    const maxEdit = nMid + mMid;
    const offset = maxEdit + 1;
    const bestPath = new Array(2 * maxEdit + 3);
    bestPath[offset] = { oldPos: -1, lastComponent: undefined };
    let newPos = extractCommon(bestPath[offset], 0);
    if (bestPath[offset].oldPos + 1 >= nMid && newPos + 1 >= mMid) {
      pushRuns(bestPath[offset].lastComponent);
    } else {
      for (let d = 1; d <= maxEdit; d++) {
        let done = false;
        for (let k = -d; k <= d; k += 2) {
          const removePath = bestPath[offset + k - 1];
          const addPath = bestPath[offset + k + 1];
          if (removePath !== undefined) bestPath[offset + k - 1] = undefined;
          const canRemove = removePath !== undefined && removePath.oldPos + 1 < nMid;
          const canAdd = addPath !== undefined && addPath.oldPos - k < mMid;
          if (!canRemove && !canAdd) {
            bestPath[offset + k] = undefined;
            continue;
          }
          const byDel = canRemove ? removePath.oldPos + 1 : -2;
          const byIns = canAdd ? addPath.oldPos : -2;
          const path = byDel >= byIns ? addToPath(removePath, '-', 1) : addToPath(addPath, '+', 0);
          newPos = extractCommon(path, k);
          if (path.oldPos + 1 >= nMid && newPos + 1 >= mMid) {
            pushRuns(path.lastComponent);
            done = true;
            break;
          }
          bestPath[offset + k] = path;
        }
        if (done) break;
      }
    }
  }

  if (suffix > 0) runs.push({ kind: '=', count: suffix });

  const changes = [];
  let o = 0, p = 0, deleted = 0, inserted = 0;
  for (const r of runs) {
    if (r.kind === '=') { o += r.count; p += r.count; continue; }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (r.kind === '-') { c.dels += r.count; o += r.count; deleted += r.count; }
    else { c.ins += r.count; p += r.count; inserted += r.count; }
  }

  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h === undefined ? undefined : h[h.length - 1];
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }

  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) out.push(writtenJs('=', a[at]));
      for (let i = 0; i < c.dels; i++) out.push(writtenJs('-', a[c.o + i]));
      for (let i = 0; i < c.ins; i++) out.push(writtenJs('+', b[c.p + i]));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(writtenJs('=', a[at]));
  }
  return out.join('');
}

export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const oldStr = input.old;
  const newStr = input.new;
  const oldLen = oldStr.length;
  const newLen = newStr.length;

  if (
    oldLen <= MAX_TEXT - 4 &&
    newLen <= MAX_TEXT - 4 &&
    oldStr.isWellFormed() &&
    newStr.isWellFormed()
  ) {
    syncViews();
    const wOld = oldLen > 0 ? oldView.utf8Write(oldStr, 0, MAX_TEXT) : 0;
    const wNew = newLen > 0 ? newView.utf8Write(newStr, 0, MAX_TEXT) : 0;
    if (wOld <= MAX_TEXT - 4 && wNew <= MAX_TEXT - 4) {
      const outLen = wasm.diff_ascii(wOld, wNew) >>> 0;
      if (outLen !== 0xffffffff) {
        syncViews();
        return wOld === oldLen && wNew === newLen
          ? outView.latin1Slice(0, outLen)
          : outView.utf8Slice(0, outLen);
      }
    }
  }

  return diffFallbackJs(oldStr, newStr);
}
