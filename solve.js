import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';

const req = createRequire(import.meta.url);
const wasm = new WebAssembly.Instance(
  new WebAssembly.Module(readFileSync(new URL('./diff.wasm', import.meta.url))),
  {},
).exports;

export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const payload = JSON.stringify([{ input }]);
  const inLen = Buffer.byteLength(payload);
  const inPtr = wasm.alloc_io(inLen) >>> 0;
  if (inPtr !== 0) {
    Buffer.from(wasm.memory.buffer, inPtr, inLen).utf8Write(payload, 0, inLen);
    const outLen = wasm.solve_cases_json(inLen) >>> 0;
    if (outLen !== 0xffffffff) {
      const outJson = Buffer.from(wasm.memory.buffer, wasm.get_out_ptr() >>> 0, outLen).utf8Slice(0, outLen);
      return JSON.parse(outJson)[0];
    }
  }
  return req('./fallback.cjs').run(input);
}
