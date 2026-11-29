'use strict';
require('v8').setFlagsFromString('--no-incremental-marking --single-threaded-gc --liftoff-only --no-wasm-tier-up --no-wasm-dynamic-tiering --wasm-num-compilation-tasks=0');
const fs = require('fs');
const inPath = (process.env.MAKEFUN_INPUT_DIR || '/input') + '/cases.json';
const outPath = (process.env.MAKEFUN_OUTPUT_DIR || '/output') + '/answers.json';
const fd = fs.openSync(inPath, 'r');
const inLen = fs.fstatSync(fd).size;
const wasm = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(__dirname + '/diff.wasm'))).exports;
const inPtr = wasm.alloc_io(inLen) >>> 0;
if (inPtr !== 0) {
  let off = 0;
  const mem = new Uint8Array(wasm.memory.buffer, inPtr, inLen);
  while (off < inLen) {
    const n = fs.readSync(fd, mem, off, inLen - off, off);
    if (n <= 0) break;
    off += n;
  }
  fs.closeSync(fd);
  if (off === inLen) {
    const outLen = wasm.solve_cases_json(inLen) >>> 0;
    if (outLen !== 0xffffffff) {
      const ofd = fs.openSync(outPath, 'w', 0o644);
      fs.writeSync(ofd, new Uint8Array(wasm.memory.buffer, wasm.get_out_ptr() >>> 0, outLen));
      fs.closeSync(ofd);
      process.exit(0);
    }
  }
} else {
  fs.closeSync(fd);
}
require('./fallback.cjs').solveFile(inPath, outPath);
process.exit(0);
