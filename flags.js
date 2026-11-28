import { setFlagsFromString } from 'node:v8';
setFlagsFromString('--no-incremental-marking --single-threaded-gc --liftoff-only --no-wasm-tier-up --no-wasm-dynamic-tiering --wasm-num-compilation-tasks=0');
