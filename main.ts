import { chmodSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { setFlagsFromString } from 'node:v8';

setFlagsFromString('--no-incremental-marking --single-threaded-gc --liftoff-only --no-wasm-tier-up --no-wasm-dynamic-tiering --wasm-num-compilation-tasks=0');

const { run } = (await import(new URL('./solve.js', import.meta.url).href)) as { run: (input: unknown) => unknown };

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const cases = JSON.parse(readFileSync(join(INPUT_DIR, 'cases.json')) as unknown as string) as { id: string; input: unknown }[];
const answers = new Array<unknown>(cases.length);
for (let i = 0; i < cases.length; i++) answers[i] = run(cases[i].input);
const outPath = join(OUTPUT_DIR, 'answers.json');
writeFileSync(outPath, JSON.stringify(answers), { mode: 0o644 });
chmodSync(outPath, 0o644);
