import './flags.js';
import { chmodSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { run } from './solve.js';

const inDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const cases = JSON.parse(readFileSync(join(inDir, 'cases.json')) as unknown as string) as { id: string; input: unknown }[];
const answers = new Array<unknown>(cases.length);
for (let i = 0; i < cases.length; i++) answers[i] = run(cases[i].input);
const outPath = join(outDir, 'answers.json');
writeFileSync(outPath, JSON.stringify(answers), { mode: 0o644 });
chmodSync(outPath, 0o644);
process.exit(0);
