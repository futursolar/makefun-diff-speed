import { setFlagsFromString } from 'node:v8';
setFlagsFromString('--no-incremental-marking --single-threaded-gc');
