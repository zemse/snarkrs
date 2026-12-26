// prepack: refuse to pack a package whose wasm was never built, or one with an entry point that
// `files` leaves out.
import { existsSync, readFileSync } from 'node:fs';

const at = (f) => new URL(`../${f}`, import.meta.url);
const pkg = JSON.parse(readFileSync(at('package.json')));
const missing = pkg.files.filter((f) => !existsSync(at(f)));
if (missing.length) {
  console.error(`missing ${missing.join(', ')}; run scripts/build.sh first`);
  process.exit(1);
}
const entries = Object.values(pkg.exports).flatMap((e) => (typeof e === 'string' ? e : Object.values(e)));
const left = entries.map((e) => e.slice(2)).filter((e) => e !== 'package.json' && !pkg.files.includes(e));
if (left.length) {
  console.error(`exports names ${left.join(', ')}, which files does not ship`);
  process.exit(1);
}
// What scripts/build.sh adds to wasm-bindgen's glue, and a glue from elsewhere lacks.
if (!/^export function reset\(\)/m.test(readFileSync(at('dist/ceremony/snarkrs_web_ceremony.js'), 'utf8'))) {
  console.error('dist/ceremony has no reset; run scripts/build.sh');
  process.exit(1);
}
