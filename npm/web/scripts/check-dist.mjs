// prepack: refuse to pack a package whose wasm was never built.
import { existsSync } from 'node:fs';
import { readFileSync } from 'node:fs';

const pkg = JSON.parse(readFileSync(new URL('../package.json', import.meta.url)));
const missing = pkg.files.filter((f) => !existsSync(new URL(`../${f}`, import.meta.url)));
if (missing.length) {
  console.error(`missing ${missing.join(', ')}; run scripts/build.sh first`);
  process.exit(1);
}
