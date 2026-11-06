// Fails when a backend-generated sentence has no Chinese translation rule.
//   esbuild scripts/check-translations.ts --bundle --platform=node --outfile=... && node ... strings.json
import { readFileSync } from "node:fs";
import { tr } from "../src/translate";

const strings: string[] = JSON.parse(readFileSync(process.argv[2], "utf8"));
const missing = strings.filter((s) => tr(s, "zh") === s);
console.log(`translated ${strings.length - missing.length}/${strings.length} backend strings`);
for (const s of missing) console.log(`  missing: ${s}`);
process.exit(missing.length ? 1 : 0);
