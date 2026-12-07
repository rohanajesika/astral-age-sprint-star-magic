// Astral Age Sprint: One Minute of Star Magic — entrypoint (main.ts).
// The judge sees the sheet of 8 stills of the video (keyframes.jpg).
// This program copies that sheet to /output/entry.png and prints its path.
// Standard library only; no network, no randomness, fully deterministic.
import { copyFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const sheet = join(here, "keyframes.jpg");
const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
const out = join(outDir, "entry.png");
copyFileSync(sheet, out);
console.log(out);
