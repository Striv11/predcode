import assert from "node:assert/strict";
import { encodeShare, decodeShare, PRESETS } from "../predcode.mjs";

const melody = PRESETS["Scale up/down"];
assert.deepEqual(decodeShare("#" + encodeShare({ mode: "melody", melody })), { mode: "melody", melody });
const text = "the cat & the hat = 100%";
assert.deepEqual(decodeShare(encodeShare({ mode: "text", text })), { mode: "text", text });
for (const bad of ["", "#", "#m=melody", "#m=melody&n=123", "#m=melody&n=" + "9".repeat(16), "#m=melody&n=" + "x".repeat(16), "#m=other", "#m=text", "%E0%A4%A"])
  assert.equal(decodeShare(bad), null, bad);
assert.equal(decodeShare("#m=text&t=" + "a".repeat(5000)).text.length, 500);
console.log("share ok: round trips and rejects malformed hashes");
