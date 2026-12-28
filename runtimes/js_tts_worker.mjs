// JavaScript の TTS（mame-tts・kome-tts）を標準入出力で呼ぶ。runtimes/js_tts.py が起動する。
// 引数: mame か kome、入口の .js の URL、声のファイルのパス（kome だけ。省くと付属の最小版）
import { readFile } from "node:fs/promises";
import { createInterface } from "node:readline";

const [kind, entry, voiceFile] = process.argv.slice(2);
const send = (o) => process.stdout.write(JSON.stringify(o) + "\n");
const b64 = (a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString("base64");

let model;
try {
  const { load } = await import(entry);
  model = await load(kind === "kome" && voiceFile ? { voice: new Uint8Array(await readFile(voiceFile)) } : undefined);
  send({ ready: true, voices: model.voices ?? ["mio"], rate: model.sampleRate });
} catch (e) {
  send({ error: String(e) });
  process.exit(1);
}
for await (const line of createInterface({ input: process.stdin })) {
  try {
    const { text, voice, speed, stream } = JSON.parse(line);
    if (stream) {
      for (const audio of model.stream(text, { voice, speed })) send({ audio: b64(audio) });
      send({ end: true });
    } else {
      send({ audio: b64(kind === "mame" ? model.speak(text, { voice, speed }).audio : model.speak(text, { speed })) });
    }
  } catch (e) {
    send({ error: String(e) });
  }
}
