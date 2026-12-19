// chibi-runtime（WebAssembly）を標準入出力で呼ぶ。runtimes/chibi.py が起動する。
// 引数: パッケージの URL、モデルのフォルダーの URL（<フォルダー>/<モデル>/<ファイル>）、asr か tts、重みの型
import { createInterface } from "node:readline";

const [root, base, kind, weights] = process.argv.slice(2);
const send = (o) => process.stdout.write(JSON.stringify(o) + "\n");
const bytes = (b64) => {
  const b = Buffer.from(b64, "base64");
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.length);
};

let model;
try {
  const { load } = await import(`${root}/js/${kind}.mjs`);
  const { build } = await import(`${root}/js/load.mjs`);
  model = await load(`chibi-${kind}:${weights}`, { base });
  send({ ready: true, build, voices: model.voices, rate: model.sampleRate });
} catch (e) {
  send({ error: String(e) });
  process.exit(1);
}
for await (const line of createInterface({ input: process.stdin })) {
  try {
    const req = JSON.parse(line);
    if (kind === "asr") {
      send({ text: JSON.parse(model.recognize(new Int16Array(bytes(req.audio)))).sel });
    } else {
      const { audio } = model.speak(req.text, { voice: req.voice, speed: req.speed });
      send({ audio: Buffer.from(audio.buffer, audio.byteOffset, audio.byteLength).toString("base64") });
    }
  } catch (e) {
    send({ error: String(e) });
  }
}
