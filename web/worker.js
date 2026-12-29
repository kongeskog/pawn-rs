import init, { PawnWasm } from "./pkg/pawn_wasm.js";

let pawn = null;

async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch ${url} (${res.status})`);
  const total = Number(res.headers.get("Content-Length") || 0);
  if (!res.body || !total) {
    const buf = new Uint8Array(await res.arrayBuffer());
    onProgress(100);
    return buf;
  }
  const reader = res.body.getReader();
  const chunks = [];
  let received = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onProgress(Math.min(100, Math.round((received / total) * 100)));
  }
  const out = new Uint8Array(received);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  return out;
}

self.onmessage = async (ev) => {
  const { id, type, moves, nodes, avoidRepetition, evaluate, fallbackWp } = ev.data;
  try {
    if (type === "init") {
      const t0 = performance.now();
      self.postMessage({ type: "progress", stage: "Loading WebAssembly engine..." });
      await init();

      self.postMessage({ type: "progress", stage: "Downloading weights (1.9 MB)..." });
      const [cfgRes, stBytes] = await Promise.all([
        fetch("./weights/pawn-1m.json"),
        fetchWithProgress("./weights/pawn-1m.safetensors", (pct) => {
          self.postMessage({ type: "progress", stage: `Downloading weights (${pct}%)...` });
        }),
      ]);
      if (!cfgRes.ok) throw new Error(`Failed to fetch pawn-1m.json (${cfgRes.status})`);
      const cfgJson = await cfgRes.text();

      self.postMessage({ type: "progress", stage: "Building & optimizing static B=1 ONNX in tract..." });
      const tOpt = performance.now();
      pawn = PawnWasm.from_safetensors(cfgJson, stBytes);
      const optMs = performance.now() - tOpt;
      const totalMs = performance.now() - t0;

      const state = JSON.parse(pawn.state_from_moves("[]", true, 0.5));
      self.postMessage({ id, ok: true, state, optMs, totalMs });
      return;
    }

    if (!pawn) throw new Error("Engine not initialized yet");

    if (type === "state") {
      const t0 = performance.now();
      const state = JSON.parse(
        pawn.state_from_moves(
          JSON.stringify(moves || []),
          evaluate ?? true,
          fallbackWp ?? 0.5
        )
      );
      const elapsedMs = performance.now() - t0;
      self.postMessage({ id, ok: true, state, elapsedMs });
    } else if (type === "play") {
      const t0 = performance.now();
      const state = JSON.parse(
        pawn.play_move(JSON.stringify(moves || []), nodes ?? 1, avoidRepetition ?? true)
      );
      const elapsedMs = performance.now() - t0;
      self.postMessage({ id, ok: true, state, elapsedMs, nodes: nodes ?? 1 });
    }
  } catch (err) {
    self.postMessage({ id, ok: false, error: String(err?.message || err) });
  }
};
