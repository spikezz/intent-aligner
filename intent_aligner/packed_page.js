const initialChunks = [];
const loading = document.getElementById("loading");
const loadText = loading.querySelector("span");
const progress = loading.querySelector("progress");
const [chunkCount, packedBytes] = CHUNK_TOTALS;
progress.max = packedBytes;
let readBytes = 0, unpackedBytes = 0, unpackedCount = 0;

function showProgress() {
  progress.value = unpackedBytes;
  loadText.textContent = "正在读取 " + readBytes.toLocaleString() + " / " + packedBytes.toLocaleString() +
    " 字节，已解压 " + unpackedCount + " / " + chunkCount + " 块（" +
    (100 * unpackedBytes / packedBytes).toFixed(1) + "%）";
}

async function inflateChunk(base64) {
  const binary = atob(base64), bytes = new Uint8Array(binary.length);
  for (let i = 0; i < bytes.length; i++) bytes[i] = binary.charCodeAt(i);
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

function packed(kind, base64, chunks = initialChunks) {
  const initial = chunks === initialChunks, length = base64.length, number = chunks.length + 1;
  if (initial) {
    readBytes += length;
    showProgress();
    // The parser would otherwise keep a second copy of the encoded payload in the DOM.
    document.currentScript.remove();
  }
  // A chunk can fail before the parser reaches openPage and installs its handlers.
  chunks.push(inflateChunk(base64).then(bytes => {
    if (initial) {
      unpackedBytes += length;
      unpackedCount++;
      showProgress();
    }
    return {kind, bytes};
  }, error => ({error: new Error("第 " + number + " 块（" + kind + "）解压失败：" + error.message)})));
}

const utf8 = new TextDecoder("utf-8", {fatal: true});
const parseChunk = bytes => JSON.parse(utf8.decode(bytes));

async function openPage(chunks) {
  const lines = [], details = [];
  let page;
  for (const {kind, bytes, error} of await Promise.all(chunks)) {
    if (error) throw error;
    if (kind === "index") page = parseChunk(bytes);
    else if (kind === "lines") lines.push(bytes);
    else details.push(bytes);
  }
  if (!page) throw Error("缺少回放索引");
  page.calls = pageCalls(page.calls, page.block_size, page.line_chunk_size, page.literals, lines, details);
  return page;
}

function cached(cache, limit, key, create) {
  const value = cache.get(key) ?? create(key);
  cache.delete(key);
  cache.set(key, value);
  if (cache.size > limit) cache.delete(cache.keys().next().value);
  return value;
}

function decodeBlock(bytes) {
  // Copies can cross prompt boundaries. Keep only line IDs until a prompt is actually shown.
  const rows = parseChunk(bytes);
  let length = 0;
  for (const {prompt} of rows) {
    for (let i = 1; i < prompt.length; i += 2) length += prompt[i];
  }
  const ids = new Uint32Array(length);
  let at = 0;
  for (const row of rows) {
    const start = at, ops = row.prompt;
    for (let i = 0; i < ops.length; i += 2) {
      const a = ops[i], n = ops[i + 1];
      if (a < 0) ids.copyWithin(at, -a - 1, -a - 1 + n);
      else for (let j = 0; j < n; j++) ids[at + j] = a + j;
      at += n;
    }
    row.prompt = ids.subarray(start, at);
  }
  return rows;
}

function pageCalls(columns, blockSize, lineChunkSize, literals, lines, details) {
  const blocks = new Map(), recent = new Map();
  const loadBlock = k => decodeBlock(details[k]);
  const detail = i => cached(blocks, 16, Math.floor(i / blockSize), loadBlock)[i % blockSize];
  const derived = i => cached(recent, 8, i, () => ({}));

  function line(id) {
    const k = Math.floor(id / lineChunkSize);
    if (lines[k] instanceof Uint8Array) lines[k] = parseChunk(lines[k]);
    return lines[k][id % lineChunkSize];
  }

  class Call {
    #i;
    constructor(i, keys, data) {
      this.#i = i;
      for (const key of keys) this[key] = data[key][i];
    }
    get header_range() { return detail(this.#i).header_range; }
    get request() { return detail(this.#i).request; }
    get request_overrides() { return detail(this.#i).request_overrides; }
    get reply() { return detail(this.#i).reply; }
    get reasoning() { return detail(this.#i).reasoning; }
    get usage() { return detail(this.#i).usage; }
    get finish() { return detail(this.#i).finish; }
    get transcript() { return detail(this.#i).transcript; }
    get reason() { return detail(this.#i).reason; }
    get problems() { return detail(this.#i).problems; }
    get window_seen() { return detail(this.#i).window_seen; }
    get window_limit() { return detail(this.#i).window_limit; }
    get answer_conforms() { return detail(this.#i).answer_conforms; }
    get #raw() {
      return derived(this.#i).raw ??= Array.from(detail(this.#i).prompt, line).join("");
    }
    get wire_prompt() { return this.header_range ? this.#raw : null; }
    get header() {
      return this.header_range ? derived(this.#i).header ??= JSON.parse(this.wire_prompt.slice(...this.header_range)) : null;
    }
    get prompt() {
      if (!this.header_range) return this.#raw;
      const [a, b] = this.header_range, raw = this.#raw;
      return derived(this.#i).prompt ??= raw.slice(0, a) + indentHeader(raw.slice(a, b)) + raw.slice(b);
    }
    get feedback_at() {
      const length = detail(this.#i).feedback_length;
      return length ? this.prompt.length - length : null;
    }
    get fixed() { return derived(this.#i).fixed ??= literalRanges(this.prompt, literals); }
  }
  const keys = Object.keys(columns);
  return columns.stage.map((_, i) => new Call(i, keys, columns));
}

function literalRanges(prompt, literals) {
  const taken = new Uint8Array(prompt.length + 1);
  for (const literal of literals) {
    for (let at = prompt.indexOf(literal); at >= 0; at = prompt.indexOf(literal, at + 1)) {
      const end = at + literal.length;
      if (!taken.subarray(at, end).includes(1)) taken.fill(1, at, end);
    }
  }
  const ranges = [];
  for (let i = 0; i < prompt.length;) {
    if (!taken[i]) { i++; continue; }
    const start = i;
    while (taken[i]) i++;
    ranges.push([start, i]);
  }
  return ranges;
}

function indentHeader(text) {
  // Parsing and serializing would sort integer keys and change the spelling of numbers.
  let out = "", indent = "", opened = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch === " " || ch === "\n" || ch === "\t" || ch === "\r") continue;
    if (ch === "}" || ch === "]") {
      indent = indent.slice(2);
      if (!opened) out += "\n" + indent;
      out += ch;
      opened = false;
      continue;
    }
    if (opened) out += "\n" + indent;
    opened = ch === "{" || ch === "[";
    if (opened) { out += ch; indent += "  "; }
    else if (ch === ",") out += ",\n" + indent;
    else if (ch === ":") out += ": ";
    else if (ch === '"') {
      const start = i;
      while (++i < text.length && text[i] !== '"') if (text[i] === "\\") i++;
      out += text.slice(start, i + 1);
    } else out += ch;
  }
  return out;
}
