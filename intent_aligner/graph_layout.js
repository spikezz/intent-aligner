/* Graph layout shared by the run replay and the join replay. Both pages draw a topic's nodes NODE_W wide,
   with the node's height in data("h") and its kind (I, A, S, G, O, or M for a system message) in data("kind"). */
const NODE_TEXT_W = 230, NODE_W = NODE_TEXT_W + 16;
/* Cytoscape 3.30.2 flips the missing-image state twice per paint, restyling every child of a compound node. */
const PARENT_IMAGE = "data:image/svg+xml;utf8," + encodeURIComponent('<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"/>');
/* The gap between columns holds an edge label of two lines, such as a relation and the evidence a call asks for. */
const COL_GAP = 170, BOW_CLEAR = 24, ROW_GAP = 18, KINDS = ["I", "A", "S", "G", "O", "M"];
const INTENT_KINDS = {user: "I", ai: "A", system: "S"};
const KIND_NAMES = {I: "用户意图", A: "AI 意图", S: "系统意图", G: "聚合", O: "观测"};
const kindOf = n => n.type === "intent" ? INTENT_KINDS[n.actor] : n.type === "aggregate" ? "G" : "O";
/* Only links from the result map seed the search. A chain of rules can run either way. */
function connectedRules(standing, links) {
  const reached = new Set(links.filter(e => e.to in standing.nodes && !(e.from in standing.nodes)).map(e => e.to));
  const neighbors = new Map(Object.keys(standing.nodes).map(id => [id, []]));
  for (const e of standing.edges) {
    neighbors.get(e.from).push(e.to);
    neighbors.get(e.to).push(e.from);
  }
  for (const id of reached) for (const next of neighbors.get(id)) reached.add(next);
  return reached;
}
const shownLists = new WeakMap();
/* The graph draws only the connected rules and system messages. The list under it names all of them. */
function listConnected(listId, nodes, reached) {
  const list = document.getElementById(listId), previous = shownLists.get(list);
  const content = previous?.nodes === nodes ? previous.content : JSON.stringify(nodes);
  if (previous?.content === content && previous.reached.size === reached.size && [...reached].every(id => previous.reached.has(id)))
    return list.childElementCount - reached.size;
  shownLists.set(list, {nodes, content, reached});
  list.replaceChildren();
  for (const [id, n] of Object.entries(nodes)) {
    const row = document.createElement("li");
    row.textContent = [n.id ?? id, n.label, n.name, n.heading, reached.has(id) ? "已连接" : "未连接"].filter(Boolean).join(" · ");
    list.append(row);
  }
  return list.childElementCount - reached.size;
}
function graphCounts(elements, hiddenRules, hiddenMessages) {
  const nodes = elements.filter(x => x.group === "nodes" && x.data.h !== undefined).length;
  const edges = elements.filter(x => x.group === "edges").length;
  return `（${nodes} 个节点，${edges} 条边；另有 ${hiddenRules} 条常驻规则和 ${hiddenMessages} 条系统消息没有连接，未画出）`;
}
function nodeDetails(n) {
  const calls = n.approved_tool_use_ids;
  return (n.label ?? "") + (calls?.length ? "\n用户已批准的调用\n" + calls.join("\n") : "");
}
function nodeKindName(n) {
  if (n.type === "aggregate" && n.approved_tool_use_ids?.length)
    return "聚合 · 已批准 " + n.approved_tool_use_ids.length;
  if (n.type === "aggregate_observation") return n.aggregate + " 的观测";
  if (n.type === "observation") {
    if (n.source?.tool_use_id != null) return "工具结果";
    return n.origin === "system" ? "系统观测" : "任务通知";
  }
  return KIND_NAMES[kindOf(n)];
}
function bounds(x1, y1, x2, y2) {
  return {x1, y1, x2, y2, w: x2 - x1, h: y2 - y1};
}
function unionBox(a, b) {
  return a ? bounds(Math.min(a.x1, b.x1), Math.min(a.y1, b.y1), Math.max(a.x2, b.x2), Math.max(a.y2, b.y2)) : b;
}
function leafBox(data, at) {
  const w = (data.w ?? NODE_W) / 2 + 2, h = data.h / 2 + 2;
  return bounds(at.x - w, at.y - h, at.x + w, at.y + h);
}
function layoutBounds(nodes, positions) {
  let box = null;
  for (const n of nodes) box = unionBox(box, leafBox(n, positions.get(n.id)));
  return box;
}
function innerEdges(nodes, edges) {
  const ids = new Set(nodes.map(n => n.id));
  return edges.filter(e => ids.has(e.source) && ids.has(e.target));
}
function placeColumns(nodes, columns, edges, align, sort) {
  const half = id => nodes.get(id).h / 2, col = new Map(), row = new Map(), y = new Map();
  columns.forEach((column, i) => {
    sort?.(column, y);
    const mids = [];
    let top = 0;
    for (const id of column) { mids.push(top + half(id)); top += 2 * half(id) + ROW_GAP; }
    const offset = align(column, y, mids, top - ROW_GAP);
    column.forEach((id, k) => {
      col.set(id, i); row.set(id, k); y.set(id, mids[k] + offset);
    });
  });
  const reach = columns.map(() => 0), bows = new Map(), positions = new Map();
  for (const {id, source, target} of edges) {
    const c = col.get(source);
    if (c !== col.get(target) || Math.abs(row.get(source) - row.get(target)) < 2) continue;
    const a = Math.min(row.get(source), row.get(target)), b = Math.max(row.get(source), row.get(target));
    const first = columns[c][a + 1], last = columns[c][b - 1];
    const y0 = y.get(columns[c][a]), span = y.get(columns[c][b]) - y0;
    /* The quadratic's offset 2s(1-s)·bow is smallest at one of the two outermost intervening borders. */
    const required = edge => {
      const s = (edge - y0) / span;
      return (NODE_W / 2 + BOW_CLEAR) / (2 * s * (1 - s));
    };
    const bow = Math.max(required(y.get(first) - half(first)), required(y.get(last) + half(last)));
    bows.set(id, row.get(source) < row.get(target) ? -bow : bow);
    reach[c] = Math.max(reach[c], bow / 2);
  }
  let x = 0;
  columns.forEach((column, i) => {
    for (const id of column) positions.set(id, {x, y: y.get(id)});
    x += NODE_W + Math.max(COL_GAP, reach[i] + BOW_CLEAR);
  });
  return {positions, bows};
}
function orderLayout(nodes, edges) {
  const columns = [];
  let kind, last = 0;
  for (const n of nodes.values()) {
    if (!columns.length || n.kind !== kind) { columns.push([]); kind = n.kind; }
    columns.at(-1).push(n.id);
  }
  return placeColumns(nodes, columns, edges, (column, y, mids) => {
    const offset = last - mids[0];
    last = mids.at(-1) + offset;
    return offset;
  });
}
function topicLayout(kids, edges, focusId) {
  const nodes = new Map(kids.map(n => [n.id, n]));
  if (!nodes.has(focusId)) return orderLayout(nodes, edges);
  const neighbors = new Map(kids.map(n => [n.id, new Set()]));
  for (const {source, target} of edges) {
    neighbors.get(source).add(target);
    neighbors.get(target).add(source);
  }
  const reached = new Set([focusId]), columns = [[focusId]];
  let ring = [focusId];
  while (ring.length) {
    const next = [];
    for (const id of ring) {
      const fresh = [...neighbors.get(id)].filter(n => !reached.has(n)).sort();
      for (const n of fresh) { reached.add(n); next.push(n); }
    }
    /* A single first column keeps all other boxes off the centre's edges. */
    if (next.length && columns.length === 1) columns.push(next);
    else for (const kind of KINDS) {
      const part = next.filter(id => nodes.get(id).kind === kind);
      if (part.length) columns.push(part);
    }
    ring = next;
  }
  const mean = values => values.length ? values.reduce((a, b) => a + b, 0) / values.length : 0;
  const pull = new Map();
  const result = placeColumns(nodes, columns, edges.filter(e => reached.has(e.source)),
    (column, y, mids, height) => mean(column.map(id => pull.get(id))) - height / 2,
    (column, y) => {
      for (const id of column) pull.set(id, mean([...neighbors.get(id)].filter(n => y.has(n)).map(n => y.get(n))));
      column.sort((a, b) => pull.get(a) - pull.get(b) || a.localeCompare(b));
    });
  const loose = kids.filter(n => !reached.has(n.id));
  if (loose.length) {
    const rest = orderLayout(new Map(loose.map(n => [n.id, n])), innerEdges(loose, edges));
    const main = layoutBounds(kids.filter(n => reached.has(n.id)), result.positions), box = layoutBounds(loose, rest.positions);
    for (const [id, p] of rest.positions)
      result.positions.set(id, {x: p.x + main.x2 + COL_GAP - box.x1, y: p.y + main.y1 - box.y1});
    for (const [id, bow] of rest.bows) result.bows.set(id, bow);
  }
  return result;
}
