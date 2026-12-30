/* Graph layout shared by the run replay and the join replay. Both pages draw a topic's nodes NODE_W wide,
   with the node's height in data("h") and its kind (I, A, S, G, O, or M for a system message) in data("kind"). */
const NODE_TEXT_W = 230, NODE_W = NODE_TEXT_W + 16;
/* A column of a topic holds one kind only. Columns sit left to right, each stacked top to bottom in the order given. An
   edge within a column bows to the right far enough to clear the boxes between its ends, and the gap after a
   column grows to hold its bows. `align` gets a column, the positions placed so far, the centres of the column's
   boxes stacked from 0 and the stack's height, and returns how far down to move the stack; `sort` may first
   reorder a column from the positions placed so far. */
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
/* The graph draws only the connected rules and system messages. The list under it names all of them. */
function listConnected(listId, nodes, reached) {
  const list = document.getElementById(listId);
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
function placeColumns(cy, columns, edges, align, sort = () => {}) {
  const el = id => cy.getElementById(id), half = id => el(id).data("h") / 2, col = new Map(), y = new Map();
  columns.forEach((column, i) => column.forEach(id => col.set(id, i)));
  for (const column of columns) {
    sort(column, y);
    const mids = [];
    let top = 0;
    for (const id of column) { mids.push(top + half(id)); top += 2 * half(id) + ROW_GAP; }
    const offset = align(column, y, mids, top - ROW_GAP);
    column.forEach((id, k) => y.set(id, mids[k] + offset));
  }
  /* A bow is a quadratic curve whose control point sits `bow` to the right of the midpoint, so at a fraction s of
     the way down it is 2s(1-s)·bow to the right; the nearest box edge between the ends decides how far it needs. */
  const reach = columns.map(() => 0);
  edges.forEach(e => {
    const a = e.source().id(), b = e.target().id(), c = col.get(a);
    if (a === b || c !== col.get(b)) return;
    const y0 = Math.min(y.get(a), y.get(b)), span = Math.abs(y.get(a) - y.get(b));
    let bow = 0;
    for (const id of columns[c]) {
      if (id === a || id === b) continue;
      for (const edge of [y.get(id) - half(id), y.get(id) + half(id)]) {
        const s = (edge - y0) / span;
        if (s > 0 && s < 1) bow = Math.max(bow, (NODE_W / 2 + BOW_CLEAR) / (2 * s * (1 - s)));
      }
    }
    if (!bow) return;
    /* Cytoscape measures control-point distance to the left of the source-to-target direction. */
    e.data("bow", y.get(a) < y.get(b) ? -bow : bow);
    reach[c] = Math.max(reach[c], bow / 2);
  });
  let x = 0;
  columns.forEach((column, i) => {
    for (const id of column) el(id).position({x, y: y.get(id)});
    x += Math.max(NODE_W + COL_GAP, NODE_W / 2 + reach[i] + BOW_CLEAR + NODE_W / 2);
  });
}
const innerEdges = nodes => nodes.connectedEdges().filter(e => nodes.anySame(e.source()) && nodes.anySame(e.target()));

/* The auto layout reads a topic in the order its nodes appeared: they fill a column while they are of one kind,
   and the next kind starts a new column to the right, its first node level with the previous column's last.
   The topic then runs from top left to bottom right, and an edge between distant nodes runs on a slant instead of
   along a row of boxes. */
function orderLayout(cy, kids) {
  const columns = [];
  let kind = null;
  kids.forEach(n => { if (n.data("kind") !== kind) { columns.push([]); kind = n.data("kind"); } columns.at(-1).push(n.id()); });
  let last = 0;
  placeColumns(cy, columns, innerEdges(kids), (column, y, mids) => { const offset = last - mids[0]; last = mids.at(-1) + offset; return offset; });
}

/* Columns to the right of the node in focus. Its neighbours, of any kind, fill the first column, so nothing else
   can touch the centre's box or its edges, which lie left of that column where no other edge goes. Then the
   nodes one step further fill the next columns, one column per kind, then those one step further again, and
   so on; each node sits near the nodes it links to on its left. Nodes the focus cannot reach, including nodes
   with no edge in the topic, are laid out in order of appearance after the last column. Returns the centre, or
   null when the focus is not in the topic. */
function fanLayout(cy, connected, focusId) {
  const centre = cy.getElementById(focusId);
  if (!centre.length || !connected.anySame(centre)) return null;
  const depth = new Map([[focusId, 0]]), order = [focusId];
  for (let i = 0; i < order.length; i++) {
    const next = [];
    cy.getElementById(order[i]).neighborhood("node").forEach(n => { if (connected.anySame(n) && !depth.has(n.id())) { depth.set(n.id(), depth.get(order[i]) + 1); next.push(n.id()); } });
    order.push(...next.sort());
  }
  const columns = [[focusId]];
  for (let d = 1; order.some(id => depth.get(id) === d); d++) {
    const ring = order.filter(id => depth.get(id) === d);
    if (d === 1) columns.push(ring);
    else for (const kind of KINDS) { const part = ring.filter(id => cy.getElementById(id).data("kind") === kind); if (part.length) columns.push(part); }
  }
  const reached = connected.filter(n => depth.has(n.id()));
  const leftOf = (id, y) => cy.getElementById(id).neighborhood("node").filter(n => y.has(n.id())).map(n => y.get(n.id()));
  const mean = ys => ys.length ? ys.reduce((s, v) => s + v, 0) / ys.length : 0;
  const pull = (id, y) => mean(leftOf(id, y));
  placeColumns(cy, columns, innerEdges(reached), (column, y, mids, height) => mean(column.map(id => pull(id, y))) - height / 2,
    (column, y) => column.sort((p, q) => pull(p, y) - pull(q, y) || p.localeCompare(q)));
  const loose = connected.filter(n => !depth.has(n.id()));
  if (loose.length) {
    orderLayout(cy, loose);
    const main = reached.boundingBox(), box = loose.boundingBox();
    loose.shift({x: main.x2 + COL_GAP - box.x1, y: main.y1 - box.y1});
  }
  return centre;
}
