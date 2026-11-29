/* Ctrl+Z takes back the viewer's last change to a page and Ctrl+Shift+Z puts it back again. `read` returns the
   page's changeable state as plain data, `write` puts such data back, and the page calls the returned record()
   just before each change. A record that ends up changing nothing is passed over, so a click on a node that was
   not dragged costs no keypress. A page that is rebuilt in place passes the same `history` to each build, so
   the steps outlive the rebuild, and the build's `signal` to drop the old build's key handler. */
function undoHistory(read, write, {history = {back: [], forward: []}, signal} = {}) {
  const now = () => JSON.stringify(read());
  addEventListener("keydown", e => {
    if (!(e.ctrlKey || e.metaKey) || e.altKey || e.key.toLowerCase() !== "z") return;
    if (e.target.closest?.("textarea, input:not([type=checkbox], [type=radio], [type=range])")) return;
    e.preventDefault();
    const [from, to] = e.shiftKey ? [history.forward, history.back] : [history.back, history.forward];
    const current = now();
    while (from.length && from.at(-1) === current) from.pop();
    if (!from.length) return;
    to.push(current);
    write(JSON.parse(from.pop()));
  }, {signal});
  return () => { history.back.push(now()); history.forward.length = 0; };
}
