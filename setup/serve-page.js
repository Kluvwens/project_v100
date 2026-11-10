// Tiny static file server for the compare pages in outputs/ (used by .claude/launch.json, so the app's browser pane can
// script-test them: file:// pages cannot be). node serve-page.js FOLDER PORT; "/" serves compare.html.
const http = require("http"), fs = require("fs"), path = require("path");
const root = process.argv[2], port = +process.argv[3];
const types = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".jpg": "image/jpeg", ".png": "image/png", ".mp4": "video/mp4"};
http.createServer((q, r) => {
  const p = path.join(root, decodeURIComponent(q.url.split("?")[0]).replace(/^\/+/, "") || "compare.html");
  if (!p.startsWith(root)) return r.writeHead(403).end();
  fs.readFile(p, (e, d) => {
    if (e) return r.writeHead(404).end();
    const head = {"Content-Type": types[path.extname(p)] || "application/octet-stream", "Accept-Ranges": "bytes"};
    // byte ranges: browsers only let you seek in a video if the server answers them
    const m = /^bytes=(\d*)-(\d*)$/.exec(q.headers.range || "");
    if (!m) return r.writeHead(200, head).end(d);
    const start = m[1] ? +m[1] : Math.max(0, d.length - +m[2]), end = m[1] && m[2] ? Math.min(+m[2], d.length - 1) : d.length - 1;
    if (start > end) return r.writeHead(416, {"Content-Range": `bytes */${d.length}`}).end();
    r.writeHead(206, {...head, "Content-Range": `bytes ${start}-${end}/${d.length}`}).end(d.subarray(start, end + 1));
  });
}).listen(port, "127.0.0.1");
