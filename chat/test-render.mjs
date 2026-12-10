import fs from 'node:fs';
import { fileURLToPath } from 'node:url';

const pagePath = fileURLToPath(new URL('./index.html', import.meta.url));
const html = fs.readFileSync(pagePath, 'utf8');

function extract(name) {
  const start = html.indexOf(`function ${name}`);
  if (start < 0) throw new Error(`function ${name} not found`);
  const end = html.indexOf('\n}\n', start);
  if (end < 0) throw new Error(`function ${name} end not found`);
  return html.slice(start, end + 3);
}

const esc = (s) => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
// eslint-disable-next-line no-eval
const renderMarkdown = eval(`(${extract('renderMarkdown').replace('function renderMarkdown', 'function')})`);

const sample = '**粗体** 和 `代码`\n\n- 一\n- 二\n\n> 引用\n\n```js\nconsole.log(1)\n```';
const out = renderMarkdown(sample);
const checks = {
  bold: out.includes('<strong>粗体</strong>'),
  inlineCode: out.includes('<code>代码</code>'),
  list: out.includes('<ul>') && out.includes('<li>一</li>'),
  codeBlock: out.includes('<pre><code>'),
  quote: out.includes('<blockquote>'),
  esc: !renderMarkdown('<script>alert(1)</script>').includes('<script>'),
};
console.log(JSON.stringify(checks));
console.log(out.slice(0, 160).replace(/\n/g, '⏎'));
if (Object.values(checks).some(v => !v)) process.exit(1);
console.log('render_ok');
