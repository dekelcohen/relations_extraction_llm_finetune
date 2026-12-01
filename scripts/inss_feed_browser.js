// Reads INSS RSS feed pages through a HEADED Edge (corporate browser isolation blocks non-browser clients).
// Writes raw items {url,title,date,html} as JSONL; prints counts only.
//   NODE_PATH=<npm root -g>\@playwright\cli\node_modules node scripts/inss_feed_browser.js <out.jsonl> <firstPage> <lastPage>
const fs = require('fs');
const { chromium } = require('playwright');

(async () => {
  const [out, first = '1', last = '5'] = process.argv.slice(2);
  const b = await chromium.launch({ channel: 'msedge', headless: false });
  const p = await b.newPage();
  const fd = fs.openSync(out, 'w');
  for (let n = +first; n <= +last; n++) {
    const u = `https://www.inss.org.il/he/publication/feed/?paged=${n}`;
    let items = [];
    try {
      await p.goto(u, { waitUntil: 'load', timeout: 90000 });
      await p.waitForTimeout(4000);
      items = await p.evaluate(() => {
        let doc = document;
        if (!doc.querySelector('item')) {
          // XML may be shown as escaped text: re-parse it
          const src = document.documentElement.outerHTML.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');
          const m = src.match(/<rss[\s\S]*<\/rss>/);
          if (m) doc = new DOMParser().parseFromString(m[0], 'text/xml');
        }
        const g = (it, tag) => { const e = [...it.children].find(c => c.nodeName.toLowerCase() === tag); return e ? e.textContent.trim() : ''; };
        return [...doc.querySelectorAll('item')].map(it => ({
          url: g(it, 'link'), title: g(it, 'title'), date: g(it, 'pubdate'), html: g(it, 'content:encoded'),
        }));
      });
    } catch (e) { console.log('page', n, 'ERR', e.message.split('\n')[0]); }
    for (const it of items) fs.writeSync(fd, JSON.stringify(it) + '\n');
    console.log('page', n, 'items', items.length, 'with_html', items.filter(i => i.html.length > 1000).length);
    if (!items.length) break;
    await p.waitForTimeout(1500);
  }
  fs.closeSync(fd);
  await b.close();
})().catch(e => { console.error('ERR', e.message); process.exit(1); });
