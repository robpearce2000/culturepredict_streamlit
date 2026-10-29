/*
 * Text layers for reels 7 to 9 (recording only), drawn by the app in its own fonts as transparent PNGs in
 * marketing/reels/work/series/. series.py lays them over the montage cuts.
 *   node tools/video/reels/series.js
 */
'use strict';
const path = require('path');
const fs = require('fs');
const { chromium } = require('@playwright/test');
const ROOT = path.join(__dirname, '..', '..', '..');
const OUT = path.join(ROOT, 'marketing', 'reels', 'work', 'series');

const STYLE = `
html, body { margin: 0; background: transparent !important; overflow: hidden; }
body > :not(#l) { display: none !important; }
#l { position: fixed; inset: 0; font-family: var(--display, 'Lilita One'), sans-serif; text-align: center; }
.abs { position: absolute; left: 0; right: 0; }
.dark { display: inline-block; color: #fff; background: rgba(20,24,52,0.94); border: 8px solid #FFC93C; border-radius: 40px; box-shadow: 0 12px 0 rgba(0,0,0,0.4); padding: 12px 40px 22px; text-shadow: 0 5px 0 rgba(0,0,0,0.4); line-height: 1.02; font-size: 74px; max-width: 940px; box-sizing: border-box; }
.dark small { display: block; color: #FFC93C; font-size: 50px; letter-spacing: 0.02em; }
.pill { display: inline-block; font-family: var(--body, 'Nunito'), sans-serif; font-weight: 900; font-size: 58px; color: #1B1F3B; background: #FFF9F0; border: 6px solid #1B1F3B; border-radius: 999px; padding: 8px 40px 12px; box-shadow: 0 8px 0 rgba(0,0,0,0.35); }
.pill b { display: inline-block; min-width: 76px; margin-right: 18px; padding: 0 0 2px; color: #fff; background: #B83A06; border-radius: 999px; font-family: var(--display, 'Lilita One'), sans-serif; font-weight: 400; }
`;
const top = (small, big) => `<div class="abs" style="top:262px"><span class="dark"><small>${small}</small>${big}</span></div>`;
const pill = (t, n) => `<div class="abs" style="top:1290px"><span class="pill">${n ? `<b>${n}</b>` : ''}${t}</span></div>`;
const LAYERS = {
  // reel 7: save-for-Monday
  top7: top('TEACHERS', "Monday's starter, sorted"),
  p7_1: pill('4 whole-class game shows'), p7_2: pill('No prep. No logins.'), p7_3: pill('Any GCSE topic'),
  p7_4: pill('Just mini whiteboards'), p7_5: pill('Save this for Monday'),
  // reel 8: students send it to the teacher, teachers answer
  top8a: top('STUDENTS', 'send this to your teacher'), top8b: top('TEACHERS', 'yes, you can do this in class'),
  p8a: pill('Tag your teacher'), p8b: pill('Free to try on Tes'),
  // reel 9: pick a game
  top9: top('TEACHERS &amp; STUDENTS', 'which game would you pick?'),
  p9_1: pill('Over the Edge', 1), p9_2: pill('Outpace', 2), p9_3: pill('Category Clash', 3), p9_4: pill('Hex Hunt', 4), p9_5: pill('Comment 1, 2, 3 or 4')
};

(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1080, height: 1920 } });
  await page.goto('file://' + path.join(ROOT, 'dist', 'editions', 'showtime-mega-bundle.html'));
  await page.waitForFunction(() => window.CGB && CGB.brand);
  await page.addStyleTag({ content: STYLE });
  await page.evaluate(() => document.fonts.ready);
  for (const [name, html] of Object.entries(LAYERS)) {
    await page.evaluate(h => { const o = document.getElementById('l'); if (o) o.remove(); const d = document.createElement('div'); d.id = 'l'; d.innerHTML = h; document.body.appendChild(d); }, html);
    await page.waitForTimeout(150);
    await page.screenshot({ path: path.join(OUT, name + '.png'), omitBackground: true });
  }
  console.log('layers', Object.keys(LAYERS).length);
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
