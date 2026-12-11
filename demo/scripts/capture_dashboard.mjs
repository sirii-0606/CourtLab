import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DEMO_ROOT = path.resolve(__dirname, '..');
const REPO_ROOT = path.resolve(DEMO_ROOT, '..');
const ASSETS_DIR = path.join(DEMO_ROOT, 'public', 'assets');
const BASE_URL = process.env.COURT_LAB_URL || 'http://127.0.0.1:8765';

function copyFile(src, destName) {
  const dest = path.join(ASSETS_DIR, destName);
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  fs.copyFileSync(src, dest);
}

async function capture() {
  fs.mkdirSync(ASSETS_DIR, { recursive: true });

  // Copy real media assets from the repo into demo/public/assets
  copyFile(path.join(REPO_ROOT, 'data/testing/videos/sabalenka-zheng-2024.mp4'), 'sabalenka-zheng-2024.mp4');
  copyFile(path.join(REPO_ROOT, 'data/testing/videos/alcaraz-wu-2026.mp4'), 'alcaraz-wu-2026.mp4');
  copyFile(path.join(REPO_ROOT, 'artifacts/v4.2/pose/000000.jpg'), 'alcaraz-pose.jpg');
  copyFile(path.join(REPO_ROOT, 'artifacts/v4.2/pose/000001.jpg'), 'sabalenka-pose.jpg');
  copyFile(path.join(REPO_ROOT, 'artifacts/v4.2/held-out-embeddings.png'), 'held-out-embeddings.png');

  const jobDir = path.join(REPO_ROOT, 'runs/dashboard/96c5052f4bf348c884314cc9e902b228');
  copyFile(path.join(jobDir, 'input.mp4'), 'sample-upload.mp4');
  copyFile(path.join(jobDir, 'contact.jpg'), 'sample-contact.jpg');
  copyFile(path.join(jobDir, 'placement.png'), 'sample-placement.png');
  for (const idx of ['00', '05', '11', '15']) {
    copyFile(path.join(jobDir, 'frames', `${idx}.jpg`), `phase-${idx}.jpg`);
  }

  const browser = await chromium.launch({
    channel: 'chrome',
    headless: true,
    args: ['--no-sandbox', '--disable-gpu'],
  });
  try {
    const context = await browser.newContext({ viewport: { width: 1600, height: 900 }, deviceScaleFactor: 1.5 });
    const page = await context.newPage();

    // 1. Held-out Evaluation overview
    await page.goto(`${BASE_URL}/`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('#rows tr button.clip-button');
    await page.waitForTimeout(800);
    await page.screenshot({ path: path.join(ASSETS_DIR, 'eval-overview.png') });

    // 2. Select Sabalenka clip and expand Scoring details & Neighbors
    const sabalenkaBtn = page.locator('#rows button.clip-button', { hasText: 'sabalenka-zheng-2024' });
    if (await sabalenkaBtn.count()) {
      await sabalenkaBtn.first().click();
      await page.waitForTimeout(400);
    }
    await page.evaluate(() => {
      document.querySelectorAll('#detail details.neighbors').forEach((d) => { d.open = true; });
    });
    await page.waitForTimeout(400);
    await page.screenshot({ path: path.join(ASSETS_DIR, 'eval-detail.png') });

    // 3. Open saved upload with full Explainability Studio telemetry
    await page.goto(`${BASE_URL}/#placement/96c5052f4bf348c884314cc9e902b228`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('#place-studio canvas[data-el="main-canvas"]');
    await page.waitForTimeout(1400);

    // Capture top of placement page + placement result
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.waitForTimeout(300);
    await page.screenshot({ path: path.join(ASSETS_DIR, 'placement-result.png') });

    // Scroll to Explainability Studio (Multi-layer CV Canvas + DINOv3 Explorer)
    await page.locator('#place-studio .studio-grid-top').scrollIntoViewIfNeeded();
    await page.waitForTimeout(500);
    await page.screenshot({ path: path.join(ASSETS_DIR, 'studio-top.png') });

    // Toggle Raw | AI Split on for contrast capture
    const splitToggle = page.locator('#place-studio input[data-ctl="splitView"]');
    await splitToggle.check();
    await page.waitForTimeout(500);
    await page.screenshot({ path: path.join(ASSETS_DIR, 'studio-split.png') });
    await splitToggle.uncheck();

    // Scroll to Kinematics Scrubber + Court View
    await page.locator('#place-studio .curve-canvas').scrollIntoViewIfNeeded();
    await page.waitForTimeout(500);
    await page.screenshot({ path: path.join(ASSETS_DIR, 'studio-timeline.png') });

    await page.locator('#place-studio .studio-grid-mid').scrollIntoViewIfNeeded();
    await page.waitForTimeout(500);
    await page.screenshot({ path: path.join(ASSETS_DIR, 'studio-court.png') });

    console.log('Captured all real Court Lab screenshots to demo/public/assets/');
  } finally {
    await browser.close();
  }
}

capture().catch((err) => {
  console.error(err);
  process.exit(1);
});
