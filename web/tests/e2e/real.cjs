// Real deployment smoke; owns a separate browser context and only its request.
const { chromium } = require('playwright');
const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const root = path.resolve(__dirname, '../../..');
const base = process.env.LAYERFERRY_URL || 'http://127.0.0.1:8083';
const reportPath = process.env.LAYERFERRY_UI_REPORT || path.join(root, 'reports/chat-live-ui.json');
const report = { checks: [], passed: false, base_url: base, started_at: new Date().toISOString() };
let browser;
async function until(check, timeout = 120000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) { if (await check()) return; await new Promise(resolve => setTimeout(resolve, 100)); }
  throw new Error('Real UI did not reach its expected state');
}
(async () => {
  await fs.mkdir(path.join(root, 'reports/screenshots'), { recursive: true });
  const about = await (await fetch(base + '/api/about')).json();
  const version = JSON.parse(await fs.readFile(path.join(root, 'web/package.json'), 'utf8')).version;
  assert.equal(about.version, version);
  assert.equal((await (await fetch(base + '/health')).json()).ready, true);
  report.deployment = { version: about.version, model: about.model, expert_execution: about.expert_execution,
    cache: about.expert_cache, cpu_backend: { native_threads: about.cpu_backend.native_threads, implementation: about.cpu_backend.implementation } };
  report.checks.push({ name: 'current_version_model_and_profile', passed: true });
  const monitorResponses = await Promise.all(['/api/status', '/api/metrics', '/api/requests'].map(async endpoint =>
    (await fetch(base + endpoint)).json()));
  assert.match(about.instance_id, /^[a-f0-9]{32}$/);
  assert.ok(monitorResponses.every(response => response.instance_id === about.instance_id));
  report.deployment.instance_id = about.instance_id;
  report.checks.push({ name: 'monitor_endpoints_share_service_instance', passed: true });
  browser = await chromium.launch({ headless: true, channel: process.env.LAYERFERRY_BROWSER_CHANNEL || 'chrome' });
  const context = await browser.newContext({ viewport: { width: 1440, height: 1100 } });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(base);
  await page.getByRole('spinbutton', { name: /輸出 token 上限/ }).fill('8');
  await page.getByRole('spinbutton', { name: /Temperature/ }).fill('0');
  await page.getByRole('spinbutton', { name: /Top K/ }).fill('0');
  await page.getByRole('spinbutton', { name: /Seed/ }).fill('42');
  const prompt = 'What is the capital of France? Answer briefly.';
  const previewResponse = page.waitForResponse(response => {
    if (!response.url().endsWith('/api/token-budget') || response.status() !== 200) return false;
    const request = response.request().postDataJSON();
    return request.max_tokens === 8 && request.messages.at(-1).content === prompt;
  });
  await page.getByRole('textbox', { name: '輸入訊息', exact: true }).fill(prompt);
  const preview = await (await previewResponse).json();
  assert.equal(preview.fits, true);
  await until(async () => (await page.getByLabel('Context 預算', { exact: true }).innerText()).includes('預留輸出 8'));
  report.preview = preview;
  report.checks.push({ name: 'actual_tokenizer_budget_display', passed: true });
  const navigation = page.getByRole('navigation', { name: '主要導覽' });
  for (const tab of ['監控', '關於']) {
    await navigation.getByRole('button', { name: tab, exact: true }).click();
    await navigation.getByRole('button', { name: '聊天', exact: true }).click();
    assert.equal(await page.getByRole('textbox', { name: '輸入訊息', exact: true }).inputValue(), prompt);
  }
  await until(async () => (await page.getByLabel('Context 預算', { exact: true }).innerText()).includes('預留輸出 8'));
  report.checks.push({ name: 'real_chat_draft_survives_monitor_and_about', passed: true });
  const responsePromise = page.waitForResponse(response => response.url().endsWith('/v1/chat/completions') && response.status() === 200);
  await page.getByRole('button', { name: '送出訊息', exact: true }).click();
  const response = await responsePromise;
  const requestId = response.headers()['x-request-id'];
  await until(async () => (await page.getByLabel('模型回答', { exact: true }).innerText()).includes('已完成'));
  const answer = await page.getByLabel('模型回答', { exact: true }).locator('.markdown').innerText();
  assert.ok(answer.trim());
  const rows = (await (await fetch(base + '/api/requests?limit=100')).json()).data;
  const request = rows.find(row => row.id === requestId);
  assert.equal(request.status, 'completed'); assert.equal(request.source, 'web');
  assert.equal(request.prompt_tokens, preview.prompt_tokens);
  assert.ok(request.completion_tokens > 0 && request.completion_tokens <= 8);
  report.answer = answer; report.request = request;
  report.checks.push({ name: 'real_stream_and_usage_matches_preflight', passed: true });
  await until(async () => (await page.getByLabel('Context 預算', { exact: true }).innerText()).includes('輸入'));
  await page.screenshot({ path: path.join(root, 'reports/screenshots/chat-' + version + '-real.png'), fullPage: true });
  await until(() => page.evaluate(() => new Promise(resolve => {
    const open = indexedDB.open('layerferry', 1); open.onsuccess = () => {
      const db = open.result, read = db.transaction('conversations').objectStore('conversations').getAll();
      read.onsuccess = () => { db.close(); resolve(read.result.some(chat => chat.messages.some(message => message.phase === 'completed'))); };
    };
  })));
  await page.reload();
  await until(async () => (await page.getByLabel('模型回答', { exact: true }).locator('.markdown').innerText()) === answer);
  report.checks.push({ name: 'real_answer_saved_and_restored', passed: true });
  await page.getByRole('button', { name: '監控', exact: true }).click();
  await page.getByRole('heading', { name: 'CPU／GPU 專家分工', exact: true }).waitFor();
  await page.screenshot({ path: path.join(root, 'reports/screenshots/chat-' + version + '-monitor.png'), fullPage: true });
  report.checks.push({ name: 'monitor_still_displays_hybrid_engine', passed: true });
  await page.getByRole('button', { name: '關於', exact: true }).click();
  await page.getByRole('heading', { name: 'CPU 專家與混合排程設定', exact: true }).waitFor();
  assert.ok((await page.locator('main').innerText()).includes(version));
  report.checks.push({ name: 'about_current_version_and_cpu_settings', passed: true });
  assert.deepEqual(errors, []);
  report.page_errors = errors;
  report.final_status = await (await fetch(base + '/api/status')).json();
  assert.equal(report.final_status.ready, true);
  report.passed = true;
  console.log(JSON.stringify({ passed: true, checks: report.checks.length, answer, input_tokens: preview.prompt_tokens, completion_tokens: request.completion_tokens }));
  await context.close();
})().catch(error => { report.error = error.stack; process.exitCode = 1; console.error(error); }).finally(async () => {
  await browser?.close();
  report.finished_at = new Date().toISOString();
  await fs.writeFile(reportPath, JSON.stringify(report, null, 2));
});
