// Isolated browser journeys against a deterministic local HTTP fixture.
const { chromium } = require('playwright');
const { spawn } = require('node:child_process');
const net = require('node:net');
const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const root = path.resolve(__dirname, '../../..');
const artifacts = path.join(root, 'web/test-results/chat');
const report = { fixture: 'deterministic HTTP; no GPU inference', checks: [], passed: false };
let server, browser, serverLog = '';
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
async function until(check, timeout = 10000) {
  const deadline = Date.now() + timeout;
  let last;
  while (Date.now() < deadline) {
    try { const result = await check(); if (result) return result; } catch (error) { last = error; }
    await pause(50);
  }
  throw last ?? new Error('Timed out waiting for visible state');
}
async function freePort() {
  const socket = net.createServer();
  await new Promise(resolve => socket.listen(0, '127.0.0.1', resolve));
  const port = socket.address().port;
  await new Promise(resolve => socket.close(resolve));
  return port;
}
async function savedChats(page) {
  return page.evaluate(() => new Promise((resolve, reject) => {
    const request = indexedDB.open('layerferry', 1);
    request.onerror = () => reject(request.error);
    request.onsuccess = () => {
      const db = request.result;
      const read = db.transaction('conversations').objectStore('conversations').getAll();
      read.onsuccess = () => { db.close(); resolve(read.result); };
      read.onerror = () => { db.close(); reject(read.error); };
    };
  }));
}
async function budgetReady(page) {
  await until(async () => /Context [\d,]+ \/ [\d,]+/.test(await page.getByLabel('Context 預算', { exact: true }).innerText()));
}
async function send(page, text) {
  await page.getByRole('textbox', { name: '輸入訊息', exact: true }).fill(text);
  await budgetReady(page);
  const button = page.getByRole('button', { name: '送出訊息', exact: true });
  await until(() => button.isEnabled());
  await button.click();
  await until(async () => (await page.getByLabel('模型回答', { exact: true }).last().innerText()).includes('已完成'));
}
async function rename(page, title) {
  await page.getByRole('button', { name: '改名', exact: true }).click();
  await page.getByRole('dialog', { name: '重新命名對話' }).getByRole('textbox', { name: '對話名稱' }).fill(title);
  await page.getByRole('button', { name: '儲存名稱', exact: true }).click();
}
async function caseRun(name, url, check, viewport = { width: 1366, height: 1000 }) {
  const context = await browser.newContext({ viewport, acceptDownloads: true });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  try {
    await page.goto(url);
    await budgetReady(page);
    await check(page);
    assert.deepEqual(errors, []);
    await page.screenshot({ path: path.join(artifacts, name + '.png'), fullPage: true });
    report.checks.push({ name, passed: true });
    console.log('PASS ' + name);
  } catch (error) {
    await page.screenshot({ path: path.join(artifacts, name + '-failed.png'), fullPage: true }).catch(() => {});
    report.checks.push({ name, passed: false, error: error.stack, pageErrors: errors });
    throw error;
  } finally { await context.close(); }
}
(async () => {
  await fs.mkdir(artifacts, { recursive: true });
  const port = await freePort(), url = 'http://127.0.0.1:' + port;
  const python = process.env.LAYERFERRY_PYTHON || path.join(root, process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python');
  server = spawn(python, [path.join(__dirname, 'server.py'), '--port', String(port)], { cwd: root, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
  server.stdout.on('data', data => { serverLog = (serverLog + data).slice(-8000); });
  server.stderr.on('data', data => { serverLog = (serverLog + data).slice(-8000); });
  server.on('error', error => { serverLog += error.message; });
  await until(async () => { if (server.exitCode !== null) throw new Error(serverLog); return (await fetch(url + '/health')).ok; }, 15000);
  browser = await chromium.launch({ headless: true, channel: process.env.LAYERFERRY_BROWSER_CHANNEL || 'chrome' });

  if (process.argv.includes('--budget-only')) {
    await require('./budget.cjs')({ root, caseRun, freePort, until, pause, report });
    report.passed = report.checks.every(check => check.passed);
    return;
  }

  await caseRun('draft-navigation-and-send', url, async page => {
    const input = page.getByRole('textbox', { name: '輸入訊息', exact: true });
    const text = '保留這份草稿，再送出一次。', fileText = '附件也要保留。';
    const expected = text + '\n\n文字附件：draft-notes.md\n\n' + fileText;
    const bodies = [];
    page.on('request', request => { if (request.url().endsWith('/v1/chat/completions')) bodies.push(request.postDataJSON()); });
    await input.fill(text);
    await page.locator('.composer input[type=file]').setInputFiles({ name: 'draft-notes.md', mimeType: 'text/markdown', buffer: Buffer.from(fileText) });
    await until(() => page.locator('.attachment-chip').isVisible());
    const navigation = page.getByRole('navigation', { name: '主要導覽' });
    for (const tab of ['監控', '關於']) {
      await navigation.getByRole('button', { name: tab, exact: true }).click();
      await navigation.getByRole('button', { name: '聊天', exact: true }).click();
      assert.equal(await input.inputValue(), text);
      assert.ok((await page.locator('.attachment-chip').innerText()).includes('draft-notes.md'));
    }
    assert.equal(bodies.length, 0);
    await budgetReady(page);
    const button = page.getByRole('button', { name: '送出訊息', exact: true });
    await until(() => button.isEnabled()); await button.click();
    await until(async () => (await page.getByLabel('模型回答', { exact: true }).innerText()).includes('已完成'));
    assert.equal(bodies.length, 1); assert.equal(bodies[0].messages.at(-1).content, expected);
    await navigation.getByRole('button', { name: '監控', exact: true }).click();
    await navigation.getByRole('button', { name: '聊天', exact: true }).click();
    assert.equal(await input.inputValue(), ''); assert.equal(await page.locator('.attachment-chip').count(), 0);
  });
  await caseRun('independent-conversation-drafts', url, async page => {
    const input = page.getByRole('textbox', { name: '輸入訊息', exact: true });
    const chats = page.getByRole('navigation', { name: '已保存對話' });
    await rename(page, 'Draft A'); await input.fill('Draft text A');
    await page.locator('.composer input[type=file]').setInputFiles({ name: 'a.md', mimeType: 'text/markdown', buffer: Buffer.from('Attachment A') });
    await until(() => page.locator('.attachment-chip').isVisible());
    await page.getByRole('button', { name: '新對話', exact: true }).click();
    assert.equal(await input.inputValue(), ''); assert.equal(await page.locator('.attachment-chip').count(), 0);
    await rename(page, 'Draft B'); await input.fill('Draft text B');
    await page.locator('.composer input[type=file]').setInputFiles({ name: 'b.md', mimeType: 'text/markdown', buffer: Buffer.from('Attachment B') });
    await until(() => page.locator('.attachment-chip').isVisible());
    await chats.getByRole('button', { name: /Draft A/ }).click();
    assert.equal(await input.inputValue(), 'Draft text A'); assert.ok((await page.locator('.attachment-chip').innerText()).includes('a.md'));
    await chats.getByRole('button', { name: /Draft B/ }).click();
    assert.equal(await input.inputValue(), 'Draft text B'); assert.ok((await page.locator('.attachment-chip').innerText()).includes('b.md'));
    await chats.getByRole('button', { name: /Draft A/ }).click();
    await page.getByRole('button', { name: '刪除對話', exact: true }).click();
    await page.getByRole('button', { name: '確認刪除', exact: true }).click();
    assert.equal(await input.inputValue(), 'Draft text B'); assert.ok((await page.locator('.attachment-chip').innerText()).includes('b.md'));
  });
  await caseRun('preflight-draft-restores-after-navigation', url, async page => {
    const input = page.getByRole('textbox', { name: '輸入訊息', exact: true });
    const text = 'Keep this preflight draft';
    await input.fill(text);
    const preview = page.waitForResponse(response => response.url().endsWith('/api/token-budget') && response.request().postDataJSON().messages.at(-1).content.includes('preflight.md'));
    await page.locator('.composer input[type=file]').setInputFiles({ name: 'preflight.md', mimeType: 'text/markdown', buffer: Buffer.from('Keep preflight attachment') });
    await preview; await budgetReady(page);
    let release; const gate = new Promise(resolve => { release = resolve; }); let blocked = false, rejected = false, generations = 0;
    page.on('request', request => { if (request.url().endsWith('/v1/chat/completions')) generations++; });
    await page.route('**/api/token-budget', async route => {
      if (rejected) return route.continue();
      blocked = true; await gate; rejected = true;
      const request = route.request().postDataJSON();
      await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ model: request.model, tokenizer: 'model_chat_template',
        prompt_tokens: 100, max_tokens: request.max_tokens, max_context: 64, total_tokens: 100 + request.max_tokens,
        remaining_tokens: 0, excess_tokens: 100 + request.max_tokens - 64, fits: false }) });
    });
    await page.getByRole('button', { name: '送出訊息', exact: true }).click(); await until(() => blocked);
    const navigation = page.getByRole('navigation', { name: '主要導覽' });
    await navigation.getByRole('button', { name: '監控', exact: true }).click();
    await navigation.getByRole('button', { name: '關於', exact: true }).click();
    await navigation.getByRole('button', { name: '聊天', exact: true }).click();
    assert.equal(await page.getByRole('button', { name: '停止生成', exact: true }).count(), 1);
    release();
    await until(async () => (await input.inputValue()) === text && (await page.getByRole('alert').allTextContents()).some(value => value.includes('Context 超限')));
    assert.ok((await page.locator('.attachment-chip').innerText()).includes('preflight.md'));
    assert.equal(generations, 0); assert.equal(await page.getByLabel('使用者訊息', { exact: true }).count(), 0);
  });
  await caseRun('pending-attachment-stays-with-original-chat', url, async page => {
    await rename(page, 'Slow attachment A');
    await page.evaluate(() => {
      const original = File.prototype.arrayBuffer;
      const gate = new Promise(resolve => { window.releaseDraftAttachment = resolve; });
      File.prototype.arrayBuffer = async function() { if (this.name === 'slow.md') await gate; return original.call(this); };
    });
    const input = page.getByRole('textbox', { name: '輸入訊息', exact: true });
    await input.fill('Original slow draft');
    await page.locator('.composer input[type=file]').setInputFiles({ name: 'slow.md', mimeType: 'text/markdown', buffer: Buffer.from('Delayed attachment A') });
    await until(() => input.isDisabled());
    const navigation = page.getByRole('navigation', { name: '主要導覽' });
    await navigation.getByRole('button', { name: '監控', exact: true }).click();
    await navigation.getByRole('button', { name: '聊天', exact: true }).click();
    assert.equal(await input.isDisabled(), true); assert.equal(await page.getByRole('button', { name: '送出訊息', exact: true }).isDisabled(), true);
    await page.getByRole('button', { name: '新對話', exact: true }).click(); await rename(page, 'Independent draft B');
    await input.fill('Independent text B'); await page.evaluate(() => window.releaseDraftAttachment());
    await page.getByRole('navigation', { name: '已保存對話' }).getByRole('button', { name: /Slow attachment A/ }).click();
    await until(() => page.locator('.attachment-chip').isVisible());
    assert.equal(await input.inputValue(), 'Original slow draft'); assert.ok((await page.locator('.attachment-chip').innerText()).includes('slow.md'));
    await page.getByRole('navigation', { name: '已保存對話' }).getByRole('button', { name: /Independent draft B/ }).click();
    assert.equal(await input.inputValue(), 'Independent text B'); assert.equal(await page.locator('.attachment-chip').count(), 0);
  });
  await caseRun('deleted-chat-ignores-late-attachment', url, async page => {
    await page.evaluate(() => {
      const original = File.prototype.arrayBuffer;
      const gate = new Promise(resolve => { window.releaseDeletedAttachment = resolve; });
      File.prototype.arrayBuffer = async function() { if (this.name === 'deleted.md') await gate; return original.call(this); };
    });
    const input = page.getByRole('textbox', { name: '輸入訊息', exact: true });
    await input.fill('Deleted draft');
    await page.locator('.composer input[type=file]').setInputFiles({ name: 'deleted.md', mimeType: 'text/markdown', buffer: Buffer.from([0xff]) });
    await until(() => input.isDisabled());
    await page.getByRole('button', { name: '刪除對話', exact: true }).click();
    await page.getByRole('button', { name: '確認刪除', exact: true }).click();
    await input.fill('Replacement draft'); await page.evaluate(() => window.releaseDeletedAttachment()); await pause(100);
    assert.equal(await input.inputValue(), 'Replacement draft'); assert.equal(await page.locator('.attachment-chip').count(), 0);
    assert.equal(await page.getByRole('alert').count(), 0); assert.equal(await input.isEnabled(), true);
    await until(async () => (await savedChats(page)).length === 1);
  });
  await caseRun('overflow-draft-recovery', url, async page => {
    let requests = 0;
    page.on('request', request => { if (request.url().endsWith('/v1/chat/completions')) requests++; });
    const text = 'x'.repeat(1100), input = page.getByRole('textbox', { name: '輸入訊息', exact: true });
    await input.fill(text);
    await until(async () => (await page.getByLabel('Context 預算', { exact: true }).innerText()).includes('Context 超限'));
    assert.equal(await page.getByRole('button', { name: '送出訊息', exact: true }).isDisabled(), true);
    assert.equal(await input.inputValue(), text);
    assert.equal(await page.getByLabel('使用者訊息', { exact: true }).count(), 0);
    assert.equal(requests, 0);
    await send(page, 'Short question');
    assert.equal(requests, 1);
  });
  await caseRun('fresh-preflight-keeps-draft', url, async page => {
    const input = page.getByRole('textbox', { name: '輸入訊息', exact: true });
    await input.fill('stale preview'); await budgetReady(page);
    let reject = true, generations = 0;
    await page.route('**/api/token-budget', async route => {
      if (!reject) return route.continue();
      reject = false;
      const request = route.request().postDataJSON();
      const result = { model: request.model, tokenizer: 'model_chat_template', prompt_tokens: 100, max_tokens: request.max_tokens,
        max_context: 64, total_tokens: 100 + request.max_tokens, remaining_tokens: 0, excess_tokens: 100 + request.max_tokens - 64, fits: false };
      await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(result) });
    });
    page.on('request', request => { if (request.url().endsWith('/v1/chat/completions')) generations++; });
    await page.getByRole('button', { name: '送出訊息', exact: true }).click();
    await until(async () => (await input.inputValue()) === 'stale preview' && (await page.getByRole('alert').allTextContents()).some(text => text.includes('Context 超限')));
    assert.equal(generations, 0); assert.equal(await page.getByLabel('使用者訊息', { exact: true }).count(), 0);
  });
  await caseRun('rejected-turn-does-not-poison-history', url, async page => {
    let fail = true; const bodies = [];
    await page.route('**/v1/chat/completions', async route => {
      bodies.push(route.request().postDataJSON());
      if (!fail) return route.continue();
      fail = false;
      await route.fulfill({ status: 429, contentType: 'application/json', body: JSON.stringify({ error: { message: 'Queue full fixture', code: 'queue_full' } }) });
    });
    await page.getByRole('textbox', { name: '輸入訊息', exact: true }).fill('Rejected question');
    await budgetReady(page); await page.getByRole('button', { name: '送出訊息', exact: true }).click();
    await until(async () => (await page.getByLabel('使用者訊息', { exact: true }).innerText()).includes('未納入'));
    await send(page, 'Next question');
    assert.deepEqual(bodies[1].messages, [{ role: 'user', content: 'Next question' }]);
  });
  await caseRun('edit-regenerate-and-preserve-on-rejection', url, async page => {
    await send(page, 'Original question');
    const original = await page.getByLabel('模型回答', { exact: true }).locator('.markdown').innerText();
    await page.getByLabel('使用者訊息', { exact: true }).getByRole('button', { name: '編輯', exact: true }).click();
    const edit = page.getByRole('textbox', { name: '編輯訊息', exact: true });
    await edit.fill('x'.repeat(1100)); await page.getByRole('button', { name: '儲存並重新送出', exact: true }).click();
    await until(async () => (await page.getByRole('alert').allTextContents()).some(text => text.includes('Context 超限')));
    assert.equal(await edit.inputValue(), 'x'.repeat(1100));
    assert.equal(await page.getByLabel('模型回答', { exact: true }).locator('.markdown').innerText(), original);
    await edit.fill('Edited question'); await page.getByRole('button', { name: '儲存並重新送出', exact: true }).click();
    await until(async () => await page.getByRole('textbox', { name: '編輯訊息', exact: true }).count() === 0);
    assert.equal(await page.getByLabel('使用者訊息', { exact: true }).count(), 1);
    assert.equal(await page.getByLabel('模型回答', { exact: true }).count(), 1);
    const edited = await page.getByLabel('模型回答', { exact: true }).locator('.markdown').innerText();
    assert.notEqual(edited, original);
    await page.getByRole('button', { name: '重新生成', exact: true }).click();
    await until(async () => (await page.getByLabel('模型回答', { exact: true }).locator('.markdown').innerText()) !== edited && (await page.getByLabel('模型回答', { exact: true }).innerText()).includes('已完成'));
    assert.equal(await page.getByLabel('使用者訊息', { exact: true }).count(), 1);
  });
  await caseRun('retry-http-rejection-keeps-original', url, async page => {
    await send(page, 'Keep original question');
    const original = await page.getByLabel('模型回答', { exact: true }).locator('.markdown').innerText();
    let fail = true;
    await page.route('**/v1/chat/completions', async route => {
      if (!fail) return route.continue();
      fail = false;
      await route.fulfill({ status: 429, contentType: 'application/json', body: JSON.stringify({ error: { message: 'Retry queue full fixture' } }) });
    });
    await page.getByRole('button', { name: '重新生成', exact: true }).click();
    await until(async () => (await page.getByRole('alert').allTextContents()).some(text => text.includes('Retry queue full')));
    assert.equal(await page.getByLabel('模型回答', { exact: true }).locator('.markdown').innerText(), original);
    assert.equal(await page.getByLabel('使用者訊息', { exact: true }).count(), 1);
    await page.getByRole('button', { name: '重新生成', exact: true }).click();
    await until(async () => (await page.getByLabel('模型回答', { exact: true }).locator('.markdown').innerText()) !== original && (await page.getByLabel('模型回答', { exact: true }).innerText()).includes('已完成'));
  });
  await caseRun('edit-older-turn-replaces-future', url, async page => {
    await send(page, 'First original'); await send(page, 'Later question');
    const first = page.getByLabel('使用者訊息', { exact: true }).first();
    await first.getByRole('button', { name: '編輯', exact: true }).click();
    await page.getByRole('textbox', { name: '編輯訊息', exact: true }).fill('First edited');
    await page.getByRole('button', { name: '儲存並重新送出', exact: true }).click();
    await until(async () => await page.getByLabel('使用者訊息', { exact: true }).count() === 1 && (await page.getByLabel('模型回答', { exact: true }).innerText()).includes('已完成'));
    assert.ok((await page.getByLabel('使用者訊息', { exact: true }).innerText()).includes('First edited'));
    await until(async () => (await savedChats(page))[0].messages.length === 2);
  });
  await caseRun('exclude-remove-and-reload', url, async page => {
    await send(page, 'First question'); await send(page, 'Second question');
    await budgetReady(page);
    const before = await page.getByLabel('Context 預算', { exact: true }).innerText();
    await page.getByLabel('使用者訊息', { exact: true }).first().getByRole('button', { name: '排除 Context', exact: true }).click();
    await until(async () => (await page.getByLabel('Context 預算', { exact: true }).innerText()) !== before && (await page.getByLabel('Context 預算', { exact: true }).innerText()).includes('輸入'));
    await until(async () => (await savedChats(page))[0].messages[0].contextExcluded === true);
    await page.reload(); await budgetReady(page);
    assert.equal(await page.getByRole('button', { name: '納入 Context', exact: true }).count(), 1);
    page.on('dialog', dialog => dialog.accept());
    await page.getByLabel('使用者訊息', { exact: true }).first().getByRole('button', { name: '移除此輪', exact: true }).click();
    await until(async () => await page.getByLabel('使用者訊息', { exact: true }).count() === 1);
    await until(async () => (await savedChats(page))[0].messages.length === 2);
    await page.reload(); await budgetReady(page);
    assert.equal(await page.getByLabel('使用者訊息', { exact: true }).count(), 1);
  });
  await caseRun('rename-delete-persistence', url, async page => {
    await page.getByRole('button', { name: '改名', exact: true }).click();
    await page.getByRole('dialog', { name: '重新命名對話' }).getByRole('textbox', { name: '對話名稱' }).fill('Renamed chat');
    await page.getByRole('button', { name: '儲存名稱', exact: true }).click();
    await until(async () => (await savedChats(page)).some(chat => chat.title === 'Renamed chat'));
    await page.reload(); await budgetReady(page);
    assert.equal(await page.getByRole('heading', { name: 'Renamed chat', exact: true }).count(), 1);
    await send(page, 'Question after rename');
    assert.equal(await page.getByRole('heading', { name: 'Renamed chat', exact: true }).count(), 1);
    await page.getByRole('button', { name: '刪除對話', exact: true }).click();
    await page.getByRole('button', { name: '確認刪除', exact: true }).click();
    await until(async () => { const saved = await savedChats(page); return saved.length === 1 && saved[0].title === '新對話'; });
    await page.reload(); await budgetReady(page);
    assert.equal(await page.getByRole('navigation', { name: '已保存對話' }).getByRole('button').count(), 1);
  });
  await caseRun('json-backup-import-and-invalid-file', url, async page => {
    await send(page, 'Backup question');
    const download = page.waitForEvent('download'); await page.getByRole('button', { name: 'JSON 備份', exact: true }).click();
    const file = path.join(artifacts, 'backup.json'); await (await download).saveAs(file);
    const backup = JSON.parse(await fs.readFile(file, 'utf8')); assert.equal(backup.version, 1);
    await page.getByRole('button', { name: '新對話', exact: true }).click();
    await page.getByLabel('匯入 JSON 備份', { exact: true }).setInputFiles(file);
    await until(async () => (await page.getByRole('status').allTextContents()).some(text => text.includes('已新增匯入')));
    assert.equal(await page.getByRole('navigation', { name: '已保存對話' }).getByRole('button').count(), 3);
    assert.equal(await page.getByLabel('使用者訊息', { exact: true }).count(), 1);
    const count = await page.getByRole('navigation', { name: '已保存對話' }).getByRole('button').count();
    await page.getByLabel('匯入 JSON 備份', { exact: true }).setInputFiles({ name: 'invalid.json', mimeType: 'application/json', buffer: Buffer.from('{}') });
    await until(async () => (await page.getByRole('alert').allTextContents()).some(text => text.includes('備份')));
    assert.equal(await page.getByRole('navigation', { name: '已保存對話' }).getByRole('button').count(), count);
    await until(async () => (await savedChats(page)).length === 3);
  });
  await caseRun('501-conversations-own-backup-roundtrip', url, async page => {
    const chats = Array.from({ length: 500 }, (_, index) => ({ id: 'source-' + index, title: 'Chat ' + index, created: 1, updated: 1, messages: [] }));
    await page.getByLabel('匯入 JSON 備份', { exact: true }).setInputFiles({ name: '500-chats.json', mimeType: 'application/json',
      buffer: Buffer.from(JSON.stringify({ format: 'layerferry.conversations', version: 1, conversations: chats })) });
    await until(async () => (await savedChats(page)).length === 501);
    const downloaded = page.waitForEvent('download'); await page.getByRole('button', { name: 'JSON 備份', exact: true }).click();
    const file = path.join(artifacts, '501-chats.json'); await (await downloaded).saveAs(file);
    assert.equal(JSON.parse(await fs.readFile(file, 'utf8')).conversations.length, 501);
    await page.getByLabel('匯入 JSON 備份', { exact: true }).setInputFiles(file);
    await until(async () => (await savedChats(page)).length === 1002);
    assert.equal(new Set((await savedChats(page)).map(chat => chat.id)).size, 1002);
    assert.equal(await page.getByRole('alert').count(), 0);
  });
  await caseRun('large-jsonl-backup-and-atomic-restore', url, async page => {
    await until(async () => (await savedChats(page)).length === 1);
    await page.evaluate(() => new Promise((resolve, reject) => {
      const request = indexedDB.open('layerferry', 1); request.onerror = () => reject(request.error);
      request.onsuccess = () => {
        const db = request.result; const tx = db.transaction('conversations', 'readwrite');
        const content = '你好🛶'.repeat(600000);
        tx.objectStore('conversations').put({ id: 'large-fixture', title: 'Large fixture', created: 1, updated: 1,
          messages: [{ id: 'large-u', role: 'user', content, created: 1 }, { id: 'large-a', role: 'assistant', content, created: 2, phase: 'completed' }] });
        tx.oncomplete = () => { db.close(); resolve(); }; tx.onerror = () => { db.close(); reject(tx.error); };
      };
    }));
    await page.reload(); await budgetReady(page);
    const downloaded = page.waitForEvent('download'); await page.getByRole('button', { name: 'JSON 備份', exact: true }).click();
    const download = await downloaded; assert.ok(download.suggestedFilename().endsWith('.jsonl'));
    const file = path.join(artifacts, 'large-backup.jsonl'); await download.saveAs(file);
    assert.ok((await fs.stat(file)).size > 10 * 1024 * 1024);
    await page.getByLabel('匯入 JSON 備份', { exact: true }).setInputFiles(file);
    await until(async () => (await savedChats(page)).length === 4);
    const summary = await page.evaluate(() => new Promise((resolve, reject) => {
      const request = indexedDB.open('layerferry', 1); request.onerror = () => reject(request.error);
      request.onsuccess = () => { const db = request.result; const tx = db.transaction('conversations'); const get = tx.objectStore('conversations').getAll();
        tx.oncomplete = () => { db.close(); resolve(get.result.filter(chat => chat.title === 'Large fixture').map(chat => ({ id: chat.id, lengths: chat.messages.map(message => message.content.length), first: chat.messages[0].content.slice(0, 4) }))); };
        tx.onerror = () => { db.close(); reject(tx.error); };
      };
    }));
    assert.equal(summary.length, 2); assert.deepEqual(summary.map(row => row.lengths), [[2400000, 2400000], [2400000, 2400000]]);
    assert.ok(summary.every(row => row.first === '你好🛶'));
    const payload = await fs.readFile(file); const footer = payload.lastIndexOf(Buffer.from('{"type":"end"'));
    assert.ok(footer > 0);
    await page.getByLabel('匯入 JSON 備份', { exact: true }).setInputFiles({ name: 'incomplete.jsonl', mimeType: 'application/x-ndjson', buffer: payload.subarray(0, footer) });
    await until(async () => (await page.getByRole('alert').allTextContents()).some(text => text.includes('缺少結尾')));
    assert.equal((await savedChats(page)).length, 4);
  });
  await caseRun('attachment-budget-includes-content', url, async page => {
    const bodies = [];
    page.on('request', request => { if (request.url().endsWith('/api/token-budget')) bodies.push(request.postDataJSON()); });
    await page.locator('.composer-wrap input[type=file]').setInputFiles({ name: 'notes.txt', mimeType: 'text/plain', buffer: Buffer.from('Attachment content') });
    await until(() => bodies.some(body => body.messages.at(-1).content.includes('Attachment content') && body.messages.at(-1).content.includes('notes.txt')));
    assert.equal(await page.getByRole('button', { name: '移除文字附件', exact: true }).count(), 1);
  });
  await caseRun('stop-then-next-request', url, async page => {
    await page.getByRole('textbox', { name: '輸入訊息', exact: true }).fill('慢速取消fixture');
    await budgetReady(page); await page.getByRole('button', { name: '送出訊息', exact: true }).click();
    await until(async () => (await page.getByLabel('模型回答', { exact: true }).innerText()).includes('測試回答'));
    await page.getByRole('button', { name: '停止生成', exact: true }).click();
    await until(async () => (await page.getByLabel('模型回答', { exact: true }).innerText()).includes('已停止'));
    await send(page, 'After cancel');
    assert.equal(await page.getByLabel('使用者訊息', { exact: true }).count(), 2);
  });
  await caseRun('stream-checkpoint-survives-reload', url, async page => {
    let generations = 0;
    page.on('request', request => { if (request.url().endsWith('/v1/chat/completions')) generations++; });
    await page.getByRole('textbox', { name: '輸入訊息', exact: true }).fill('慢速取消fixture');
    await budgetReady(page); await page.getByRole('button', { name: '送出訊息', exact: true }).click();
    await until(async () => { const chat = (await savedChats(page))[0]; return chat.messages.length === 2 && chat.messages[1].content.includes('繼續'); });
    assert.equal(await page.getByRole('button', { name: '停止生成', exact: true }).count(), 1);
    await page.reload(); await budgetReady(page);
    assert.equal(await page.getByLabel('使用者訊息', { exact: true }).count(), 1);
    assert.ok((await page.getByLabel('模型回答', { exact: true }).innerText()).includes('已停止'));
    assert.ok((await page.getByLabel('模型回答', { exact: true }).innerText()).includes('繼續'));
    assert.equal(generations, 1);
    await send(page, 'After restored checkpoint');
    assert.equal(await page.getByLabel('使用者訊息', { exact: true }).count(), 2);
  });
  await caseRun('invalid-stream-keeps-original-and-future', url, async page => {
    await send(page, 'First original'); await send(page, 'Second original');
    await until(async () => (await savedChats(page))[0].messages.length === 4);
    const original = (await savedChats(page))[0].messages.map(({ role, content }) => ({ role, content }));
    const answers = await page.getByLabel('模型回答', { exact: true }).allTextContents();
    page.on('dialog', dialog => dialog.accept());
    let mode = 'html';
    const invalidEvents = {
      malformed: 'data: {no}\n\n',
      'usage-only': 'data: {"choices":[],"usage":{"prompt_tokens":9,"completion_tokens":0,"total_tokens":9}}\n\ndata: [DONE]\n\n',
      'wrong-role': 'data: {"choices":[{"index":0,"delta":{"role":"user"}}]}\n\ndata: [DONE]\n\n',
      'wrong-index': 'data: {"choices":[{"index":1,"delta":{"role":"assistant"}}]}\n\ndata: [DONE]\n\n',
      'empty-delta': 'data: {"choices":[{"index":0,"delta":{}}]}\n\ndata: [DONE]\n\n',
      'bad-finish': 'data: {"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":"unexpected"}]}\n\ndata: [DONE]\n\n',
    };
    await page.route('**/v1/chat/completions', route => route.fulfill({ status: 200,
      contentType: mode === 'html' ? 'text/html' : mode === 'json' ? 'application/json' : 'text/event-stream',
      body: mode === 'html' ? '<html>Proxy response</html>' : mode === 'json' ? '{}' : invalidEvents[mode],
    }));
    for (const scenario of ['html', 'json', ...Object.keys(invalidEvents)]) {
      mode = scenario;
      const button = scenario === 'json' ? page.getByRole('button', { name: '重試', exact: true }).first() : page.getByRole('button', { name: '重新生成', exact: true }).first();
      const response = page.waitForResponse(response => response.url().endsWith('/v1/chat/completions'));
      await button.click();
      await response;
      await until(async () => await page.getByRole('alert').count() > 0 && await button.isEnabled());
      await pause(200);
      assert.deepEqual(await page.getByLabel('模型回答', { exact: true }).allTextContents(), answers);
      assert.deepEqual((await savedChats(page))[0].messages.map(({ role, content }) => ({ role, content })), original);
    }
    await page.getByRole('button', { name: '編輯', exact: true }).first().click();
    await page.getByRole('textbox', { name: '編輯訊息', exact: true }).fill('Edited original');
    await page.getByRole('button', { name: '儲存並重新送出', exact: true }).click();
    await until(() => page.getByRole('button', { name: '取消編輯', exact: true }).isEnabled());
    assert.deepEqual(await page.getByLabel('模型回答', { exact: true }).allTextContents(), answers);
    await page.unroute('**/v1/chat/completions');
    await page.getByRole('button', { name: '儲存並重新送出', exact: true }).click();
    await until(async () => await page.getByLabel('使用者訊息', { exact: true }).count() === 1 && (await page.getByLabel('模型回答', { exact: true }).innerText()).includes('已完成'));
    assert.ok((await page.getByLabel('使用者訊息', { exact: true }).innerText()).includes('Edited original'));
  });
  await caseRun('mobile-controls-and-dialog', url, async page => {
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
    await page.getByRole('button', { name: '改名', exact: true }).click();
    const box = await page.getByRole('dialog').boundingBox();
    assert.ok(box.x >= 0 && box.x + box.width <= 391);
    await page.getByRole('button', { name: '取消', exact: true }).click();
  }, { width: 390, height: 844 });
  await require('./restart.cjs')({ root, caseRun, freePort, until, pause, report });
  await require('./history.cjs')({ root, caseRun, freePort, until, pause, report });
  await require('./budget.cjs')({ root, caseRun, freePort, until, pause, report });
  report.passed = report.checks.every(check => check.passed);
})().catch(error => { report.error = error.stack; process.exitCode = 1; console.error(error); }).finally(async () => {
  await browser?.close();
  if (server && server.exitCode === null) {
    server.kill();
    await Promise.race([new Promise(resolve => server.once('exit', resolve)), pause(5000)]);
  }
  report.serverLog = serverLog;
  await fs.mkdir(artifacts, { recursive: true });
  await fs.writeFile(path.join(artifacts, 'report.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify({ passed: report.passed, checks: report.checks.length, report: path.join(artifacts, 'report.json') }));
});
