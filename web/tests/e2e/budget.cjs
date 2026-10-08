// Keep Chat mounted while replacing only owned HTTP fixtures.
const { spawn, execFileSync } = require('node:child_process');
const path = require('node:path');
const assert = require('node:assert/strict');

function displayedLimit(text) {
  const match = text.match(/Context [\d,]+ \/ ([\d,]+)/);
  return match ? Number(match[1].replaceAll(',', '')) : null;
}

module.exports = async function budgetJourneys({ root, caseRun, freePort, until, pause, report }) {
  const cases = [
    { name: 'restart-budget-larger-context', oldLimit: 256, newLimit: 1024 },
    { name: 'restart-budget-smaller-context', oldLimit: 1024, newLimit: 256 },
    { name: 'restart-budget-same-model-metadata', oldLimit: 384, newLimit: 384, padding: 128 },
    { name: 'legacy-budget-new-model-config', oldLimit: 384, newLimit: 384, padding: 128, revision: 'tokenizer-v2', legacy: true },
    { name: 'restart-budget-ignores-late-result', oldLimit: 256, newLimit: 1024, deferred: 'success' },
    { name: 'restart-budget-ignores-late-error', oldLimit: 256, newLimit: 1024, deferred: 'error' },
  ];
  for (const test of cases) {
    const { name, oldLimit, newLimit } = test;
    const port = await freePort(), url = 'http://127.0.0.1:' + port;
    const python = process.env.LAYERFERRY_PYTHON || path.join(root,
      process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python');
    let child, log = '', release, holding = false;
    async function start(limit, padding = 0, revision) {
      const args = [path.join(__dirname, 'server.py'), '--port', String(port),
        '--context', String(limit), '--token-padding', String(padding)];
      if (revision) args.push('--revision', revision);
      log = '';
      child = spawn(python, args, { cwd: root, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
      child.stdout.on('data', data => { log = (log + data).slice(-4000); });
      child.stderr.on('data', data => { log = (log + data).slice(-4000); });
      child.on('error', error => { log += error.message; });
      await until(async () => {
        if (child.exitCode !== null) throw new Error(log);
        try { return (await fetch(url + '/health')).ok; } catch { return false; }
      }, 15000);
    }
    async function stop() {
      if (!child || child.exitCode !== null || child.signalCode !== null) return;
      const owned = child, exited = new Promise(resolve => owned.once('exit', resolve));
      if (process.platform === 'win32') {
        // Only the Python redirector and fixture child created by this case.
        try { execFileSync('taskkill.exe', ['/PID', String(owned.pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' }); }
        catch { owned.kill(); }
      } else owned.kill();
      await Promise.race([exited, pause(5000)]);
      assert.ok(owned.exitCode !== null || owned.signalCode !== null, 'Owned fixture must exit: ' + log);
    }
    try {
      await start(oldLimit);
      await caseRun(name, url, async page => {
        let reads = 0, blocked = false, generationReads = 0;
        const aboutResponses = [];
        page.on('request', request => {
          if (request.url().endsWith('/api/token-budget')) reads++;
          if (request.url().endsWith('/v1/chat/completions')) generationReads++;
        });
        page.on('response', async response => {
          if (response.url().endsWith('/api/about') && response.status() === 200) {
            try { aboutResponses.push(await response.json()); } catch { /* Aborted monitor response during restart. */ }
          }
        });
        const gate = new Promise(resolve => { release = resolve; });
        await page.route('**/api/**', async route => {
          if (route.request().method() !== 'GET') return route.continue();
          if (holding) { blocked = true; await gate; }
          try {
            if (test.legacy) {
              const response = await route.fetch();
              const body = await response.json();
              delete body.instance_id;
              await route.fulfill({ response, json: body });
            } else await route.continue();
          } catch { /* A held monitor request can be aborted by its timeout or context cleanup. */ }
        });
        if (test.legacy) {
          // Exercise the existing 30s About refresh without a wall-clock sleep.
          await page.evaluate(() => {
            const originalNow = Date.now;
            window.budgetTimeOffset = 0;
            Date.now = () => originalNow() + window.budgetTimeOffset;
          });
          await until(() => aboutResponses.some(value => value.instance_id === undefined));
        }
        const draft = 'A fixed draft used across the restart. ' + 'x'.repeat(300);
        const body = { model: 'ui-test-model', messages: [{ role: 'user', content: draft }], max_tokens: 8 };
        async function budget() {
          const response = await fetch(url + '/api/token-budget', { method: 'POST',
            headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
          assert.equal(response.status, 200);
          return response.json();
        }
        const input = page.getByRole('textbox', { name: '輸入訊息', exact: true });
        const preview = page.getByLabel('Context 預算', { exact: true });
        const send = page.getByRole('button', { name: '送出訊息', exact: true });
        const oldAbout = await (await fetch(url + '/api/about')).json(), oldBudget = await budget();
        await page.getByRole('spinbutton', { name: /輸出 token 上限/ }).fill('8');
        if (test.deferred) {
          // A completed HTTP response is buffered past cancellation, simulating a
          // non-cooperative async client. React must ignore both its result and error.
          await page.evaluate(({ draft, mode }) => {
            const original = window.fetch;
            let deferNext = true;
            const gate = new Promise(resolve => { window.releaseOldBudget = resolve; });
            window.fetch = async function(resource, options) {
              const request = String(resource).endsWith('/api/token-budget') && options?.body
                ? JSON.parse(options.body) : null;
              if (deferNext && request?.max_tokens === 8 && request.messages.at(-1)?.content === draft) {
                deferNext = false;
                const response = await original(resource, options);
                const body = await response.text();
                window.oldBudgetSignal = options.signal;
                window.oldBudgetCaptured = true;
                await gate;
                window.oldBudgetDelivered = true;
                return mode === 'error'
                  ? new Response(JSON.stringify({ error: { message: 'old service error' } }), { status: 503 })
                  : new Response(body, { status: response.status, headers: { 'Content-Type': 'application/json' } });
              }
              return original(resource, options);
            };
          }, { draft, mode: test.deferred });
        }
        const initialResponse = page.waitForResponse(response => response.url().endsWith('/api/token-budget') &&
          response.status() === 200 && response.request().postDataJSON().max_tokens === 8 &&
          response.request().postDataJSON().messages.at(-1)?.content === draft);
        await input.fill(draft);
        assert.deepEqual(await (await initialResponse).json(), oldBudget);
        if (test.deferred) {
          await until(() => page.evaluate(() => window.oldBudgetCaptured === true));
        } else {
          await until(async () => displayedLimit(await preview.innerText()) === oldLimit &&
            (await preview.innerText()).includes('輸入 ' + oldBudget.prompt_tokens.toLocaleString('zh-TW')));
          assert.equal(await send.isDisabled(), !oldBudget.fits);
        }
        holding = true;
        await until(() => blocked);
        const readsBefore = reads;
        await stop();
        await start(newLimit, test.padding, test.revision);
        const newAbout = await (await fetch(url + '/api/about')).json(), freshBudget = await budget();
        assert.equal(newAbout.model.id, oldAbout.model.id);
        assert.notEqual(newAbout.instance_id, oldAbout.instance_id);
        assert.equal(freshBudget.max_context, newLimit);
        assert.notEqual(freshBudget.fits, oldBudget.fits);
        if (oldLimit === newLimit && !test.revision) assert.deepEqual(newAbout.model, oldAbout.model);
        if (test.legacy) await page.evaluate(() => { window.budgetTimeOffset = 31000; });
        holding = false; release(); release = undefined;
        await until(() => aboutResponses.some(value => test.legacy
          ? value.instance_id === undefined && value.model.revision === newAbout.model.revision
          : value.instance_id === newAbout.instance_id));
        await until(async () => displayedLimit(await preview.innerText()) === newLimit &&
          (await preview.innerText()).includes('輸入 ' + freshBudget.prompt_tokens.toLocaleString('zh-TW')) &&
          (await send.isDisabled()) === !freshBudget.fits);
        assert.ok(reads > readsBefore, 'Unchanged draft must request a new preview');
        const readsAfterRefresh = reads;
        let oldRequestAborted = null, oldAbortReason = null;
        if (test.deferred) {
          const aborted = await page.evaluate(() => ({ aborted: window.oldBudgetSignal.aborted, reason: window.oldBudgetSignal.reason?.name }));
          oldRequestAborted = aborted.aborted; oldAbortReason = aborted.reason;
          assert.equal(oldRequestAborted, true, 'Old request must be cancelled on instance change');
          assert.equal(oldAbortReason, 'AbortError', 'Cancellation must come from effect cleanup, not the 10s timeout');
          await page.evaluate(() => window.releaseOldBudget());
          await until(() => page.evaluate(() => window.oldBudgetDelivered === true));
        }
        await pause(1500);
        assert.equal(displayedLimit(await preview.innerText()), newLimit);
        assert.ok((await preview.innerText()).includes('輸入 ' + freshBudget.prompt_tokens.toLocaleString('zh-TW')));
        assert.ok(!(await preview.innerText()).includes('old service error'));
        assert.equal(await send.isDisabled(), !freshBudget.fits);
        assert.equal(await input.inputValue(), draft);
        assert.equal(reads, readsAfterRefresh, 'Stable monitor polls must not repeat the budget request');
        assert.equal(generationReads, 0, 'Preview refresh must not request inference');
        report.budgetEvidence ??= [];
        report.budgetEvidence.push({ name, oldInstance: oldAbout.instance_id, newInstance: newAbout.instance_id,
          oldBudget, freshBudget, browserDisplayedLimit: newLimit, browserSendDisabled: !freshBudget.fits,
          budgetRequestsAfterRestart: readsAfterRefresh - readsBefore, unchangedDraftRetained: true,
          sameModelMetadata: oldLimit === newLimit && !test.revision,
          legacyIdentityOmitted: !!test.legacy, legacyAboutRefreshAccelerated: !!test.legacy,
          oldResponse: test.deferred ?? null, oldRequestAborted, oldAbortReason, noRepeatedPreviewOnStablePoll: true,
          generationRequests: generationReads });
      });
    } finally { holding = false; release?.(); await stop(); }
  }
};
