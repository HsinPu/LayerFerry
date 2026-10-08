// Preserve the browser tab while replacing only an owned HTTP fixture process.
const { spawn, execFileSync } = require('node:child_process');
const path = require('node:path');
const assert = require('node:assert/strict');

module.exports = async function restartJourneys({ root, caseRun, freePort, until, pause, report }) {
  for (const [oldCount, newCount, name] of [
    [3, 1, 'restart-monitor-small-history-and-transient-error'],
    [205, 150, 'restart-monitor-full-history-and-rehydrate'],
  ]) {
    const port = await freePort(), url = 'http://127.0.0.1:' + port;
    const python = process.env.LAYERFERRY_PYTHON || path.join(root,
      process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python');
    let child, log = '', release;
    async function start() {
      log = '';
      child = spawn(python, [path.join(__dirname, 'server.py'), '--port', String(port)],
        { cwd: root, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
      child.stdout.on('data', data => { log = (log + data).slice(-4000); });
      child.stderr.on('data', data => { log = (log + data).slice(-4000); });
      child.on('error', error => { log += error.message; });
      await until(async () => {
        if (child.exitCode !== null) throw new Error(log);
        try { return (await fetch(url + '/health')).ok; } catch { return false; }
      }, 15000);
    }
    async function stop() {
      if (child && child.exitCode === null) {
        const owned = child;
        const exited = new Promise(resolve => owned.once('exit', resolve));
        if (process.platform === 'win32') {
          // This PID belongs to the fixture created above, including its Python redirector child.
          try { execFileSync('taskkill.exe', ['/PID', String(owned.pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' }); }
          catch { owned.kill(); }
        } else owned.kill();
        await Promise.race([exited, pause(5000)]);
        if (owned.exitCode === null && owned.signalCode === null) throw new Error('Fixture did not exit: ' + log);
      }
      child = undefined;
    }
    async function complete(content) {
      const response = await fetch(url + '/v1/chat/completions', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: 'ui-test-model', messages: [{ role: 'user', content }], max_tokens: 8 }),
      });
      assert.equal(response.status, 200);
      return (await response.json()).id;
    }
    try {
      await start();
      for (let i = 0; i < oldCount; i++) await complete('Before restart ' + i);
      const oldIdentity = (await (await fetch(url + '/api/status')).json()).instance_id;
      assert.match(oldIdentity, /^[a-f0-9]{32}$/);
      await caseRun(name, url, async page => {
        const draft = 'Keep this draft through the server restart';
        await page.getByRole('textbox', { name: '輸入訊息', exact: true }).fill(draft);
        const navigation = page.getByRole('navigation', { name: '主要導覽' });
        await navigation.getByRole('button', { name: '監控', exact: true }).click();
        await until(async () => await page.locator('tbody tr').count() === Math.min(200, oldCount));
        if (oldCount === 3) {
          await page.route('**/api/requests**', route => route.fulfill({ status: 503,
            contentType: 'application/json', body: JSON.stringify({ error: { message: 'temporary fixture outage' } }) }));
          await until(() => page.locator('.connection-notice').isVisible());
          assert.equal(await page.locator('tbody tr').count(), oldCount);
          await page.unroute('**/api/requests**');
          await until(async () => !(await page.locator('.connection-notice').isVisible()));
        }
        let blocked = false;
        const gate = new Promise(resolve => { release = resolve; });
        // Hold browser polling so the restarted fixture can already have two pages.
        await page.route('**/api/**', async route => {
          blocked = true; await gate;
          await route.continue().catch(() => {}); // A timeout may have aborted this held request.
        });
        await until(() => blocked);
        let aboutReads = 0;
        const requestQueries = [];
        page.on('request', request => {
          if (request.url().endsWith('/api/about')) aboutReads++;
          if (request.url().includes('/api/requests?')) requestQueries.push(request.url());
        });
        const aboutBefore = aboutReads;
        await stop(); await start();
        const freshIds = [];
        for (let i = 0; i < newCount; i++) freshIds.push(await complete('After restart ' + i));
        const newIdentity = (await (await fetch(url + '/api/status')).json()).instance_id;
        assert.notEqual(newIdentity, oldIdentity);
        release(); release = undefined;
        await until(async () => {
          const ids = await page.locator('tbody tr td:first-child code').evaluateAll(elements => elements.map(element => element.title));
          return ids.length === newCount && ids[0] === freshIds.at(-1);
        }, 15000);
        const displayed = await page.locator('tbody tr td:first-child code').evaluateAll(elements => elements.map(element => element.title));
        assert.deepEqual(displayed, [...freshIds].reverse());
        assert.ok(aboutReads > aboutBefore, 'Restart must refresh about without waiting for the 30s cache');
        if (newCount > 100) assert.ok(requestQueries.some(query => query.includes('cursor=51')));
        await navigation.getByRole('button', { name: '聊天', exact: true }).click();
        assert.equal(await page.getByRole('textbox', { name: '輸入訊息', exact: true }).inputValue(), draft);
        await navigation.getByRole('button', { name: '監控', exact: true }).click();
        report.restartEvidence ??= [];
        report.restartEvidence.push({ name, oldIdentity, newIdentity, oldCount, newCount,
          displayedCount: displayed.length, newRequestsOnly: true, newestFirst: true,
          aboutRefreshed: true, draftPreserved: true, transientErrorPreservedHistory: oldCount === 3 });
      });
    } finally { release?.(); await stop(); }
  }
};
