// Recent history must recover within the same service, without a page reload.
const { spawn, execFileSync } = require('node:child_process');
const path = require('node:path');
const assert = require('node:assert/strict');

module.exports = async function historyJourneys({ root, caseRun, freePort, until, pause, report }) {
  for (const [oldCount, mode, name] of [
    [3, 'outage', 'reconnect-monitor-small-history'],
    [205, 'outage', 'reconnect-monitor-full-history'],
    [205, 'hidden', 'visibility-resume-monitor-full-history'],
    [205, 'second-page', 'monitor-second-page-error-and-recovery'],
  ]) {
    const port = await freePort(), url = 'http://127.0.0.1:' + port;
    const python = process.env.LAYERFERRY_PYTHON || path.join(root,
      process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python');
    let child, log = '';
    async function start() {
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
      if (!child || child.exitCode !== null || child.signalCode !== null) return;
      const owned = child, exited = new Promise(resolve => owned.once('exit', resolve));
      if (process.platform === 'win32') {
        // Only the fixture process tree created by this case is terminated.
        try { execFileSync('taskkill.exe', ['/PID', String(owned.pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' }); }
        catch { owned.kill(); }
      } else owned.kill();
      await Promise.race([exited, pause(5000)]);
      if (owned.exitCode === null && owned.signalCode === null) throw new Error('Fixture did not exit: ' + log);
    }
    async function complete(count, prefix) {
      for (let i = 0; i < count; i++) {
        const response = await fetch(url + '/v1/chat/completions', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ model: 'ui-test-model', messages: [{ role: 'user', content: prefix + i }], max_tokens: 8 }),
        });
        assert.equal(response.status, 200);
        await response.json();
      }
    }
    async function recent() {
      const first = await (await fetch(url + '/api/requests?limit=100')).json();
      if (first.next_cursor === null) return first;
      const second = await (await fetch(url + '/api/requests?limit=100&cursor=' + first.next_cursor)).json();
      assert.equal(second.instance_id, first.instance_id);
      return { ...first, data: [...first.data, ...second.data] };
    }
    try {
      await start();
      await complete(oldCount, 'Before pause ');
      const initial = await recent(), initialIds = initial.data.map(row => row.id);
      await caseRun(name, url, async page => {
        const draft = 'Preserve this draft while monitor history recovers';
        await page.getByRole('textbox', { name: '輸入訊息', exact: true }).fill(draft);
        const navigation = page.getByRole('navigation', { name: '主要導覽' });
        await navigation.getByRole('button', { name: '監控', exact: true }).click();
        const visibleIds = () => page.locator('tbody tr td:first-child code').evaluateAll(elements => elements.map(element => element.title));
        await until(async () => JSON.stringify(await visibleIds()) === JSON.stringify(initialIds));
        let failing = false;
        const queries = [];
        page.on('request', request => {
          if (request.url().includes('/api/requests?')) queries.push(new URL(request.url()).search);
        });
        if (mode === 'hidden') {
          // Controlled DOM visibility signals test the application handler in headless Chrome.
          await page.evaluate(() => {
            Object.defineProperty(document, 'hidden', { configurable: true, get: () => true });
            Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => 'hidden' });
            document.dispatchEvent(new Event('visibilitychange'));
          });
        } else {
          await page.route('**/api/requests**', route => {
            const reject = failing && (mode === 'outage' || new URL(route.request().url()).searchParams.has('cursor'));
            return reject ? route.fulfill({ status: 503, contentType: 'application/json',
              body: JSON.stringify({ error: { message: 'temporary history fixture outage' } }) }) : route.continue();
          });
          failing = true;
          await until(() => page.locator('.connection-notice').isVisible());
          assert.deepEqual(await visibleIds(), initialIds, 'An incomplete snapshot must retain the last complete history');
        }
        const pausedQueries = queries.length;
        await complete(150, 'During pause ');
        const expected = await recent(), expectedIds = expected.data.map(row => row.id);
        assert.equal(expected.instance_id, initial.instance_id, 'The service must not restart');
        assert.deepEqual(await visibleIds(), initialIds, 'Requests arriving during a failed or hidden poll must not partially replace history');
        if (mode === 'hidden') assert.equal(queries.length, pausedQueries, 'Hidden pages must not keep polling');
        const resumeIndex = queries.length;
        if (mode === 'hidden') {
          await page.evaluate(() => {
            Reflect.deleteProperty(document, 'hidden'); Reflect.deleteProperty(document, 'visibilityState');
            document.dispatchEvent(new Event('visibilitychange'));
          });
        } else failing = false;
        await until(async () => !(await page.locator('.connection-notice').isVisible()) &&
          JSON.stringify(await visibleIds()) === JSON.stringify(expectedIds), 15000);
        const displayed = await visibleIds();
        assert.deepEqual(displayed, expectedIds);
        assert.equal(displayed.length, Math.min(200, oldCount + 150));
        assert.ok(queries.slice(resumeIndex).some(query => query.includes('cursor=')), 'Recovery must load the second page');
        await navigation.getByRole('button', { name: '聊天', exact: true }).click();
        assert.equal(await page.getByRole('textbox', { name: '輸入訊息', exact: true }).inputValue(), draft);
        await navigation.getByRole('button', { name: '監控', exact: true }).click();
        report.historyEvidence ??= [];
        report.historyEvidence.push({ name, mode, oldCount, newCount: 150, instanceId: expected.instance_id,
          expectedCount: expectedIds.length, displayedCount: displayed.length, missingCount: 0, staleCount: 0,
          sameService: true, exactIdsAndOrder: true, draftPreserved: true,
          errorPreservedHistory: mode !== 'hidden', controlledVisibility: mode === 'hidden',
          afterResumeQueries: queries.slice(resumeIndex) });
      });
    } finally { await stop(); }
  }
};
