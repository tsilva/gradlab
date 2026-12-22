import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

const template = readFileSync(new URL('../../src/gradlab/templates/game_dashboard.html', import.meta.url), 'utf8');
const script = template.match(/<script id="copy-command">([\s\S]*?)<\/script>/)[1];
const command = 'gradlab play hf://example/Game@' + 'a'.repeat(40);

function dashboard(clipboard) {
  const cell = {
    append(node) { this[node.tag] = node; },
    span: {},
    querySelector(selector) { return selector === '.manual-copy' ? this.input : this.span; },
  };
  const button = {
    dataset: { command },
    closest: selector => selector === 'button.copy' ? button : cell,
  };
  const document = {
    addEventListener(event, callback) { button[event] = () => callback({ target: button }); },
    createElement: tag => ({
      tag,
      setAttribute(key, value) { this[key] = value; },
      focus() { this.focused = true; },
      select() { this.selected = true; },
      remove() { delete cell[tag]; },
    }),
  };
  runInNewContext(script, {
    document, navigator: { clipboard },
    setTimeout(callback) { cell.reset = callback; },
    clearTimeout() {},
  });
  return { button, cell };
}

test('Copy command writes the pinned command and clears its success message', async () => {
  const written = [];
  const { button, cell } = dashboard({ writeText: async text => written.push(text) });
  await button.click();
  assert.deepEqual(written, [command]);
  assert.match(cell.span.textContent, /Copied/);
  assert.equal(cell.input, undefined);
  cell.reset();
  assert.equal(cell.span.textContent, '');
});

test('clipboard unavailable or denied leaves the same command selected for manual copy', async () => {
  for (const clipboard of [undefined, { async writeText() { throw new Error('denied'); } }]) {
    const { button, cell } = dashboard(clipboard);
    await button.click();
    assert.equal(cell.input.value, command);
    assert.ok(cell.input.readOnly && cell.input.focused && cell.input.selected);
    assert.match(cell.span.textContent, /manually/);
    assert.equal(button.disabled, false);
  }
});
