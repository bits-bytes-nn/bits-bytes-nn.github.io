// Unit tests for js/citations.js's choice of count and of when to ask, in node:
//   node --test 'test/js/*.test.js'
'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { decide, DAY, BUILD_STALE } = require('../../js/citations.js');

const now = Date.UTC(2026, 11, 13, 12);
const entry = (count, at, checked) => ({ count, paperId: 'p', at, checked });

test('the build count is trusted for two days: the build is daily, often hours late', () => {
  assert.equal(BUILD_STALE, 2 * DAY);
});

test('a build count younger than BUILD_STALE is shown and nothing is asked', () => {
  const built = entry(10, now - BUILD_STALE + 60000);
  assert.deepEqual(decide(built, null, now), { show: built, ask: false });
});

test('a stale build count is asked about, unless this browser asked within a day', () => {
  const built = entry(10, now - BUILD_STALE - 1);
  assert.equal(decide(built, null, now).ask, true);
  assert.equal(decide(built, entry(0, 0, now - DAY + 1), now).ask, false);
  assert.equal(decide(built, entry(0, 0, now - DAY - 1), now).ask, true);
});

test('the newer of the two counts is shown; a zero never is', () => {
  const built = entry(10, now - 3 * DAY);
  const cached = entry(12, now - DAY, now - DAY);
  assert.equal(decide(built, cached, now).show, cached);
  assert.equal(decide(built, entry(0, now, now), now).show, built);
  assert.equal(decide(null, null, now).show, null);
});

test('no build count (a local build) asks; a clock set back does too', () => {
  assert.equal(decide(null, null, now).ask, true);
  // A cached `checked` in the future means the clock went back: ask.
  assert.equal(decide(null, entry(5, now, now + DAY), now).ask, true);
  // The CI clock ahead of the reader's is not a reason to ask.
  assert.equal(decide(entry(5, now + 60000), null, now).ask, false);
});
